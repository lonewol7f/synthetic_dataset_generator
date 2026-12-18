from collections.abc import Sequence
from pathlib import Path

import yaml

from groundset.config import Config, ExportFormat, load_config
from groundset.models.client import ModelClient
from groundset.pipeline.chunk import chunk_document
from groundset.pipeline.dedup import dedup as dedup_samples
from groundset.pipeline.export import OUTPUTS, to_exported, write_export
from groundset.pipeline.generate import generate_samples
from groundset.pipeline.judge import judge_samples
from groundset.pipeline.records import Chunk, JudgedSample, ProgressUnit, Sample
from groundset.pipeline.review import REVIEWS, load_decisions, review_rejections
from groundset.pipeline.seeds import load_seeds
from groundset.pipeline.store import (
    Progress,
    StageInput,
    input_digests,
    is_current,
    mark_unfinished,
    parse_jsonl,
    read_jsonl,
    replace_rejected,
    save_input_record,
    stage_finished,
    write_jsonl,
)

CONFIG = "config.yaml"
CHUNKS = "chunks.jsonl"
GENERATED = "generated.jsonl"
DEDUPED = "deduped.jsonl"
JUDGED = "judged.jsonl"
EXPORT_DIR = Path("export")
EXPORT = EXPORT_DIR / "benchmark.jsonl"


class MissingInputError(Exception):
    """A stage was run before the stage that produces its input."""


def require(run_dir: Path, filename: str | Path, earlier_stage: str) -> None:
    if not (run_dir / filename).exists():
        raise MissingInputError(
            f"{run_dir / filename} does not exist. Run `groundset {earlier_stage}` on "
            f"{run_dir} first."
        )


def load_run_config(run_dir: Path) -> Config:
    """The config snapshot that `ingest` wrote into the run directory."""
    require(run_dir, CONFIG, "ingest")
    return load_config(run_dir / CONFIG)


def _unit_key(unit: ProgressUnit) -> str:
    return unit.key


def _is_current(run_dir: Path, output: str | Path, *inputs: str | Path) -> bool:
    """Current means it exists and no input is newer. Only `ingest` and `export` still use it."""
    return is_current(run_dir / output, *(run_dir / name for name in inputs))


def _reviewed_since(run_dir: Path, output: Path) -> bool:
    """A tie counts as newer: Linux file times are coarse, and exporting again costs no calls."""
    reviews = run_dir / REVIEWS
    return reviews.exists() and reviews.stat().st_mtime_ns >= (run_dir / output).stat().st_mtime_ns


# Each stage returns True when it ran and False when it skipped because its output exists.


def ingest(config: Config, sources: list[Path], run_dir: Path, *, force: bool = False) -> bool:
    if _is_current(run_dir, CHUNKS) and not force:
        return False
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / CONFIG).write_text(yaml.safe_dump(config.model_dump(mode="json")))
    chunks = [chunk for path in sources for chunk in chunk_document(path, config.chunk_token_cap)]
    write_jsonl(run_dir / CHUNKS, chunks)
    return True


def _load(run_dir: Path, role: str, filename: str, earlier_stage: str) -> StageInput:
    """An input's bytes, read once: its digest and its records both come from these."""
    require(run_dir, filename, earlier_stage)
    return StageInput(role, run_dir / filename, (run_dir / filename).read_bytes())


def generate(config: Config, client: ModelClient, run_dir: Path, *, force: bool = False) -> bool:
    chunk_input = _load(run_dir, "chunks", CHUNKS, "ingest")
    inputs = [chunk_input]
    if not force and stage_finished(run_dir, "generate", run_dir / GENERATED, inputs):
        return False
    chunks = parse_jsonl(chunk_input.data.decode(), Chunk)
    mark_unfinished(run_dir, "generate")  # a stop from here on must not pass for finished
    progress = Progress(
        run_dir, "generate", run_dir / CHUNKS, force=force, unit=ProgressUnit, key=_unit_key
    )
    samples, rejected = generate_samples(
        chunks, client, config, load_seeds(config.seed_file), progress.done, progress.add
    )
    replace_rejected(run_dir, "generate", rejected)
    write_jsonl(run_dir / GENERATED, samples)
    progress.finish()
    save_input_record(run_dir, "generate", input_digests(inputs))
    return True


def dedup(config: Config, run_dir: Path, *, force: bool = False) -> bool:
    sample_input = _load(run_dir, "generated", GENERATED, "generate")
    inputs = [sample_input]
    if not force and stage_finished(run_dir, "dedup", run_dir / DEDUPED, inputs):
        return False
    samples = parse_jsonl(sample_input.data.decode(), Sample)
    mark_unfinished(run_dir, "dedup")
    kept, rejected = dedup_samples(
        samples, config.dedup_threshold, config.embedding_model, load_seeds(config.seed_file)
    )
    replace_rejected(run_dir, "dedup", rejected)
    write_jsonl(run_dir / DEDUPED, kept)
    save_input_record(run_dir, "dedup", input_digests(inputs))
    return True


def judge(config: Config, client: ModelClient, run_dir: Path, *, force: bool = False) -> bool:
    sample_input = _load(run_dir, "deduped", DEDUPED, "dedup")
    chunk_input = _load(run_dir, "chunks", CHUNKS, "ingest")
    inputs = [sample_input, chunk_input]
    if not force and stage_finished(run_dir, "judge", run_dir / JUDGED, inputs):
        return False
    chunks = parse_jsonl(chunk_input.data.decode(), Chunk)
    samples = parse_jsonl(sample_input.data.decode(), Sample)
    mark_unfinished(run_dir, "judge")
    progress = Progress(
        run_dir, "judge", run_dir / DEDUPED, force=force, unit=ProgressUnit, key=_unit_key
    )
    judged, rejected = judge_samples(samples, chunks, client, config, progress.done, progress.add)
    replace_rejected(run_dir, "judge", rejected)
    replace_rejected(run_dir, "review", [])  # about the old verdicts; export writes them again
    write_jsonl(run_dir / JUDGED, judged)
    progress.finish()
    save_input_record(run_dir, "judge", input_digests(inputs))
    return True


def export(
    run_dir: Path, formats: Sequence[ExportFormat] = ("jsonl",), *, force: bool = False
) -> bool:
    outputs = [EXPORT_DIR / OUTPUTS[name] for name in dict.fromkeys(["jsonl", *formats])]
    current = all(
        _is_current(run_dir, output, JUDGED) and not _reviewed_since(run_dir, output)
        for output in outputs
    )
    if current and not force:
        return False
    require(run_dir, JUDGED, "judge")
    chunks = read_jsonl(run_dir / CHUNKS, Chunk)
    judged = read_jsonl(run_dir / JUDGED, JudgedSample)
    decisions = load_decisions(run_dir)
    replace_rejected(run_dir, "review", review_rejections(judged, decisions))
    write_export(to_exported(judged, chunks, decisions), run_dir / EXPORT_DIR, formats)
    return True
