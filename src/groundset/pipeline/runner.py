from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import yaml
from pydantic import BaseModel

from groundset.config import Config
from groundset.models.client import ModelClient
from groundset.pipeline.chunk import chunk_document
from groundset.pipeline.dedup import dedup
from groundset.pipeline.export import to_exported
from groundset.pipeline.generate import generate_factual
from groundset.pipeline.judge import judge_factual
from groundset.pipeline.records import Chunk


class RunResult(BaseModel):
    run_dir: Path
    accepted: int
    warnings: list[str]
    rejected: dict[str, dict[str, int]]


def _write_jsonl(path: Path, items: Sequence[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(item.model_dump_json() + "\n" for item in items))


def _warnings(config: Config) -> list[str]:
    if config.generator.model == config.judge.model:
        return [
            f"The generator and judge are the same model ({config.generator.model}). "
            "A model tends to score its own output generously; use a different judge model."
        ]
    return []


def run(
    config: Config,
    sources: list[Path],
    client: ModelClient,
    run_dir: Path,
    *,
    judge_client: ModelClient,
) -> RunResult:
    chunks: list[Chunk] = [
        chunk for path in sources for chunk in chunk_document(path, config.chunk_token_cap)
    ]
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config.model_dump(mode="json")))
    _write_jsonl(run_dir / "chunks.jsonl", chunks)
    samples, rejected = generate_factual(chunks, client, config)
    _write_jsonl(run_dir / "generated.jsonl", samples)
    deduped, duplicates = dedup(samples, config.dedup_threshold, config.embedding_model)
    _write_jsonl(run_dir / "deduped.jsonl", deduped)
    judged, judge_rejects = judge_factual(deduped, chunks, judge_client, config.judge_thresholds)
    _write_jsonl(run_dir / "judged.jsonl", judged)
    rejected = rejected + duplicates + judge_rejects
    _write_jsonl(run_dir / "rejected.jsonl", rejected)
    exported = to_exported(judged, chunks)
    _write_jsonl(run_dir / "export" / "benchmark.jsonl", exported)
    counts: dict[str, Counter[str]] = {}
    for item in rejected:
        counts.setdefault(item.stage, Counter())[item.reason] += 1
    return RunResult(
        run_dir=run_dir,
        accepted=len(exported),
        warnings=_warnings(config),
        rejected={stage: dict(reasons) for stage, reasons in counts.items()},
    )


class NoSourcesError(Exception):
    """The source folder holds no Markdown files."""


def find_sources(folder: Path) -> list[Path]:
    sources = sorted(folder.glob("*.md"))
    if not sources:
        raise NoSourcesError(f"No .md files in {folder}. Point groundset at a folder of Markdown.")
    return sources


def new_run_dir(runs_dir: Path) -> Path:
    return runs_dir / datetime.now().strftime("%Y%m%d-%H%M%S")
