from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from groundset.config import Config
from groundset.models.budget import CallBudget
from groundset.models.client import ModelClient
from groundset.pipeline import stages
from groundset.pipeline.chunk import SOURCE_SUFFIXES
from groundset.pipeline.estimate import Estimate, estimate_chunks
from groundset.pipeline.records import Chunk, ExportedSample, JudgedSample
from groundset.pipeline.store import read_jsonl, read_rejected


class RunResult(BaseModel):
    run_dir: Path
    accepted: int
    rejected: dict[str, dict[str, int]]
    achieved_mix: dict[str, float]
    warnings: list[str]
    skipped: list[str]


class NoSourcesError(Exception):
    """The source folder holds no Markdown or PDF files."""


def find_sources(folder: Path) -> list[Path]:
    sources = sorted(p for p in folder.iterdir() if p.suffix.lower() in SOURCE_SUFFIXES)
    if not sources:
        raise NoSourcesError(
            f"No .md or .pdf files in {folder}. Point groundset at a folder of source documents."
        )
    return sources


def new_run_dir(runs_dir: Path) -> Path:
    return runs_dir / datetime.now().strftime("%Y%m%d-%H%M%S")


def _warnings(config: Config) -> list[str]:
    if config.generator.model == config.judge.model:
        return [
            f"The generator and judge are the same model ({config.generator.model}). "
            "A model tends to score its own output generously; use a different judge model."
        ]
    return []


MIX_TOLERANCE = 0.10


def _achieved_mix(config: Config, run_dir: Path) -> dict[str, float]:
    judged = read_jsonl(run_dir / stages.JUDGED, JudgedSample)
    counts = Counter(sample.sample_type for sample in judged)
    return {name: counts[name] / len(judged) if judged else 0.0 for name in config.type_mix}


def _mix_warnings(config: Config, achieved: dict[str, float]) -> list[str]:
    return [
        f"{sample_type} is {achieved[sample_type]:.0%} of the benchmark, "
        f"{target:.0%} was the target. Raise target_samples or check the judge thresholds."
        for sample_type, target in config.type_mix.items()
        if target - achieved[sample_type] > MIX_TOLERANCE + 1e-9
    ]


def _rejected_counts(run_dir: Path) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    for item in read_rejected(run_dir):
        counts.setdefault(item.stage, Counter())[item.reason] += 1
    return {stage: dict(reasons) for stage, reasons in counts.items()}


def run(
    config: Config,
    sources: list[Path],
    client: ModelClient,
    run_dir: Path,
    *,
    judge_client: ModelClient,
    force: bool = False,
    before_model_calls: Callable[[Estimate], None] = lambda plan: None,
) -> RunResult:
    """Run every stage in order. A stage whose output exists is skipped unless forced.

    `before_model_calls` gets the estimate before the first model call and before anything in
    the run directory changes, so raising from it (the CLI gate) leaves the run as it was.
    """
    budget = CallBudget(config.max_calls)
    client = client.with_budget(budget)
    judge_client = judge_client.with_budget(budget)

    def ask(chunks: list[Chunk]) -> None:
        before_model_calls(estimate_chunks(config, chunks, {"generate", "judge"}))

    ingested = stages.ingest(config, sources, run_dir, force=force, before_writing=ask)
    if not ingested:
        ask(read_jsonl(run_dir / stages.CHUNKS, Chunk))
    ran = {
        "ingest": ingested,
        "generate": stages.generate(config, client, run_dir, force=force),
        "dedup": stages.dedup(config, run_dir, force=force),
        "judge": stages.judge(config, judge_client, run_dir, force=force),
        "export": stages.export(run_dir, config.export_formats, force=force),
    }
    accepted = len(read_jsonl(run_dir / stages.EXPORT, ExportedSample))
    achieved = _achieved_mix(config, run_dir)
    return RunResult(
        run_dir=run_dir,
        accepted=accepted,
        rejected=_rejected_counts(run_dir),
        achieved_mix=achieved,
        warnings=[*_warnings(config), *_mix_warnings(config, achieved)],
        skipped=[name for name, did_run in ran.items() if not did_run],
    )
