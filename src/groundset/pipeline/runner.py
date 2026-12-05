from collections import Counter
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel

from groundset.config import Config
from groundset.models.client import ModelClient
from groundset.pipeline import stages
from groundset.pipeline.chunk import SOURCE_SUFFIXES
from groundset.pipeline.records import ExportedSample, RejectedSample
from groundset.pipeline.store import REJECTED, read_jsonl


class RunResult(BaseModel):
    run_dir: Path
    accepted: int
    rejected: dict[str, dict[str, int]]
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


def _rejected_counts(run_dir: Path) -> dict[str, dict[str, int]]:
    counts: dict[str, Counter[str]] = {}
    for item in read_jsonl(run_dir / REJECTED, RejectedSample):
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
) -> RunResult:
    """Run every stage in order. A stage whose output exists is skipped unless forced."""
    ran = {
        "ingest": stages.ingest(config, sources, run_dir, force=force),
        "generate": stages.generate(config, client, run_dir, force=force),
        "dedup": stages.dedup(config, run_dir, force=force),
        "judge": stages.judge(config, judge_client, run_dir, force=force),
        "export": stages.export(run_dir, force=force),
    }
    accepted = len(read_jsonl(run_dir / stages.EXPORT, ExportedSample))
    return RunResult(
        run_dir=run_dir,
        accepted=accepted,
        rejected=_rejected_counts(run_dir),
        warnings=_warnings(config),
        skipped=[name for name, did_run in ran.items() if not did_run],
    )
