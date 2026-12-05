import os
from collections.abc import Sequence
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from groundset.pipeline.records import ProgressUnit, RejectedSample

Model = TypeVar("Model", bound=BaseModel)

REJECTED = "rejected.jsonl"


def write_jsonl(path: Path, items: Sequence[BaseModel]) -> None:
    """Write through a temporary file, so an interrupted write never leaves a partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text("".join(item.model_dump_json() + "\n" for item in items))
    os.replace(temp, path)


def read_jsonl(path: Path, model: type[Model]) -> list[Model]:
    return [model.model_validate_json(line) for line in path.read_text().splitlines() if line]


def replace_rejected(run_dir: Path, stage: str, items: Sequence[RejectedSample]) -> None:
    """Rejected samples from every stage share one file; a stage replaces only its own."""
    path = run_dir / REJECTED
    others = (
        [r for r in read_jsonl(path, RejectedSample) if r.stage != stage] if path.exists() else []
    )
    write_jsonl(path, [*others, *items])


class Progress:
    """Units a stage finished, kept in a file beside the run so an interrupted stage can resume."""

    def __init__(self, run_dir: Path, stage: str, *inputs: Path, force: bool) -> None:
        self.path = run_dir / f"{stage}.progress.jsonl"
        stale = self.path.exists() and any(
            path.stat().st_mtime_ns > self.path.stat().st_mtime_ns for path in inputs
        )
        if force or stale:
            self.path.unlink(missing_ok=True)
        self.done = (
            {unit.key: unit for unit in read_jsonl(self.path, ProgressUnit)}
            if self.path.exists()
            else {}
        )

    def add(self, unit: ProgressUnit) -> None:
        with self.path.open("a") as handle:
            handle.write(unit.model_dump_json() + "\n")

    def finish(self) -> None:
        self.path.unlink(missing_ok=True)
