import os
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel

from groundset.pipeline.records import RejectedSample

Model = TypeVar("Model", bound=BaseModel)
Unit = TypeVar("Unit", bound=BaseModel)

REJECTED = "rejected.jsonl"


def write_jsonl(path: Path, items: Sequence[BaseModel]) -> None:
    """Write through a temporary file, so an interrupted write never leaves a partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text("".join(item.model_dump_json() + "\n" for item in items))
    os.replace(temp, path)


def read_jsonl(path: Path, model: type[Model]) -> list[Model]:
    """Split on newlines only: `splitlines` also splits at U+2028 and U+0085 inside a string."""
    return [model.model_validate_json(line) for line in path.read_text().split("\n") if line]


def is_current(output: Path, *inputs: Path) -> bool:
    """Current means it exists and no input is newer."""
    return output.exists() and all(
        path.stat().st_mtime_ns <= output.stat().st_mtime_ns for path in inputs
    )


def replace_rejected(run_dir: Path, stage: str, items: Sequence[RejectedSample]) -> None:
    """Rejected samples from every stage share one file; a stage replaces only its own."""
    path = run_dir / REJECTED
    others = (
        [r for r in read_jsonl(path, RejectedSample) if r.stage != stage] if path.exists() else []
    )
    write_jsonl(path, [*others, *items])


class Progress(Generic[Unit]):
    """Units a stage finished, kept in a file beside its output so an interrupted stage can resume.

    A unit is one record of type `unit`; `key` names the unit it finishes.
    """

    def __init__(
        self,
        directory: Path,
        stage: str,
        *inputs: Path,
        force: bool,
        unit: type[Unit],
        key: Callable[[Unit], str],
    ) -> None:
        self.path = directory / f"{stage}.progress.jsonl"
        stale = self.path.exists() and not is_current(self.path, *inputs)
        if force or stale:
            self.path.unlink(missing_ok=True)
        self.done = (
            {key(item): item for item in read_jsonl(self.path, unit)} if self.path.exists() else {}
        )

    def add(self, unit: Unit) -> None:
        with self.path.open("a") as handle:
            handle.write(unit.model_dump_json() + "\n")

    def finish(self) -> None:
        self.path.unlink(missing_ok=True)
