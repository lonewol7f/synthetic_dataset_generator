import hashlib
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, StrictBool

from groundset.pipeline.records import Chunk, RejectedSample, Sample

Model = TypeVar("Model", bound=BaseModel)
Unit = TypeVar("Unit", bound=BaseModel)

REJECTED = "rejected.jsonl"


def write_text(path: Path, text: str) -> None:
    """Write through a temporary file, so an interrupted write never leaves a partial output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text)
    os.replace(temp, path)


def jsonl_text(items: Sequence[BaseModel]) -> str:
    return "".join(item.model_dump_json() + "\n" for item in items)


def write_jsonl(path: Path, items: Sequence[BaseModel]) -> None:
    write_text(path, jsonl_text(items))


def split_lines(text: str) -> list[str]:
    """Split at Windows, lone carriage return and Unix line ends, as reading as text does.

    Not `splitlines`: it also splits at U+2028 and U+0085 inside a string.
    """
    return text.replace("\r\n", "\n").replace("\r", "\n").split("\n")


def parse_jsonl(text: str, model: type[Model]) -> list[Model]:
    """Records of a JSONL text; a leading byte order mark and lines of only spaces are ignored."""
    lines = split_lines(text.removeprefix("\ufeff"))
    return [model.model_validate_json(line) for line in lines if line.strip(" \t")]


class MissingInputError(Exception):
    """A stage was run before the stage that produces its input."""


def require(run_dir: Path, filename: str | Path, earlier_stage: str) -> None:
    if not (run_dir / filename).exists():
        raise MissingInputError(
            f"{run_dir / filename} does not exist. Run `groundset {earlier_stage}` on "
            f"{run_dir} first."
        )


STAGES_BEFORE_JUDGED = ("generate", "dedup", "judge")  # what makes `judged.jsonl` and the chunks


def records_of(data: bytes, model: type[Model]) -> list[Model] | None:
    """The records, or None when a line can't be read; an empty or edited file still reads."""
    try:
        return parse_jsonl(data.decode(), model)
    except ValueError:  # not UTF-8, not JSON, or the wrong shape
        return None


def saved_records(path: Path, model: type[Model]) -> list[Model] | None:
    try:
        return records_of(path.read_bytes(), model)
    except OSError:
        return None


def require_records(
    run_dir: Path, filename: str, data: bytes, model: type[Model], earlier_stage: str
) -> list[Model]:
    records = records_of(data, model)
    if records is None:
        raise MissingInputError(
            f"{run_dir / filename} can't be read: it is not text, or a line is not a complete "
            f"record. Run `groundset {earlier_stage}` on {run_dir} first."
        )
    return records


def require_chunks(
    run_dir: Path,
    samples: Iterable[Sample],
    chunks: Iterable[Chunk],
    source: str,
    chunks_file: str,
    first: Sequence[str],
) -> None:
    """Every sample's chunk must be among the chunks; if not, name the stages to run first."""
    known = {chunk.id for chunk in chunks}
    if all(sample.chunk_id in known for sample in samples):
        return
    order = ", then ".join(f"`groundset {name}`" for name in first)
    raise MissingInputError(
        f"The samples in {run_dir / source} come from chunks that are not in "
        f"{run_dir / chunks_file}. Run {order} on {run_dir} first; add --force to a stage "
        "that is skipped."
    )


def read_jsonl(path: Path, model: type[Model]) -> list[Model]:
    return parse_jsonl(path.read_text(), model)


def is_current(output: Path, *inputs: Path) -> bool:
    """Current means it exists and no input is newer."""
    return output.exists() and all(
        path.stat().st_mtime_ns <= output.stat().st_mtime_ns for path in inputs
    )


def digest_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


InputRecord = dict[str, str] | Literal["missing", "unfinished", "damaged"]


def _record_path(directory: Path, stage: str) -> Path:
    return directory / f"{stage}.inputs.json"


class _InputRecordFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    finished: StrictBool
    digests: dict[str, str] | None = None


def mark_unfinished(directory: Path, stage: str) -> None:
    """Call before the work starts: until `save_input_record`, no output counts as finished."""
    record = _InputRecordFile(finished=False)
    write_text(_record_path(directory, stage), record.model_dump_json())


def save_input_record(directory: Path, stage: str, digests: Mapping[str, str]) -> None:
    """Keep one digest per input role (never a file name), once the output is complete."""
    record = _InputRecordFile(finished=True, digests=dict(digests))
    write_text(_record_path(directory, stage), record.model_dump_json())


def read_input_record(directory: Path, stage: str) -> InputRecord:
    """The saved digests, or why there are none: no record, an unfinished one, or a damaged one."""
    try:
        text = _record_path(directory, stage).read_text()
        record = _InputRecordFile.model_validate_json(text)
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError):  # not UTF-8, not JSON, or the wrong shape
        return "damaged"
    if not record.finished:
        return "unfinished"
    return record.digests if record.digests is not None else "damaged"


def inputs_unchanged(directory: Path, stage: str, digests: Mapping[str, str]) -> bool:
    """True only for a finished record equal to `digests`; any other record counts as changed."""
    return read_input_record(directory, stage) == dict(digests)


@dataclass(frozen=True)
class StageInput:
    """A run directory file a stage reads: its role, its path and the bytes that were read."""

    role: str
    path: Path
    data: bytes


MISSING_FILE = "missing"  # the digest of an optional input that doesn't exist; not a hex digest


def input_digests(inputs: Sequence[StageInput]) -> dict[str, str]:
    return {item.role: digest_of(item.data) for item in inputs}


def output_finished(
    directory: Path,
    stage: str,
    output: Path,
    digests: Mapping[str, str],
    dated_current: Callable[[], bool],
    undamaged: Callable[[], bool] = lambda: True,
) -> bool:
    """Whether an output was made from inputs with these digests.

    With no record (made before records) `dated_current` decides, damage included. An unfinished
    or unreadable record, a missing output and a damaged one (`undamaged`) count as changed.
    """
    if not output.exists():
        return False
    record = read_input_record(directory, stage)
    if record == "missing":
        return dated_current()
    return record == dict(digests) and undamaged()


def stage_finished(
    directory: Path, stage: str, output: Path, inputs: Sequence[StageInput], model: type[Model]
) -> bool:
    """A stage whose inputs are all required files; an output not made of `model` is damaged."""
    paths = [item.path for item in inputs]

    def readable() -> bool:
        return saved_records(output, model) is not None

    return output_finished(
        directory,
        stage,
        output,
        input_digests(inputs),
        lambda: is_current(output, *paths) and readable(),
        readable,
    )


def read_rejected(run_dir: Path) -> list[RejectedSample]:
    """Every rejected sample that can be read; a line that can't be adds none, nor does no file."""
    try:
        text = (run_dir / REJECTED).read_bytes().decode("utf-8", "surrogateescape")
    except OSError:
        return []
    records = []
    for line in split_lines(text.removeprefix("\ufeff")):
        try:
            records.append(RejectedSample.model_validate_json(line))
        except ValueError:  # blank, not UTF-8, cut, or the wrong shape
            continue
    return records


def replace_rejected(run_dir: Path, stage: str, items: Sequence[RejectedSample]) -> None:
    """Rejected samples from every stage share one file; a stage replaces only its own."""
    others = [r for r in read_rejected(run_dir) if r.stage != stage]
    write_jsonl(run_dir / REJECTED, [*others, *items])


def _progress_path(directory: Path, stage: str) -> Path:
    return directory / f"{stage}.progress.jsonl"


def _progress_record_stage(stage: str) -> str:
    """The input record of a stage's saved progress is kept as `<stage>.progress.inputs.json`."""
    return f"{stage}.progress"


def _reusable(
    directory: Path,
    stage: str,
    digests: Mapping[str, str],
    dated_inputs: Sequence[Path] | None,
    force: bool,
) -> bool:
    """Saved progress is reused unless forced; otherwise `output_finished` decides.

    Without `dated_inputs`, progress that has no record at all is not reused.
    """
    path = _progress_path(directory, stage)
    if force:
        return False
    return output_finished(
        directory,
        _progress_record_stage(stage),
        path,
        digests,
        lambda: dated_inputs is not None and is_current(path, *dated_inputs),
    )


def _read_progress(
    directory: Path,
    stage: str,
    digests: Mapping[str, str],
    dated_inputs: Sequence[Path] | None,
    force: bool,
    unit: type[Unit],
    key: Callable[[Unit], str],
) -> dict[str, Unit] | None:
    """The saved units by key, or `None` when nothing in the file may be reused.

    That is so when `_reusable` says no, or when any line can't be read or the last line has
    no line end: such a last line may read well, but `Progress.add` would put the next unit
    on the same line.
    """
    if not _reusable(directory, stage, digests, dated_inputs, force):
        return None
    try:
        text = _progress_path(directory, stage).read_text()
        if text and not text.endswith(("\n", "\r")):
            return None
        return {key(item): item for item in parse_jsonl(text, unit)}
    except (OSError, ValueError):  # not UTF-8, or a line that isn't a unit
        return None


class Progress(Generic[Unit]):
    """Units a stage finished, kept in a file beside its output so an interrupted stage can resume.

    A unit is one record of type `unit`; `key` names the unit it finishes. `digests` (one per
    input role) are saved beside the progress and must match for it to be reused. `dated_inputs`
    is for a stage whose progress may predate digests: the files it read, compared by date.
    """

    def __init__(
        self,
        directory: Path,
        stage: str,
        *,
        digests: Mapping[str, str],
        dated_inputs: Sequence[Path] | None = None,
        force: bool,
        unit: type[Unit],
        key: Callable[[Unit], str],
    ) -> None:
        self.path = _progress_path(directory, stage)
        self._record = (directory, _progress_record_stage(stage))
        units = _read_progress(directory, stage, digests, dated_inputs, force, unit, key)
        self.done = units or {}
        if units is None:
            self.path.unlink(missing_ok=True)
        save_input_record(*self._record, digests)  # after old progress is gone, before any unit

    @staticmethod
    def saved(
        directory: Path,
        stage: str,
        *,
        digests: Mapping[str, str],
        dated_inputs: Sequence[Path] | None = None,
        force: bool,
        unit: type[Unit],
        key: Callable[[Unit], str],
    ) -> dict[str, Unit]:
        """The units that would be reused, by key. Changes nothing, so it is safe before asking."""
        return _read_progress(directory, stage, digests, dated_inputs, force, unit, key) or {}

    def add(self, unit: Unit) -> None:
        with self.path.open("a") as handle:
            handle.write(unit.model_dump_json() + "\n")

    def finish(self) -> None:
        self.path.unlink(missing_ok=True)  # before its digests, so verdicts never outlive them
        _record_path(*self._record).unlink(missing_ok=True)
