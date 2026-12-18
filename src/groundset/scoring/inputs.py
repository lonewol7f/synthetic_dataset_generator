"""Read and check the two input files of `score` in full, before any model call."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from groundset.pipeline.records import ExportedSample
from groundset.pipeline.store import digest_of


class AnswersFileError(Exception):
    """The answers file cannot be read or has a mistake on a named line."""


class BenchmarkFileError(Exception):
    """The benchmark file is missing, is not a groundset JSONL export, or holds no samples."""


class PipelineAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    answer: str
    retrieved: list[str] | None = None  # None: the line has no `retrieved`; `[]`: nothing found

    @field_validator("retrieved", mode="before")
    @classmethod
    def _not_null(cls, value: object) -> object:
        """A JSON null is not "no field": absent and null mean different things."""
        if value is None:
            raise ValueError("retrieved is null")
        return value


def _numbered_lines(path: Path) -> tuple[list[tuple[int, str]], str]:
    """The numbered non-blank lines and the digest of the bytes they came from, in one read.

    Split on newlines only: `splitlines` also splits at U+2028 and U+0085 inside a string.
    """
    data = path.read_bytes()
    text = data.decode("utf-8-sig")  # some Windows tools start a file with a mark
    text = text.replace("\r\n", "\n").replace("\r", "\n")  # as `read_text` did
    lines = [(n, line) for n, line in enumerate(text.split("\n"), start=1) if line.strip()]
    return lines, digest_of(data)


def _shape_problem(error: ValidationError) -> str:
    """What is wrong with one line, in words; offending values are shown escaped."""
    first = error.errors()[0]
    field = first["loc"][0] if first["loc"] else None
    kind = first["type"]
    if kind == "json_invalid":
        return "is not valid JSON. Write one JSON object per line"
    if kind == "missing":
        return f"has no {field!r}. Each line needs id, question and answer"
    if kind == "extra_forbidden":
        return (
            f"has the unknown field {field!r}. Remove it; the fields are id, question, "
            "answer and retrieved"
        )
    if field is None:
        return "is not a JSON object. Write one JSON object per line"
    if field == "retrieved":  # the location can run on into the list, as in ('retrieved', 1)
        return (
            "has a 'retrieved' that is not a list of strings. Write it as a JSON list of "
            "strings, [] for none, or leave the field out"
        )
    return f"has a {field!r} that is not text. Write it as a JSON string"


def read_benchmark(path: Path) -> tuple[list[ExportedSample], str]:
    """The samples of a groundset JSONL export, and the digest of the bytes read."""
    try:
        lines, digest = _numbered_lines(path)
    except (OSError, UnicodeDecodeError) as err:
        raise BenchmarkFileError(
            f"Cannot read the benchmark file {str(path)!r}: {err}. Check the path and that it "
            "is the benchmark.jsonl that `groundset export` wrote."
        ) from err
    try:
        samples = [ExportedSample.model_validate_json(line) for _, line in lines]
    except ValidationError as err:
        raise BenchmarkFileError(
            f"{str(path)!r} is not a groundset JSONL export. Pass the benchmark.jsonl that "
            "`groundset export` wrote, not another format."
        ) from err
    if not samples:
        raise BenchmarkFileError(
            f"The benchmark file {str(path)!r} holds no samples, so there is nothing to score. "
            "If every sample was rejected, read rejected.jsonl in the run folder, fix the cause "
            "and run again; otherwise check the path."
        )
    return samples, digest


def read_answers(
    path: Path, samples: list[ExportedSample]
) -> tuple[dict[str, PipelineAnswer], str]:
    """Every answer by sample id, checked against the benchmark, and the bytes' digest."""
    questions = {s.id: s.question for s in samples}
    try:
        lines, digest = _numbered_lines(path)
    except (OSError, UnicodeDecodeError) as err:
        raise AnswersFileError(
            f"Cannot read the answers file {str(path)!r}: {err}. Check the path and that it is "
            "a UTF-8 text file."
        ) from err
    answers: dict[str, tuple[int, PipelineAnswer]] = {}
    for number, line in lines:
        where = f"Answers file line {number}"
        try:
            answer = PipelineAnswer.model_validate_json(line)
        except ValidationError as err:
            raise AnswersFileError(f"{where} {_shape_problem(err)}.") from err
        if answer.id not in questions:
            raise AnswersFileError(
                f"{where} has the id {answer.id!r}, which is not in the benchmark. "
                "Use the ids from the benchmark file."
            )
        if answer.id in answers:
            raise AnswersFileError(
                f"{where} repeats the id {answer.id!r} from line {answers[answer.id][0]}. "
                "Keep one answer per id."
            )
        if answer.question != questions[answer.id]:
            raise AnswersFileError(
                f"{where} has a question for id {answer.id!r} that differs from the "
                "benchmark's: the benchmark has changed since these answers were made. "
                "Run your pipeline on the current benchmark again."
            )
        answers[answer.id] = (number, answer)
    return {id_: answer for id_, (_, answer) in answers.items()}, digest
