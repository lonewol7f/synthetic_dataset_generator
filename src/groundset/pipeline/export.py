import csv
from collections.abc import Sequence
from pathlib import Path

from groundset.config import ExportFormat
from groundset.pipeline.records import (
    Chunk,
    ExportedSample,
    ExportMeta,
    JudgedSample,
    ReviewMeta,
)
from groundset.pipeline.review import ReviewDecision
from groundset.pipeline.store import write_jsonl

# Where each format lands inside the run's export folder. JSONL is always written: the
# other formats derive from it, and `run` counts accepted samples from it.
OUTPUTS: dict[ExportFormat, str] = {
    "jsonl": "benchmark.jsonl",
    "csv": "benchmark.csv",
    "parquet": "benchmark.parquet",
    "hf": "benchmark_hf",
}

# A spreadsheet runs a cell that starts with one of these as a formula.
FORMULA_STARTS = ("=", "+", "-", "@", "\t", "\r")


class MissingExtraError(Exception):
    """A feature needs an optional dependency that is not installed."""

    def __init__(self, need: str, extra: str) -> None:
        # --inexact keeps the extras already installed; plain `uv sync` would remove them.
        super().__init__(
            f"{need}. Install it from your groundset clone with: "
            f"uv sync --frozen --inexact --no-dev --extra {extra}"
        )


def _reviewed(
    sample: JudgedSample, chunk: Chunk, decision: ReviewDecision | None
) -> ExportedSample | None:
    """Apply a review decision: None when rejected, edited text and a record in meta otherwise."""
    question, answer, review = sample.question, sample.answer, None
    if decision is not None:
        if decision.verdict == "reject":
            return None
        review = ReviewMeta(verdict=decision.verdict)
        if decision.verdict == "edit":
            review.original_question = question if decision.question else None
            review.original_answer = answer if decision.answer else None
            question, answer = decision.question or question, decision.answer or answer
    return ExportedSample(
        id=sample.id,
        question=question,
        answer=answer,
        sample_type=sample.sample_type,
        chunk_text=chunk.text,
        chunk_id=sample.chunk_id,
        source_document=chunk.source_document,
        meta=ExportMeta(
            generator_model=sample.generator_model,
            judge_model=sample.judge_model,
            prompt_version=sample.prompt_version,
            rubric_version=sample.rubric_version,
            scores=sample.scores,
            review=review,
        ),
    )


def to_exported(
    samples: Sequence[JudgedSample],
    chunks: Sequence[Chunk],
    decisions: dict[str, ReviewDecision],
) -> list[ExportedSample]:
    by_id = {chunk.id: chunk for chunk in chunks}
    exported = (
        _reviewed(sample, by_id[sample.chunk_id], decisions.get(sample.id)) for sample in samples
    )
    return [sample for sample in exported if sample is not None]


def _flat_rows(samples: Sequence[ExportedSample]) -> list[dict[str, str]]:
    """Flat rows for the tabular formats: `meta` becomes one JSON string column."""
    rows = []
    for sample in samples:
        row = sample.model_dump(exclude={"meta"})
        row["meta"] = sample.meta.model_dump_json()
        rows.append(row)
    return rows


def _columns(rows: list[dict[str, str]]) -> dict[str, list[str]]:
    return {name: [row[name] for row in rows] for name in ExportedSample.model_fields}


def write_export(
    samples: Sequence[ExportedSample], out_dir: Path, formats: Sequence[ExportFormat]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / OUTPUTS["jsonl"], samples)
    rows = _flat_rows(samples)
    if "csv" in formats:
        _write_csv(out_dir / OUTPUTS["csv"], rows)
    if "parquet" in formats:
        _write_parquet(out_dir / OUTPUTS["parquet"], rows)
    if "hf" in formats:
        _write_hf(out_dir / OUTPUTS["hf"], rows)


def _escape_formula(cell: str) -> str:
    return f"'{cell}" if cell.startswith(FORMULA_STARTS) else cell


def _write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = [*ExportedSample.model_fields.keys()]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            {name: _escape_formula(cell) for name, cell in row.items()} for row in rows
        )


def _write_parquet(path: Path, rows: list[dict[str, str]]) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as err:
        raise MissingExtraError("Parquet export needs pyarrow", "parquet") from err
    schema = pa.schema([(name, pa.string()) for name in ExportedSample.model_fields])
    pq.write_table(pa.table(_columns(rows), schema=schema), path)


def _write_hf(path: Path, rows: list[dict[str, str]]) -> None:
    try:
        from datasets import Dataset, Features, Value
    except ImportError as err:
        raise MissingExtraError("Hugging Face export needs datasets", "hf") from err
    features = Features({name: Value("string") for name in ExportedSample.model_fields})
    Dataset.from_dict(_columns(rows), features=features).save_to_disk(str(path))
