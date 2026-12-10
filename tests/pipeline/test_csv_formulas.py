"""A spreadsheet must show exported text, never run it as a formula."""

import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from datasets import load_from_disk

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages
from groundset.pipeline.export import OUTPUTS
from groundset.pipeline.runner import run
from tests.pipeline.conftest import judge_reply, make_config, reply


def exported(tmp_path: Path, tea: Path, question: str, answer: str = "80") -> Path:
    """The export folder, in every format, for a run with one sample."""
    run_dir = tmp_path / "run"
    run(
        make_config(target_samples=1, overgenerate=1),
        [tea],
        ModelClient(StubBackend([reply(question, answer)])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )
    stages.export(run_dir, ["jsonl", "csv", "parquet", "hf"])
    return run_dir / "export"


def csv_row(folder: Path) -> dict[str, str]:
    with (folder / OUTPUTS["csv"]).open(newline="") as handle:
        [row] = list(csv.DictReader(handle))
    return row


@pytest.mark.parametrize("start", ["=", "+", "-", "@", "\t", "\r"])
def test_a_cell_that_could_start_a_formula_is_prefixed_in_csv(
    tmp_path: Path, tea: Path, start: str
) -> None:
    folder = exported(tmp_path, tea, question=f"{start}1+1", answer=f"{start}2")

    row = csv_row(folder)
    assert row["question"] == f"'{start}1+1"
    assert row["answer"] == f"'{start}2"


def test_the_other_formats_keep_the_exact_text(tmp_path: Path, tea: Path) -> None:
    folder = exported(tmp_path, tea, question="=1+1")

    jsonl = json.loads((folder / OUTPUTS["jsonl"]).read_text())
    parquet = pq.read_table(folder / OUTPUTS["parquet"]).to_pylist()
    hf = load_from_disk(str(folder / OUTPUTS["hf"]))
    assert jsonl["question"] == "=1+1"
    assert parquet[0]["question"] == "=1+1"
    assert hf[0]["question"] == "=1+1"


def test_other_cells_are_unchanged_in_csv(tmp_path: Path, tea: Path) -> None:
    folder = exported(tmp_path, tea, question="Is 1+1 = 2?", answer=" -1 is not")

    row = csv_row(folder)
    assert row["question"] == "Is 1+1 = 2?"
    assert row["answer"] == " -1 is not"
    assert row["source_document"] == "tea.md"


def test_text_taken_from_the_source_document_is_prefixed_too(tmp_path: Path) -> None:
    source = tmp_path / "=sheet.md"
    source.write_text("=HYPERLINK(1) is written in this document.")

    row = csv_row(exported(tmp_path, source, question="What is written?"))

    assert row["source_document"] == "'=sheet.md"
    assert row["chunk_text"].startswith("'=HYPERLINK(1)")
