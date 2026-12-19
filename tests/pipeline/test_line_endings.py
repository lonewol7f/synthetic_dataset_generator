"""Run directory files saved with other line endings or blank lines are read as before."""

import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages
from tests.pipeline.conftest import (
    LONG_AGO,
    QUESTIONS,
    judge_reply,
    make_config,
    read_jsonl,
    reply,
)
from tests.pipeline.test_stage_contents import FILES
from tests.pipeline.test_stage_contents import READS as STAGE_READS

REVIEWS = "review_decisions.jsonl"
FILE_NAMES = {**FILES, "judged": "judged.jsonl"}
OUTPUTS = {
    "generate": "generated.jsonl",
    "dedup": "deduped.jsonl",
    "judge": "judged.jsonl",
    "export": "export/benchmark.jsonl",
}
READS = [*STAGE_READS, ("export", "judged"), ("export", "chunks")]
ENDINGS: dict[str, Callable[[str], str]] = {
    "windows with a blank last line": lambda text: text.replace("\n", "\r\n") + "\r\n",
    "lone carriage returns": lambda text: text.replace("\n", "\r"),
    "a blank line between records": lambda text: text.replace("\n", "\n\n", 1),
    "a byte order mark": lambda text: "\ufeff" + text,
    "a last line of two spaces": lambda text: text + "  ",
    "a line of spaces between records": lambda text: text.replace("\n", "\n  \n", 1),
}


def resave(path: Path, ending: str) -> None:
    """The same records with other line endings, and a date older than anything the run wrote."""
    text = path.read_text()
    assert len(text.splitlines()) == len(QUESTIONS)  # several records, so line ends matter
    path.write_bytes(ENDINGS[ending](text).encode())
    os.utime(path, ns=(LONG_AGO, LONG_AGO))


def run_stage(stage: str, run_dir: Path) -> bool:
    """Run one stage with the stub model, which gives the answers of the finished run."""
    config = make_config()
    if stage == "generate":
        gen = StubBackend([reply(q, f"Answer {i}") for i, q in enumerate(QUESTIONS)])
        return stages.generate(config, ModelClient(gen), run_dir)
    if stage == "dedup":
        return stages.dedup(config, run_dir)
    if stage == "judge":
        return stages.judge(config, ModelClient(StubBackend([judge_reply()] * 3)), run_dir)
    return stages.export(run_dir)


@pytest.mark.parametrize("ending", list(ENDINGS))
@pytest.mark.parametrize(("stage", "file"), READS)
def test_a_file_saved_with_other_line_endings_makes_the_stage_run_again_with_the_same_records(
    finished: Path, stage: str, file: str, ending: str
) -> None:
    output = finished / OUTPUTS[stage]
    before = output.read_bytes()
    resave(finished / FILE_NAMES[file], ending)

    assert run_stage(stage, finished)

    assert output.read_bytes() == before


@pytest.mark.parametrize("ending", list(ENDINGS))
def test_a_stage_skips_when_a_file_with_other_line_endings_is_unchanged(
    finished: Path, ending: str
) -> None:
    resave(finished / "chunks.jsonl", ending)
    assert run_stage("generate", finished)

    assert not run_stage("generate", finished)


@pytest.mark.parametrize("ending", list(ENDINGS))
def test_a_decisions_file_with_other_line_endings_is_followed(finished: Path, ending: str) -> None:
    sample_id = str(read_jsonl(finished / "judged.jsonl")[0]["id"])
    decision = json.dumps({"sample_id": sample_id, "verdict": "reject", "note": "wrong"})
    (finished / REVIEWS).write_bytes(ENDINGS[ending](decision + "\n").encode())
    os.utime(finished / REVIEWS, ns=(LONG_AGO, LONG_AGO))

    assert stages.export(finished)

    assert sample_id not in {r["id"] for r in read_jsonl(finished / "export" / "benchmark.jsonl")}
    rejected = [r for r in read_jsonl(finished / "rejected.jsonl") if r["stage"] == "review"]
    assert [(r["sample_id"], r["note"]) for r in rejected] == [(sample_id, "wrong")]


def test_raw_line_separator_characters_inside_a_string_load_unchanged(finished: Path) -> None:
    path = finished / "generated.jsonl"
    rows = read_jsonl(path)
    rows[0]["question"] = "a\u2028b\u2029c\u0085d?"
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    os.utime(path, ns=(LONG_AGO, LONG_AGO))

    assert run_stage("dedup", finished)

    assert read_jsonl(finished / "deduped.jsonl")[0]["question"] == "a\u2028b\u2029c\u0085d?"
