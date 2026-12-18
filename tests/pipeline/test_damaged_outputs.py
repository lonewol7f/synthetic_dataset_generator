"""A damaged output of a run counts as changed: its stage runs again, with no traceback."""

import json
import os
from pathlib import Path

import pytest

from groundset.config import ExportFormat
from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages
from groundset.pipeline.review import ReviewDecision, save_decision
from groundset.pipeline.runner import RunResult, run
from groundset.pipeline.store import MissingInputError
from tests.pipeline.conftest import (
    GENERATION_REPLIES,
    LONG_AGO,
    QUESTIONS,
    judge_reply,
    make_config,
    read_jsonl,
)
from tests.pipeline.test_changed_run_files import snapshot

BENCHMARK = "export/benchmark.jsonl"
NOT_TEXT = b"\xff\xfe\x00 not text"


def damage(data: bytes, kind: str) -> bytes:
    lines = data.split(b"\n")
    return {
        "emptied": b"",
        "cut-in-a-line": lines[0] + b"\n" + lines[1][:30],
        "cut-at-a-line-end": b"\n".join(lines[:2]) + b"\n",
        "not-text": NOT_TEXT,
        "question": data.replace(QUESTIONS[0].encode(), b"Edited question?"),  # these read well
        "byte-order-mark": b"\xef\xbb\xbf" + data,
        "no-last-line-end": data.removesuffix(b"\n"),
    }[kind]


def rerun(run_dir: Path, source: Path, generated: int = 0, judged: int = 0) -> RunResult:
    return run(
        make_config(),
        [source],
        ModelClient(StubBackend(GENERATION_REPLIES[:generated])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()] * judged)),
    )


def ids(path: Path) -> list[str]:
    return sorted(str(r["id"]) for r in read_jsonl(path))


@pytest.mark.parametrize(
    ("kind", "written_again"),
    [
        ("emptied", True),
        ("cut-in-a-line", True),
        ("cut-at-a-line-end", True),
        ("not-text", True),
        ("question", False),
        ("byte-order-mark", False),
        ("no-last-line-end", False),
        ("all-rejected", False),  # an empty benchmark is right
    ],
)
def test_a_damaged_benchmark_is_written_again_and_a_readable_one_is_left_as_it_is(
    finished: Path, kettle: Path, kind: str, written_again: bool
) -> None:
    if kind == "all-rejected":
        for sample_id in ids(finished / "judged.jsonl"):
            save_decision(finished, ReviewDecision(sample_id=sample_id, verdict="reject", note="x"))
        assert stages.export(finished)
    path = finished / BENCHMARK
    before = path.read_bytes()
    if kind != "all-rejected":
        path.write_bytes(damage(before, kind))

    result = rerun(finished, kettle)

    assert ("export" not in result.skipped) is written_again
    assert (path.read_bytes() == before) is (written_again or kind == "all-rejected")
    assert rerun(finished, kettle).skipped == ["ingest", "generate", "dedup", "judge", "export"]


@pytest.mark.parametrize(
    ("filename", "kind", "skipped", "written_again"),
    [
        ("generated.jsonl", "cut-in-a-line", ["ingest", "dedup", "judge", "export"], True),
        ("generated.jsonl", "not-text", ["ingest", "dedup", "judge", "export"], True),
        ("deduped.jsonl", "cut-in-a-line", ["ingest", "generate", "judge", "export"], True),
        ("generated.jsonl", "emptied", ["ingest", "generate"], False),  # these read well
        ("generated.jsonl", "question", ["ingest", "generate"], False),
    ],
)
def test_a_damaged_generated_or_deduped_file_makes_its_stage_run_again_and_not_the_rest(
    finished: Path, kettle: Path, filename: str, kind: str, skipped: list[str], written_again: bool
) -> None:
    path = finished / filename
    before = path.read_bytes()
    path.write_bytes(damage(before, kind))

    result = rerun(finished, kettle, generated=3 if filename == "generated.jsonl" else 0, judged=3)

    assert result.skipped == skipped
    assert (path.read_bytes() == before) is written_again


def test_a_cut_judged_file_makes_judge_and_export_run_again_and_keeps_the_review_rejection(
    finished: Path, kettle: Path
) -> None:
    first = ids(finished / "judged.jsonl")[0]
    save_decision(finished, ReviewDecision(sample_id=first, verdict="reject", note="wrong"))
    assert stages.export(finished)
    path = finished / "judged.jsonl"
    path.write_bytes(damage(path.read_bytes(), "cut-in-a-line"))
    result = rerun(finished, kettle, judged=3)
    assert result.skipped == ["ingest", "generate", "dedup"]
    assert first not in ids(finished / BENCHMARK)
    review = [r for r in read_jsonl(finished / "rejected.jsonl") if r["stage"] == "review"]
    assert [(r["sample_id"], r["note"]) for r in review] == [(first, "wrong")]
    assert rerun(finished, kettle).skipped == ["ingest", "generate", "dedup", "judge", "export"]


@pytest.mark.parametrize(
    ("stage", "filename", "first"),
    [
        ("dedup", "generated.jsonl", "generate"),
        ("judge", "deduped.jsonl", "dedup"),
        ("export", "judged.jsonl", "judge"),
    ],
)
@pytest.mark.parametrize("kind", ["cut-in-a-line", "not-text"])
def test_a_stage_on_its_own_with_a_damaged_input_names_the_stage_to_run_first(
    finished: Path, stage: str, filename: str, first: str, kind: str
) -> None:
    config = make_config()
    path = finished / filename
    path.write_bytes(damage(path.read_bytes(), kind))
    before = snapshot(finished)

    def run_stage(name: str, client: ModelClient) -> object:
        return {
            "generate": lambda: stages.generate(config, client, finished),
            "dedup": lambda: stages.dedup(config, finished),
            "judge": lambda: stages.judge(config, client, finished),
            "export": lambda: stages.export(finished),
        }[name]()

    with pytest.raises(MissingInputError) as err:
        run_stage(stage, ModelClient(StubBackend([])))

    assert f"groundset {first}" in str(err.value)
    assert snapshot(finished) == before

    run_stage(first, ModelClient(StubBackend(GENERATION_REPLIES + [judge_reply()] * 3)))
    run_stage(stage, ModelClient(StubBackend([judge_reply()] * 3)))


@pytest.mark.parametrize("kind", ["cut-in-a-line", "not-text", "deleted"])
def test_a_damaged_rejected_file_is_skipped_counts_what_it_can_read_and_takes_a_new_rejection(
    finished: Path, kettle: Path, kind: str
) -> None:
    kept = json.dumps({"stage": "generate", "reason": "invalid_output", "chunk_id": "c-1"})
    path = finished / "rejected.jsonl"
    tails = {"cut-in-a-line": b'\n{"stage": "dedup", "reas', "not-text": b"\n" + NOT_TEXT}
    if kind == "deleted":
        path.unlink()
    else:
        path.write_bytes(kept.encode() + tails[kind])
    result = rerun(finished, kettle)
    assert result.skipped == ["ingest", "generate", "dedup", "judge", "export"]
    assert result.rejected == ({} if kind == "deleted" else {"generate": {"invalid_output": 1}})
    first = ids(finished / "judged.jsonl")[0]
    save_decision(finished, ReviewDecision(sample_id=first, verdict="reject", note="wrong"))
    assert stages.export(finished)
    assert first not in ids(finished / BENCHMARK)
    left = [(r["stage"], r.get("sample_id")) for r in read_jsonl(finished / "rejected.jsonl")]
    assert left == ([] if kind == "deleted" else [("generate", None)]) + [("review", first)]


@pytest.mark.parametrize("fmt", ["csv", "parquet"])
def test_an_emptied_csv_or_parquet_file_is_written_again_by_the_next_export(
    finished: Path, fmt: ExportFormat
) -> None:
    if fmt == "parquet":
        pytest.importorskip("pyarrow")
    assert stages.export(finished, ["jsonl", fmt])
    path = finished / "export" / f"benchmark.{fmt}"
    path.write_bytes(b"")
    assert stages.export(finished, ["jsonl", fmt])
    assert path.stat().st_size > 0


def as_old_run(run_dir: Path) -> None:
    for record in run_dir.glob("*.inputs.json"):
        record.unlink()


def rewrite(path: Path, data: bytes) -> None:
    stat = path.stat()
    path.write_bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


@pytest.mark.parametrize(
    ("filename", "kind", "stage", "again"),
    [
        ("generated.jsonl", "cut-in-a-line", "generate", True),
        (BENCHMARK, "emptied", "export", True),
        (BENCHMARK, "cut-in-a-line", "export", True),
        (BENCHMARK, "cut-at-a-line-end", "export", False),  # readable: it may be reviewed
    ],
)
def test_in_a_run_made_before_records_damage_makes_its_stage_run_again(
    finished: Path, kettle: Path, filename: str, kind: str, stage: str, again: bool
) -> None:
    as_old_run(finished)
    path = finished / filename
    before = path.read_bytes()
    rewrite(path, damage(before, kind))

    result = rerun(finished, kettle, generated=3, judged=3)

    assert (stage not in result.skipped) is again
    assert (path.read_bytes() == before) is again


def test_in_a_run_made_before_records_unreadable_decisions_do_not_stop_a_skipped_export(
    finished: Path,
) -> None:
    as_old_run(finished)
    reviews = finished / "review_decisions.jsonl"
    reviews.write_bytes(b'{"sample_id": "a", "verd')
    os.utime(reviews, ns=(LONG_AGO, LONG_AGO))
    assert not stages.export(finished)


def test_in_a_run_made_before_records_an_emptied_csv_leaves_a_readable_benchmark_alone(
    finished: Path,
) -> None:
    assert stages.export(finished, ["jsonl", "csv"])
    as_old_run(finished)
    benchmark = finished / BENCHMARK
    short = damage(benchmark.read_bytes(), "cut-at-a-line-end")
    rewrite(finished / "export" / "benchmark.csv", b"")
    rewrite(benchmark, short)
    assert not stages.export(finished, ["jsonl", "csv"])
    assert benchmark.read_bytes() == short
