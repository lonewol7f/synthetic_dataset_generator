"""export is skipped by the contents of what it reads, per exported file, not by dates."""

import csv
import json
import os
import re
from pathlib import Path

import pytest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages
from groundset.pipeline.runner import run
from groundset.pipeline.stages import MissingInputError
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply

LONG_AGO = 1_000_000_000 * 10**9
QUESTIONS = ["How long to boil?", "What happens when lifted?", "How often to descale?"]
REVIEWS = "review_decisions.jsonl"


@pytest.fixture
def finished(kettle: Path, tmp_path: Path) -> Path:
    run_dir = tmp_path / "run-1"
    run(
        make_config(),
        [kettle],
        ModelClient(StubBackend([reply(q, f"Answer {i}") for i, q in enumerate(QUESTIONS)])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()] * 3)),
    )
    return run_dir


def ids_of(run_dir: Path) -> list[str]:
    return [str(row["id"]) for row in read_jsonl(run_dir / "judged.jsonl")]


def decide(run_dir: Path, *decisions: dict[str, str]) -> None:
    with (run_dir / REVIEWS).open("a") as handle:
        for decision in decisions:
            handle.write(json.dumps(decision) + "\n")


def old_date(path: Path) -> None:
    os.utime(path, ns=(LONG_AGO, LONG_AGO))


def newer(path: Path) -> None:
    later = path.stat().st_mtime_ns + 10_000_000_000
    os.utime(path, ns=(later, later))


def exported_ids(run_dir: Path) -> list[str]:
    return [str(row["id"]) for row in read_jsonl(run_dir / "export" / "benchmark.jsonl")]


def rewrite(path: Path, edit: str) -> None:
    """Different contents with a date older than anything the run wrote."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["text" if "text" in row else "question"] += edit
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    old_date(path)


export = stages.export


def test_adding_changing_and_deleting_decisions_each_change_the_next_export(
    finished: Path,
) -> None:
    ids = ids_of(finished)

    decide(finished, {"sample_id": ids[0], "verdict": "reject", "note": "no"})
    old_date(finished / REVIEWS)
    assert export(finished)
    assert exported_ids(finished) == ids[1:]

    (finished / REVIEWS).write_text(json.dumps({"sample_id": ids[1], "verdict": "reject"}) + "\n")
    old_date(finished / REVIEWS)
    assert export(finished)
    assert exported_ids(finished) == [ids[0], ids[2]]

    (finished / REVIEWS).unlink()
    assert export(finished)
    assert exported_ids(finished) == ids
    (finished / REVIEWS).write_text("")  # an empty file is not the same as none
    assert export(finished)
    assert not export(finished)
    assert [p.name for p in (finished / "export").iterdir()] == ["benchmark.jsonl"]


@pytest.mark.parametrize("file", ["judged", "chunks"])
def test_different_contents_with_an_older_date_make_export_run_again(
    finished: Path, file: str
) -> None:
    rewrite(finished / f"{file}.jsonl", " changed")

    assert export(finished)
    assert "changed" in (finished / "export" / "benchmark.jsonl").read_text()


def test_a_format_left_out_of_an_export_is_written_again_by_the_next_one(finished: Path) -> None:
    assert export(finished, ["jsonl", "parquet"])
    decide(finished, {"sample_id": ids_of(finished)[0], "verdict": "reject", "note": "no"})
    assert export(finished, ["jsonl"])
    parquet = finished / "export" / "benchmark.parquet"
    stale = parquet.read_bytes()

    assert export(finished, ["jsonl", "parquet"])

    assert parquet.read_bytes() != stale
    assert not export(finished, ["jsonl", "parquet"])


@pytest.mark.parametrize("reverse", [False, True])
def test_newer_dates_on_every_file_skip_every_stage_with_no_model_calls(
    finished: Path, kettle: Path, reverse: bool
) -> None:
    decide(finished, {"sample_id": ids_of(finished)[0], "verdict": "accept"})
    export(finished, ["jsonl", "csv"])
    files = sorted(p for p in finished.rglob("*") if p.is_file())
    base = max(p.stat().st_mtime_ns for p in files)
    for step, path in enumerate(reversed(files) if reverse else files, start=1):
        later = base + step * 100 * 10**9
        os.utime(path, ns=(later, later))
    gen, judge = StubBackend([]), StubBackend([])

    result = run(
        make_config(export_formats=["jsonl", "csv"]),
        [kettle],
        ModelClient(gen),
        finished,
        judge_client=ModelClient(judge),
    )

    assert gen.prompts == [] and judge.prompts == []
    assert result.skipped == ["ingest", "generate", "dedup", "judge", "export"]


@pytest.mark.parametrize(("suffix", "later_ran"), [("", False), (" again", True)])
def test_a_forced_generate_runs_dedup_judge_and_export_only_when_its_samples_differ(
    finished: Path, suffix: str, later_ran: bool
) -> None:
    gen = StubBackend([reply(q, f"Answer {i}{suffix}") for i, q in enumerate(QUESTIONS)])
    judge = StubBackend([judge_reply()] * 3)

    assert stages.generate(make_config(), ModelClient(gen), finished, force=True)

    assert stages.dedup(make_config(), finished) == later_ran
    assert stages.judge(make_config(), ModelClient(judge), finished) == later_ran
    assert export(finished) == later_ran


def test_a_forced_judge_with_the_same_verdicts_keeps_the_review_rejections(
    finished: Path,
) -> None:
    ids = ids_of(finished)
    decide(finished, {"sample_id": ids[0], "verdict": "reject", "note": "answer is vague"})
    assert export(finished)
    judge = ModelClient(StubBackend([judge_reply()] * 3))

    assert stages.judge(make_config(), judge, finished, force=True)

    assert not export(finished)
    [record] = [r for r in read_jsonl(finished / "rejected.jsonl") if r["stage"] == "review"]
    assert (record["sample_id"], record["note"]) == (ids[0], "answer is vague")


@pytest.mark.parametrize("how", ["judged file deleted", "other verdicts then the first again"])
def test_review_rejections_removed_by_judge_are_written_back_by_the_next_export(
    finished: Path, how: str
) -> None:
    ids = ids_of(finished)
    decide(finished, {"sample_id": ids[0], "verdict": "reject", "note": "vague"})
    export(finished)
    if how == "judged file deleted":
        (finished / "judged.jsonl").unlink()
    for verdict in [judge_reply()] if "deleted" in how else [judge_reply(clarity=4), judge_reply()]:
        judge = ModelClient(StubBackend([verdict] * 3))
        assert stages.judge(make_config(), judge, finished, force=True)

    export(finished)

    rejected = read_jsonl(finished / "rejected.jsonl")
    assert [r["sample_id"] for r in rejected if r["stage"] == "review"] == [ids[0]]


def test_force_does_the_export_again_when_nothing_changed(finished: Path, kettle: Path) -> None:
    assert export(finished, force=True)
    gen = ModelClient(StubBackend([reply(q, "A") for q in QUESTIONS]))
    judge = ModelClient(StubBackend([judge_reply()] * 3))

    assert run(make_config(), [kettle], gen, finished, judge_client=judge, force=True).skipped == []


@pytest.mark.parametrize(
    "damage", [b"", b'{"finished": tr', b"\xff\xfe\x00 not text", b'{"finished": true}', b"[]"]
)
def test_a_damaged_record_of_an_exported_file_makes_export_write_it_again(
    finished: Path, damage: bytes
) -> None:
    export(finished)
    (finished / "export.jsonl.inputs.json").write_bytes(damage)

    assert export(finished)
    assert not export(finished)


def test_an_export_stopped_before_it_finishes_is_done_again_for_the_format_it_had_not_completed(
    finished: Path,
) -> None:
    assert export(finished, ["jsonl", "csv"])
    (finished / "export.csv.inputs.json").write_text('{"finished": false}')  # what a stop leaves
    (finished / "export" / "benchmark.csv").write_text("stopped half way")

    assert export(finished, ["jsonl", "csv"])

    with (finished / "export" / "benchmark.csv").open(newline="") as handle:
        assert [row["id"] for row in csv.DictReader(handle)] == ids_of(finished)


@pytest.mark.parametrize("file", ["judged", "chunks"])
def test_a_finished_export_whose_input_was_deleted_names_the_stage_to_run_first(
    finished: Path, file: str
) -> None:
    export(finished)
    (finished / f"{file}.jsonl").unlink()
    first = {"judged": "judge", "chunks": "ingest"}[file]

    with pytest.raises(MissingInputError, match=f"groundset {first}"):
        export(finished)


@pytest.mark.parametrize("file", ["judged.jsonl", "chunks.jsonl", REVIEWS, "tie"])
def test_an_export_from_before_records_runs_again_when_a_file_it_read_is_newer(
    finished: Path, file: str
) -> None:
    decide(finished, {"sample_id": ids_of(finished)[0], "verdict": "reject", "note": "no"})
    export(finished)
    for record in finished.rglob("*.inputs.json"):  # the files the previous version wrote
        record.unlink()
    assert not export(finished)

    if file == "tie":  # decisions with the date of the export: still applied
        at = (finished / "export" / "benchmark.jsonl").stat().st_mtime_ns
        os.utime(finished / REVIEWS, ns=(at, at))
    else:
        newer(finished / file)

    assert export(finished)
    assert not export(finished)


def test_export_records_hold_only_digests_per_format_outside_export(finished: Path) -> None:
    decide(finished, {"sample_id": ids_of(finished)[0], "verdict": "reject", "note": "secret note"})
    export(finished, ["jsonl", "csv"])

    records = sorted(finished.rglob("export.*.inputs.json"))

    assert [r.name for r in records] == ["export.csv.inputs.json", "export.jsonl.inputs.json"]
    for record in records:
        assert record.parent == finished
        saved = json.loads(record.read_text())
        assert set(saved["digests"]) == {"judged", "chunks", "reviews"}
        assert all(re.fullmatch("[0-9a-f]{64}|missing", d) for d in saved["digests"].values())
        assert "secret" not in record.read_text()
