import json
import os
from pathlib import Path

import pytest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.review import ReviewDecision, save_decision
from groundset.pipeline.runner import run
from groundset.pipeline.stages import judge
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply

QUESTIONS = ["How long to boil?", "What happens when lifted?", "How often to descale?"]


def finished_run(kettle: Path, run_dir: Path) -> list[str]:
    """Three judged samples (one per chunk); returns their ids."""
    run(
        make_config(),
        [kettle],
        ModelClient(StubBackend([reply(q, f"Answer {i}") for i, q in enumerate(QUESTIONS)])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()] * 3)),
    )
    return [str(row["id"]) for row in read_jsonl(run_dir / "judged.jsonl")]


def decide(run_dir: Path, *decisions: dict[str, str]) -> None:
    """Review decisions written by hand, one JSON object per line."""
    with (run_dir / "review_decisions.jsonl").open("a") as handle:
        for decision in decisions:
            handle.write(json.dumps(decision) + "\n")


def export_again(kettle: Path, run_dir: Path) -> None:
    run(
        make_config(),
        [kettle],
        ModelClient(StubBackend([])),
        run_dir,
        judge_client=ModelClient(StubBackend([])),
    )


def exported(run_dir: Path) -> list[dict[str, object]]:
    return read_jsonl(run_dir / "export" / "benchmark.jsonl")


def test_a_rejected_sample_is_left_out_of_the_export(kettle: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    ids = finished_run(kettle, run_dir)
    decide(run_dir, {"sample_id": ids[1], "verdict": "reject"})

    export_again(kettle, run_dir)

    assert [row["id"] for row in exported(run_dir)] == [ids[0], ids[2]]


def test_an_edit_replaces_the_question_and_answer_and_records_the_originals(
    kettle: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    ids = finished_run(kettle, run_dir)
    decide(
        run_dir,
        {
            "sample_id": ids[0],
            "verdict": "edit",
            "question": "Better question?",
            "answer": "Better.",
        },
    )

    export_again(kettle, run_dir)

    row = exported(run_dir)[0]
    assert (row["question"], row["answer"]) == ("Better question?", "Better.")
    meta = row["meta"]
    assert isinstance(meta, dict)
    assert meta["review"] == {
        "verdict": "edit",
        "original_question": QUESTIONS[0],
        "original_answer": "Answer 0",
    }


def test_an_accepted_sample_records_its_decision_and_the_last_decision_wins(
    kettle: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    ids = finished_run(kettle, run_dir)
    decide(
        run_dir,
        {"sample_id": ids[0], "verdict": "reject"},
        {"sample_id": ids[0], "verdict": "accept"},
    )

    export_again(kettle, run_dir)

    rows = exported(run_dir)
    assert len(rows) == 3
    meta = rows[0]["meta"]
    assert isinstance(meta, dict) and meta["review"] == {
        "verdict": "accept",
        "original_question": None,
        "original_answer": None,
    }
    other = rows[1]["meta"]
    assert isinstance(other, dict) and other["review"] is None


def test_review_decisions_never_change_the_judged_samples(kettle: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    ids = finished_run(kettle, run_dir)
    before = (run_dir / "judged.jsonl").read_text()
    decide(run_dir, {"sample_id": ids[0], "verdict": "reject"})

    export_again(kettle, run_dir)

    assert (run_dir / "judged.jsonl").read_text() == before


def rejected_in_review(run_dir: Path) -> list[dict[str, object]]:
    return [r for r in read_jsonl(run_dir / "rejected.jsonl") if r["stage"] == "review"]


def test_a_review_rejection_is_kept_with_its_reason_among_the_rejected_samples(
    kettle: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    ids = finished_run(kettle, run_dir)
    decide(run_dir, {"sample_id": ids[1], "verdict": "reject", "note": "answer is vague"})

    export_again(kettle, run_dir)

    [record] = rejected_in_review(run_dir)
    assert record["sample_id"] == ids[1]
    assert record["reason"] == "rejected_in_review"
    assert record["note"] == "answer is vague"
    assert record["sample_type"] == "factual"


def test_a_rejection_without_a_note_is_still_recorded(kettle: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    ids = finished_run(kettle, run_dir)
    decide(run_dir, {"sample_id": ids[0], "verdict": "reject"})

    export_again(kettle, run_dir)

    [record] = rejected_in_review(run_dir)
    assert record["note"] is None


def test_accepting_a_sample_after_rejecting_it_removes_the_rejected_record(
    kettle: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    ids = finished_run(kettle, run_dir)
    decide(run_dir, {"sample_id": ids[0], "verdict": "reject", "note": "wrong"})
    export_again(kettle, run_dir)
    decide(run_dir, {"sample_id": ids[0], "verdict": "accept"})

    export_again(kettle, run_dir)

    assert rejected_in_review(run_dir) == []
    assert len(exported(run_dir)) == 3


def test_a_decision_saved_in_the_same_clock_tick_as_an_export_is_still_applied(
    kettle: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    ids = finished_run(kettle, run_dir)
    export_again(kettle, run_dir)
    decide(run_dir, {"sample_id": ids[0], "verdict": "reject", "note": "wrong"})
    # Linux file times are coarse enough for the two files to tie.
    exported_at = (run_dir / "export" / "benchmark.jsonl").stat().st_mtime_ns
    os.utime(run_dir / "review_decisions.jsonl", ns=(exported_at, exported_at))

    export_again(kettle, run_dir)

    assert len(rejected_in_review(run_dir)) == 1


def test_saving_a_rejection_without_a_reason_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="reason"):
        save_decision(tmp_path, ReviewDecision(sample_id="s", verdict="reject", note="  "))

    assert not (tmp_path / "review_decisions.jsonl").exists()


def test_judging_again_with_other_verdicts_clears_review_rejections_until_the_next_export(
    kettle: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    ids = finished_run(kettle, run_dir)
    decide(run_dir, {"sample_id": ids[0], "verdict": "reject", "note": "wrong"})
    export_again(kettle, run_dir)

    other_verdicts = ModelClient(StubBackend([judge_reply(clarity=4)] * 3))
    judge(make_config(), other_verdicts, run_dir, force=True)

    assert rejected_in_review(run_dir) == []
