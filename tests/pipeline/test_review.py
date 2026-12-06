import json
from pathlib import Path

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run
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
