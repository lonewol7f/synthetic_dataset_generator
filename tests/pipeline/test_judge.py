from pathlib import Path

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply


def clients(*, gen: list[str], judge: list[str]) -> tuple[ModelClient, ModelClient]:
    return ModelClient(StubBackend(gen)), ModelClient(StubBackend(judge))


def test_a_passing_sample_carries_scores_rationales_judge_model_and_rubric_version(
    tea: Path, tmp_path: Path
) -> None:
    gen, judge = clients(gen=[reply("Q?", "A")], judge=[judge_reply(5, 4, 5)])
    run_dir = tmp_path / "run-1"

    result = run(make_config(), [tea], gen, run_dir, judge_client=judge)

    judged = read_jsonl(run_dir / "judged.jsonl")
    assert len(judged) == 1
    assert judged[0]["scores"] == {
        "faithfulness": {"score": 5, "rationale": "scored 5"},
        "clarity": {"score": 4, "rationale": "scored 4"},
        "answer_correctness": {"score": 5, "rationale": "scored 5"},
    }
    assert judged[0]["judge_model"] == "stub"
    assert judged[0]["rubric_version"] == "judge_factual.v1"
    assert len(read_jsonl(run_dir / "export" / "benchmark.jsonl")) == 1
    assert result.warnings == []


def test_a_single_failing_criterion_rejects_the_sample_without_averaging(
    tea: Path, tmp_path: Path
) -> None:
    gen, judge = clients(gen=[reply("Q?", "A")], judge=[judge_reply(5, 2, 5)])
    run_dir = tmp_path / "run-1"

    result = run(make_config(), [tea], gen, run_dir, judge_client=judge)

    rejected = read_jsonl(run_dir / "rejected.jsonl")
    assert [
        (r["stage"], r["reason"], r["sample_type"], r["failed_criteria"]) for r in rejected
    ] == [("judge", "below_threshold", "factual", ["clarity"])]
    scores = rejected[0]["scores"]
    assert isinstance(scores, dict)
    assert scores["clarity"] == {"score": 2, "rationale": "scored 2"}
    assert result.rejected == {"judge": {"below_threshold": 1}}
    assert (run_dir / "export" / "benchmark.jsonl").read_text() == ""


def test_each_criterion_has_its_own_threshold(tea: Path, tmp_path: Path) -> None:
    gen, judge = clients(gen=[reply("Q?", "A")], judge=[judge_reply(5, 2, 5)])
    config = make_config(judge_thresholds={"clarity": 2})

    result = run(config, [tea], gen, tmp_path / "run-1", judge_client=judge)

    assert result.accepted == 1


def test_same_generator_and_judge_model_warns_without_stopping(tea: Path, tmp_path: Path) -> None:
    gen, judge = clients(gen=[reply("Q?", "A")], judge=[judge_reply()])
    same = {"provider": "ollama", "model": "one-model"}
    config = make_config(generator=same, judge=same)

    result = run(config, [tea], gen, tmp_path / "run-1", judge_client=judge)

    assert len(result.warnings) == 1
    assert "one-model" in result.warnings[0]
    assert result.accepted == 1


def test_an_invalid_judge_reply_is_retried_through_the_model_client(
    tea: Path, tmp_path: Path
) -> None:
    gen, judge = clients(gen=[reply("Q?", "A")], judge=['{"faithfulness": 9}', judge_reply()])

    result = run(make_config(), [tea], gen, tmp_path / "run-1", judge_client=judge)

    assert result.accepted == 1


def test_same_model_name_on_a_different_host_still_warns(tea: Path, tmp_path: Path) -> None:
    gen, judge = clients(gen=[reply("Q?", "A")], judge=[judge_reply()])
    config = make_config(
        generator={"provider": "ollama", "model": "one-model", "host": "https://a:11434"},
        judge={"provider": "ollama", "model": "one-model", "host": "https://b:11434"},
    )

    result = run(config, [tea], gen, tmp_path / "run-1", judge_client=judge)

    assert len(result.warnings) == 1


def test_two_invalid_judge_replies_reject_the_sample_with_the_raw_text(
    tea: Path, tmp_path: Path
) -> None:
    gen, judge = clients(gen=[reply("Q?", "A")], judge=["nope", "still nope"])
    run_dir = tmp_path / "run-1"

    result = run(make_config(), [tea], gen, run_dir, judge_client=judge)

    rejected = read_jsonl(run_dir / "rejected.jsonl")
    assert [(r["stage"], r["reason"], r["sample_type"], r["raw_text"]) for r in rejected] == [
        ("judge", "invalid_output", "factual", "still nope")
    ]
    assert result.accepted == 0
