from pathlib import Path

import pytest

from groundset.config import ConfigError, load_config
from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import RunResult, run
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply, verdict_reply

FALSE_PREMISE_PASS = verdict_reply(premise_contradicted=5, premise_corrected=5)
UNANSWERABLE_PASS = verdict_reply(answer_absent=5, on_topic=5, declines_to_answer=5)


def run_one(
    tea: Path, tmp_path: Path, sample_type: str, judge: str, **config: object
) -> tuple[Path, RunResult]:
    run_dir = tmp_path / "run-1"
    result = run(
        make_config(type_mix={sample_type: 1.0}, **config),
        [tea],
        ModelClient(StubBackend([reply("Q?", "A")])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge])),
    )
    return run_dir, result


def test_a_false_premise_sample_passes_its_own_rubric(tea: Path, tmp_path: Path) -> None:
    run_dir, result = run_one(tea, tmp_path, "false_premise", FALSE_PREMISE_PASS)

    judged = read_jsonl(run_dir / "judged.jsonl")[0]
    assert judged["sample_type"] == "false_premise"
    assert judged["prompt_version"] == "false_premise.v2"
    assert judged["rubric_version"] == "judge_false_premise.v2"
    scores = judged["scores"]
    assert isinstance(scores, dict)
    assert set(scores) == {"premise_contradicted", "premise_corrected"}
    assert result.achieved_mix == {"false_premise": 1.0}


def test_a_false_premise_sample_the_chunk_does_not_contradict_is_rejected(
    tea: Path, tmp_path: Path
) -> None:
    judge = verdict_reply(premise_contradicted=2, premise_corrected=5)

    run_dir, _ = run_one(tea, tmp_path, "false_premise", judge)

    rejected = read_jsonl(run_dir / "rejected.jsonl")
    assert [(r["stage"], r["failed_criteria"]) for r in rejected] == [
        ("judge", ["premise_contradicted"])
    ]


def test_an_unanswerable_sample_passes_its_own_rubric(tea: Path, tmp_path: Path) -> None:
    run_dir, result = run_one(tea, tmp_path, "unanswerable", UNANSWERABLE_PASS)

    judged = read_jsonl(run_dir / "judged.jsonl")[0]
    assert judged["rubric_version"] == "judge_unanswerable.v3"
    scores = judged["scores"]
    assert isinstance(scores, dict)
    assert set(scores) == {"answer_absent", "on_topic", "declines_to_answer"}
    assert result.accepted == 1


def test_an_unanswerable_sample_whose_answer_does_not_decline_is_rejected(
    tea: Path, tmp_path: Path
) -> None:
    judge = verdict_reply(answer_absent=5, on_topic=5, declines_to_answer=1)

    run_dir, _ = run_one(tea, tmp_path, "unanswerable", judge)

    rejected = read_jsonl(run_dir / "rejected.jsonl")
    assert [r["failed_criteria"] for r in rejected] == [["declines_to_answer"]]


def test_all_four_types_count_toward_the_achieved_mix(tea: Path, tmp_path: Path) -> None:
    mix = {"factual": 0.25, "reasoning": 0.25, "false_premise": 0.25, "unanswerable": 0.25}
    gen = ModelClient(StubBackend([reply(f"Question {i}?", "A") for i in range(4)]))
    judge = ModelClient(
        StubBackend([judge_reply(), judge_reply(), FALSE_PREMISE_PASS, UNANSWERABLE_PASS])
    )

    result = run(make_config(type_mix=mix), [tea], gen, tmp_path / "run-1", judge_client=judge)

    assert result.achieved_mix == mix
    assert result.warnings == []


def test_thresholds_can_be_set_for_the_new_criteria(tea: Path, tmp_path: Path) -> None:
    judge = verdict_reply(premise_contradicted=5, premise_corrected=2)

    _, result = run_one(
        tea, tmp_path, "false_premise", judge, judge_thresholds={"premise_corrected": 2}
    )

    assert result.accepted == 1


def test_a_threshold_for_an_unknown_criterion_is_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "generator: {provider: ollama, model: g}\njudge: {provider: ollama, model: j}\n"
        "judge_thresholds: {clarty: 3}\n"
    )

    with pytest.raises(ConfigError, match="clarty"):
        load_config(path)
