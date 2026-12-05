from pathlib import Path

import pytest

from groundset.models.budget import MaxCallsReached
from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply

QUESTIONS = ["How long to boil?", "What happens when lifted?", "How often to descale?"]


def test_reaching_max_calls_stops_the_run_and_a_later_run_resumes_without_repeating_calls(
    kettle: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    first_gen = StubBackend([reply(q, "A") for q in QUESTIONS])
    with pytest.raises(MaxCallsReached, match="max_calls"):
        run(
            make_config(max_calls=2),
            [kettle],
            ModelClient(first_gen),
            run_dir,
            judge_client=ModelClient(StubBackend([])),
        )
    assert len(first_gen.prompts) == 2
    assert not (run_dir / "generated.jsonl").exists()

    second_gen = StubBackend([reply(QUESTIONS[2], "A")])
    result = run(
        make_config(),
        [kettle],
        ModelClient(second_gen),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()] * 3)),
    )

    assert len(second_gen.prompts) == 1
    assert result.accepted == 3
    questions = [s["question"] for s in read_jsonl(run_dir / "export" / "benchmark.jsonl")]
    assert sorted(str(q) for q in questions) == sorted(QUESTIONS)


def test_judge_calls_count_toward_max_calls_and_generated_samples_are_kept(
    tea: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    with pytest.raises(MaxCallsReached):
        run(
            make_config(max_calls=1),
            [tea],
            ModelClient(StubBackend([reply("Q?", "A")])),
            run_dir,
            judge_client=ModelClient(StubBackend([judge_reply()])),
        )
    assert len(read_jsonl(run_dir / "generated.jsonl")) == 1

    gen = StubBackend([])
    result = run(
        make_config(),
        [tea],
        ModelClient(gen),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )

    assert gen.prompts == []
    assert result.accepted == 1
