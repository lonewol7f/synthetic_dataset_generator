from pathlib import Path

import pytest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages
from groundset.pipeline.runner import run
from groundset.pipeline.stages import MissingInputError
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply

STAGES = ["ingest", "generate", "dedup", "judge", "export"]


def test_rerunning_a_finished_run_makes_no_model_calls_and_says_what_it_skipped(
    tea: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    gen = StubBackend([reply("Q?", "A")])
    judge = StubBackend([judge_reply()])
    run(make_config(), [tea], ModelClient(gen), run_dir, judge_client=ModelClient(judge))
    first_export = (run_dir / "export" / "benchmark.jsonl").read_text()

    gen2, judge2 = StubBackend([]), StubBackend([])
    result = run(make_config(), [tea], ModelClient(gen2), run_dir, judge_client=ModelClient(judge2))

    assert gen2.prompts == [] and judge2.prompts == []
    assert result.skipped == STAGES
    assert result.accepted == 1
    assert (run_dir / "export" / "benchmark.jsonl").read_text() == first_export


def test_a_run_interrupted_in_the_judge_resumes_without_repeating_generation(
    tea: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    with pytest.raises(IndexError):
        run(
            make_config(),
            [tea],
            ModelClient(StubBackend([reply("Q?", "A")])),
            run_dir,
            judge_client=ModelClient(StubBackend([])),
        )
    gen = StubBackend([])

    result = run(
        make_config(),
        [tea],
        ModelClient(gen),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )

    assert gen.prompts == []
    assert result.skipped == ["ingest", "generate", "dedup"]
    assert result.accepted == 1


def test_force_reruns_every_stage_and_replaces_the_output(tea: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    run(
        make_config(),
        [tea],
        ModelClient(StubBackend([reply("Old question?", "A")])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )

    result = run(
        make_config(),
        [tea],
        ModelClient(StubBackend([reply("New question?", "A")])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
        force=True,
    )

    exported = read_jsonl(run_dir / "export" / "benchmark.jsonl")
    assert [s["question"] for s in exported] == ["New question?"]
    assert result.skipped == []


def test_a_stage_run_before_its_input_exists_says_which_stage_to_run_first(
    tmp_path: Path,
) -> None:
    with pytest.raises(MissingInputError, match="groundset generate"):
        stages.dedup(make_config(), tmp_path)


def test_forcing_one_stage_makes_the_later_stages_rerun_on_the_next_run(
    tea: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    config = make_config()
    run(
        config,
        [tea],
        ModelClient(StubBackend([reply("Old question?", "A")])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )
    stages.generate(
        config, ModelClient(StubBackend([reply("New question?", "A")])), run_dir, force=True
    )

    result = run(
        config,
        [tea],
        ModelClient(StubBackend([])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )

    exported = read_jsonl(run_dir / "export" / "benchmark.jsonl")
    assert [s["question"] for s in exported] == ["New question?"]
    assert result.skipped == ["ingest", "generate"]
