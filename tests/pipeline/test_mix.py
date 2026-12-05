from pathlib import Path

import pytest
import yaml

from groundset.config import ConfigError, load_config
from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply

MIX = {"factual": 0.5, "reasoning": 0.5}


def test_a_type_mix_that_does_not_sum_to_one_is_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "generator": {"provider": "ollama", "model": "g"},
                "judge": {"provider": "ollama", "model": "j"},
                "type_mix": {"factual": 0.5, "reasoning": 0.3},
            }
        )
    )

    with pytest.raises(ConfigError, match="sum to 1"):
        load_config(path)


def test_a_balanced_run_exports_both_types_and_reports_the_achieved_mix(
    tea: Path, tmp_path: Path
) -> None:
    gen = ModelClient(StubBackend([reply("Factual Q?", "A"), reply("Reasoning Q?", "B")]))
    judge = ModelClient(StubBackend([judge_reply(), judge_reply()]))
    run_dir = tmp_path / "run-1"

    result = run(make_config(type_mix=MIX), [tea], gen, run_dir, judge_client=judge)

    exported = read_jsonl(run_dir / "export" / "benchmark.jsonl")
    assert [s["sample_type"] for s in exported] == ["factual", "reasoning"]
    judged = read_jsonl(run_dir / "judged.jsonl")
    assert [j["rubric_version"] for j in judged] == ["judge_factual.v1", "judge_reasoning.v1"]
    generated = read_jsonl(run_dir / "generated.jsonl")
    assert [g["prompt_version"] for g in generated] == ["factual.v1", "reasoning.v1"]
    assert result.achieved_mix == {"factual": 0.5, "reasoning": 0.5}
    assert result.warnings == []


def test_a_type_more_than_ten_points_below_target_raises_a_warning_without_regenerating(
    tea: Path, tmp_path: Path
) -> None:
    gen_backend = StubBackend([reply("Factual Q?", "A"), reply("Reasoning Q?", "B")])
    judge = ModelClient(StubBackend([judge_reply(), judge_reply(clarity=2)]))

    result = run(
        make_config(type_mix=MIX),
        [tea],
        ModelClient(gen_backend),
        tmp_path / "run-1",
        judge_client=judge,
    )

    assert result.achieved_mix == {"factual": 1.0, "reasoning": 0.0}
    assert len(result.warnings) == 1
    assert "reasoning" in result.warnings[0]
    assert len(gen_backend.prompts) == 2


def test_a_type_within_ten_points_of_target_does_not_warn(tea: Path, tmp_path: Path) -> None:
    gen = ModelClient(StubBackend([reply("Factual Q?", "A"), reply("Reasoning Q?", "B")]))
    judge = ModelClient(StubBackend([judge_reply(), judge_reply()]))
    config = make_config(type_mix={"factual": 0.6, "reasoning": 0.4})

    result = run(config, [tea], gen, tmp_path / "run-1", judge_client=judge)

    assert result.warnings == []


def test_similar_questions_of_different_types_are_both_kept(tea: Path, tmp_path: Path) -> None:
    same = "At what temperature should green tea be brewed?"
    gen = ModelClient(StubBackend([reply(same, "A"), reply(same, "B")]))
    judge = ModelClient(StubBackend([judge_reply(), judge_reply()]))

    result = run(make_config(type_mix=MIX), [tea], gen, tmp_path / "run-1", judge_client=judge)

    assert result.accepted == 2


def test_a_rejected_generation_records_which_sample_type_it_was(tea: Path, tmp_path: Path) -> None:
    gen = ModelClient(StubBackend([reply("Q?", "A"), "bad", "still bad"]))
    judge = ModelClient(StubBackend([judge_reply()]))
    run_dir = tmp_path / "run-1"

    run(make_config(type_mix=MIX), [tea], gen, run_dir, judge_client=judge)

    rejected = read_jsonl(run_dir / "rejected.jsonl")
    assert [(r["stage"], r["sample_type"]) for r in rejected] == [("generate", "reasoning")]
