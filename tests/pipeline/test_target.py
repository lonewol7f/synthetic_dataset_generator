import json
from pathlib import Path

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run
from tests.pipeline.conftest import make_config, passing_judge, read_jsonl, reply


def many(n: int) -> str:
    return json.dumps({"samples": [{"question": f"Q{i}?", "answer": f"A{i}"} for i in range(n)]})


def test_a_target_smaller_than_the_chunk_count_makes_only_that_many_calls(
    kettle: Path, tmp_path: Path
) -> None:
    generator = StubBackend([reply(f"Q{i}?", "A") for i in range(3)])

    result = run(
        make_config(target_samples=2, overgenerate=1.0),
        [kettle],
        ModelClient(generator),
        tmp_path / "run",
        judge_client=passing_judge(),
    )

    assert len(read_jsonl(tmp_path / "run" / "chunks.jsonl")) == 3
    assert len(generator.prompts) == 2
    assert result.accepted == 2


def test_extra_samples_beyond_what_was_asked_for_are_dropped(kettle: Path, tmp_path: Path) -> None:
    generator = StubBackend([many(5)] * 3)

    run(
        make_config(target_samples=3, overgenerate=1.0),
        [kettle],
        ModelClient(generator),
        tmp_path / "run",
        judge_client=passing_judge(),
    )

    assert len(read_jsonl(tmp_path / "run" / "generated.jsonl")) == 3


def test_types_are_spread_over_different_chunks_when_the_target_is_small(
    kettle: Path, tmp_path: Path
) -> None:
    generator = StubBackend([reply(f"Q{i}?", "A") for i in range(3)])

    run(
        make_config(
            target_samples=2, overgenerate=1.0, type_mix={"factual": 0.5, "reasoning": 0.5}
        ),
        [kettle],
        ModelClient(generator),
        tmp_path / "run",
        judge_client=passing_judge(),
    )

    generated = read_jsonl(tmp_path / "run" / "generated.jsonl")
    assert sorted(str(s["sample_type"]) for s in generated) == ["factual", "reasoning"]
    assert len({s["chunk_id"] for s in generated}) == 2
