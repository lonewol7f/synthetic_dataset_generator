import json
from pathlib import Path

import pytest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run
from groundset.pipeline.seeds import SeedError
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply

SEED_QUESTION = "At what temperature should green tea be brewed?"
SEED_ANSWER = "At 80 degrees Celsius."


def write_seeds(path: Path, *seeds: dict[str, str]) -> Path:
    path.write_text("".join(json.dumps(seed) + "\n" for seed in seeds))
    return path


@pytest.fixture
def seed_file(tmp_path: Path) -> Path:
    return write_seeds(
        tmp_path / "seeds.jsonl",
        {"question": SEED_QUESTION, "answer": SEED_ANSWER, "sample_type": "factual"},
        {
            "question": "How many minutes of steeping suit two cups of tea?",
            "answer": "Four.",
            "sample_type": "reasoning",
        },
    )


def test_seeds_of_the_same_type_appear_in_the_generation_prompt(
    tea: Path, seed_file: Path, tmp_path: Path
) -> None:
    gen = StubBackend([reply("Some other question?", "A")])
    config = make_config(seed_file=str(seed_file))

    run(
        config,
        [tea],
        ModelClient(gen),
        tmp_path / "run-1",
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )

    assert SEED_QUESTION in gen.prompts[0] and SEED_ANSWER in gen.prompts[0]
    assert "How many minutes of steeping" not in gen.prompts[0]


def test_a_generated_question_that_duplicates_a_seed_points_at_the_seed(
    tea: Path, seed_file: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    gen = ModelClient(StubBackend([reply("At what temperature should I brew green tea?", "80 C")]))
    config = make_config(seed_file=str(seed_file))

    result = run(config, [tea], gen, run_dir, judge_client=ModelClient(StubBackend([])))

    rejected = read_jsonl(run_dir / "rejected.jsonl")
    assert [(r["stage"], r["duplicate_of"]) for r in rejected] == [("dedup", "seed-0")]
    assert result.accepted == 0


def test_seeds_never_become_chunks_or_samples(tea: Path, seed_file: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    gen = ModelClient(StubBackend([reply("Some other question?", "A")]))
    config = make_config(seed_file=str(seed_file))

    run(
        config,
        [tea],
        gen,
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )

    for name in ("chunks.jsonl", "generated.jsonl", "export/benchmark.jsonl"):
        assert SEED_QUESTION not in (run_dir / name).read_text()
    assert len(read_jsonl(run_dir / "generated.jsonl")) == 1


def test_a_malformed_seed_file_is_an_error_naming_the_line(tea: Path, tmp_path: Path) -> None:
    bad = tmp_path / "seeds.jsonl"
    good = {"question": "Q?", "answer": "A", "sample_type": "factual"}
    bad.write_text(json.dumps(good) + '\n{"question": "no answer"}\n')

    with pytest.raises(SeedError, match=r"seeds\.jsonl.*line 2"):
        run(
            make_config(seed_file=str(bad)),
            [tea],
            ModelClient(StubBackend([reply("Q?", "A")])),
            tmp_path / "run-1",
            judge_client=ModelClient(StubBackend([])),
        )


@pytest.mark.parametrize(
    "line",
    [
        {"question": "", "answer": "A", "sample_type": "factual"},
        {"questoin": "Q?", "answer": "A", "sample_type": "factual"},
    ],
)
def test_empty_values_and_unknown_keys_are_rejected_at_the_edge(
    tea: Path, tmp_path: Path, line: dict[str, str]
) -> None:
    bad = write_seeds(tmp_path / "seeds.jsonl", line)

    with pytest.raises(SeedError, match="line 1"):
        run(
            make_config(seed_file=str(bad)),
            [tea],
            ModelClient(StubBackend([reply("Q?", "A")])),
            tmp_path / "run-1",
            judge_client=ModelClient(StubBackend([])),
        )


def test_a_seed_of_another_type_does_not_reject_a_question(
    tea: Path, seed_file: Path, tmp_path: Path
) -> None:
    gen = ModelClient(StubBackend([reply("How many minutes of steeping suit two cups?", "4")]))
    judge = ModelClient(StubBackend([judge_reply()]))

    result = run(
        make_config(seed_file=str(seed_file)), [tea], gen, tmp_path / "run-1", judge_client=judge
    )

    assert result.accepted == 1


def test_samples_made_with_seeds_record_the_examples_template_in_their_prompt_version(
    tea: Path, seed_file: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    gen = ModelClient(StubBackend([reply("Some other question?", "A")]))

    run(
        make_config(seed_file=str(seed_file)),
        [tea],
        gen,
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )

    assert read_jsonl(run_dir / "generated.jsonl")[0]["prompt_version"] == "factual.v1+examples.v1"
