"""Text from a document, a sample or a seed example is never treated as a placeholder."""

import json
from pathlib import Path

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages
from tests.pipeline.conftest import judge_reply, make_config, reply


def prompts_sent(
    tmp_path: Path,
    document: str,
    question: str = "How hot?",
    answer: str = "ANSWER-CANARY",
    **config_values: object,
) -> tuple[str, str]:
    """Run one chunk through generate and judge; return the prompt each model received."""
    source = tmp_path / "doc.md"
    source.write_text(document)
    config = make_config(target_samples=1, overgenerate=1, **config_values)
    generator = StubBackend([reply(question, answer)])
    judge = StubBackend([judge_reply()])
    run_dir = tmp_path / "run"
    stages.ingest(config, [source], run_dir)
    stages.generate(config, ModelClient(generator), run_dir)
    stages.dedup(config, run_dir)
    stages.judge(config, ModelClient(judge), run_dir)
    return generator.prompts[0], judge.prompts[0]


def test_an_answer_placeholder_in_a_chunk_reaches_the_judge_as_written(tmp_path: Path) -> None:
    _, judged = prompts_sent(tmp_path, "See {answer} here, and {question} there.")

    assert "See {answer} here, and {question} there." in judged
    assert judged.count("ANSWER-CANARY") == 1  # only where the rubric shows the answer


def test_an_answer_placeholder_in_a_question_reaches_the_judge_as_written(tmp_path: Path) -> None:
    _, judged = prompts_sent(tmp_path, "Water boils.", question="Is it {answer}?")

    assert "Is it {answer}?" in judged
    assert judged.count("ANSWER-CANARY") == 1


def test_placeholders_in_a_chunk_reach_the_generator_as_written(tmp_path: Path) -> None:
    generated, _ = prompts_sent(tmp_path, "Keep {n}, {chunk} and {examples} as they are.")

    assert "Keep {n}, {chunk} and {examples} as they are." in generated


def test_placeholders_in_a_seed_example_reach_the_generator_as_written(tmp_path: Path) -> None:
    seeds = tmp_path / "seeds.jsonl"
    seed = {"question": "What is {chunk}?", "answer": "{n} {examples}", "sample_type": "factual"}
    seeds.write_text(json.dumps(seed) + "\n")

    generated, _ = prompts_sent(tmp_path, "Water boils.", seed_file=seeds)

    assert "What is {chunk}?" in generated
    assert "{n} {examples}" in generated
