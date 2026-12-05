from pathlib import Path

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run
from tests.pipeline.conftest import make_config, passing_judge, read_jsonl, reply

BOIL = "How long does the Aurora Kettle take to boil a full kettle?"
BOIL_PARAPHRASE = "How long does it take the Aurora Kettle to boil a full kettle of water?"
DESCALE = "How often should the Aurora Kettle be descaled?"


def scripted(*questions: str) -> ModelClient:
    return ModelClient(StubBackend([reply(q, "answer") for q in questions]))


def test_a_paraphrase_is_dropped_and_a_related_question_is_kept(
    kettle: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"

    result = run(
        make_config(),
        [kettle],
        scripted(BOIL, BOIL_PARAPHRASE, DESCALE),
        run_dir,
        judge_client=passing_judge(),
    )

    exported = read_jsonl(run_dir / "export" / "benchmark.jsonl")
    assert [s["question"] for s in exported] == [BOIL, DESCALE]
    generated = read_jsonl(run_dir / "generated.jsonl")
    rejected = read_jsonl(run_dir / "rejected.jsonl")
    assert len(rejected) == 1
    assert rejected[0]["stage"] == "dedup"
    assert rejected[0]["reason"] == "duplicate"
    assert rejected[0]["duplicate_of"] == generated[0]["id"]
    assert result.rejected == {"dedup": {"duplicate": 1}}
    assert result.accepted == 2


def test_the_threshold_comes_from_config(kettle: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    config = make_config(dedup_threshold=0.5)

    run(
        config,
        [kettle],
        scripted(BOIL, BOIL_PARAPHRASE, DESCALE),
        run_dir,
        judge_client=passing_judge(),
    )

    exported = read_jsonl(run_dir / "export" / "benchmark.jsonl")
    assert [s["question"] for s in exported] == [BOIL]
