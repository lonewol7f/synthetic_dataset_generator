from pathlib import Path

import yaml

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run
from tests.pipeline.conftest import make_config, passing_judge, read_jsonl, reply


def test_run_exports_factual_samples_as_jsonl(tea: Path, tmp_path: Path) -> None:
    client = ModelClient(
        StubBackend(
            [reply("At what temperature should green tea be brewed?", "80 degrees Celsius")]
        )
    )
    run_dir = tmp_path / "run-1"

    run(make_config(), [tea], client, run_dir, judge_client=passing_judge())

    exported = read_jsonl(run_dir / "export" / "benchmark.jsonl")
    assert len(exported) == 1
    sample = exported[0]
    assert sample["question"] == "At what temperature should green tea be brewed?"
    assert sample["answer"] == "80 degrees Celsius"
    assert sample["sample_type"] == "factual"
    assert sample["source_document"] == "tea.md"
    assert "80 degrees Celsius" in str(sample["chunk_text"])


def test_run_directory_holds_snapshot_chunks_and_generated_samples(
    tea: Path, tmp_path: Path
) -> None:
    client = ModelClient(StubBackend([reply("Q?", "A")]))
    run_dir = tmp_path / "run-1"

    run(make_config(), [tea], client, run_dir, judge_client=passing_judge())

    snapshot = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert snapshot["generator"]["model"] == "gen-model"
    chunks = read_jsonl(run_dir / "chunks.jsonl")
    generated = read_jsonl(run_dir / "generated.jsonl")
    assert len(generated) == 1
    assert generated[0]["chunk_id"] == chunks[0]["id"]
    assert generated[0]["generator_model"] == "stub"
    assert generated[0]["prompt_version"] == "factual.v1"
    assert (run_dir / "rejected.jsonl").read_text() == ""


def test_invalid_reply_becomes_a_rejected_sample_and_is_counted(tea: Path, tmp_path: Path) -> None:
    client = ModelClient(StubBackend(["not json", "still not json"]))
    run_dir = tmp_path / "run-1"

    result = run(make_config(), [tea], client, run_dir, judge_client=passing_judge())

    rejected = read_jsonl(run_dir / "rejected.jsonl")
    assert len(rejected) == 1
    assert rejected[0]["stage"] == "generate"
    assert rejected[0]["reason"] == "invalid_output"
    assert rejected[0]["raw_text"] == "still not json"
    assert result.rejected == {"generate": {"invalid_output": 1}}
    assert result.accepted == 0
    assert (run_dir / "export" / "benchmark.jsonl").read_text() == ""


def test_chunks_split_on_headings_and_keep_their_source_document(
    kettle: Path, tmp_path: Path
) -> None:
    client = ModelClient(StubBackend([reply("Q?", "A")] * 3))
    run_dir = tmp_path / "run-1"

    run(make_config(), [kettle], client, run_dir, judge_client=passing_judge())

    chunks = read_jsonl(run_dir / "chunks.jsonl")
    assert [chunk["position"] for chunk in chunks] == [0, 1, 2]
    assert {chunk["source_document"] for chunk in chunks} == {"kettle.md"}
    texts = [str(chunk["text"]) for chunk in chunks]
    assert texts[0].startswith("# Aurora Kettle")
    assert texts[1].startswith("## Safety")
    assert texts[2].startswith("## Cleaning")
    assert "Descale" not in texts[1]


def test_chunk_ids_are_stable_across_runs(kettle: Path, tmp_path: Path) -> None:
    ids = []
    for name in ("run-1", "run-2"):
        client = ModelClient(StubBackend([reply("Q?", "A")] * 3))
        run(make_config(), [kettle], client, tmp_path / name, judge_client=passing_judge())
        ids.append([c["id"] for c in read_jsonl(tmp_path / name / "chunks.jsonl")])

    assert ids[0] == ids[1]
    assert len(set(ids[0])) == 3


def test_chunks_are_capped_at_the_token_count_without_overlap(kettle: Path, tmp_path: Path) -> None:
    config = make_config(chunk_token_cap=15)
    client = ModelClient(StubBackend([reply("Q?", "A")] * 40))
    run_dir = tmp_path / "run-1"

    run(config, [kettle], client, run_dir, judge_client=passing_judge())

    chunks = read_jsonl(run_dir / "chunks.jsonl")
    words = [str(c["text"]).split() for c in chunks]
    assert all(0 < len(w) <= 15 for w in words)
    assert [w for ws in words for w in ws] == kettle.read_text().split()


def test_reply_with_no_samples_is_rejected_not_lost(tea: Path, tmp_path: Path) -> None:
    client = ModelClient(StubBackend(['{"samples": []}']))
    run_dir = tmp_path / "run-1"

    result = run(make_config(), [tea], client, run_dir, judge_client=passing_judge())

    rejected = read_jsonl(run_dir / "rejected.jsonl")
    assert [(r["stage"], r["reason"]) for r in rejected] == [("generate", "no_samples")]
    assert result.rejected == {"generate": {"no_samples": 1}}


def test_generated_samples_record_the_model_the_client_used(tea: Path, tmp_path: Path) -> None:
    client = ModelClient(StubBackend([reply("Q?", "A")]))
    run_dir = tmp_path / "run-1"

    run(make_config(), [tea], client, run_dir, judge_client=passing_judge())

    assert read_jsonl(run_dir / "generated.jsonl")[0]["generator_model"] == "stub"
