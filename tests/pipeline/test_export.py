import csv
import json
from pathlib import Path

import pyarrow.parquet as pq
from datasets import load_from_disk

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run
from tests.pipeline.conftest import judge_reply, make_config, read_jsonl, reply

CORE = ["id", "question", "answer", "sample_type", "chunk_text", "chunk_id", "source_document"]


def export_all_formats(tea: Path, run_dir: Path) -> None:
    config = make_config(export_formats=["jsonl", "csv", "parquet", "hf"])
    run(
        config,
        [tea],
        ModelClient(StubBackend([reply("Q?", "A")])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply(5, 4, 5)])),
    )


def test_every_format_produces_the_same_rows(tea: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    export_all_formats(tea, run_dir)
    out = run_dir / "export"

    jsonl = read_jsonl(out / "benchmark.jsonl")
    with (out / "benchmark.csv").open(newline="") as handle:
        csv_rows = list(csv.DictReader(handle))
    parquet_rows = pq.read_table(out / "benchmark.parquet").to_pylist()
    hf_rows = load_from_disk(str(out / "benchmark_hf")).to_list()

    assert len(jsonl) == len(csv_rows) == len(parquet_rows) == len(hf_rows) == 1
    for other in (csv_rows, parquet_rows, hf_rows):
        assert [other[0][name] for name in CORE] == [jsonl[0][name] for name in CORE]
        assert json.loads(other[0]["meta"]) == jsonl[0]["meta"]


def test_each_sample_carries_models_versions_scores_and_rationales(
    tea: Path, tmp_path: Path
) -> None:
    run_dir = tmp_path / "run-1"
    export_all_formats(tea, run_dir)

    row = read_jsonl(run_dir / "export" / "benchmark.jsonl")[0]

    assert row["chunk_text"] and row["source_document"] == "tea.md"
    meta = row["meta"]
    assert isinstance(meta, dict)
    assert meta["generator_model"] == "stub" and meta["judge_model"] == "stub"
    assert meta["prompt_version"] == "factual.v2"
    assert meta["rubric_version"] == "judge_factual.v2"
    assert meta["scores"]["clarity"] == {"score": 4, "rationale": "scored 4"}


def test_the_default_is_jsonl_only(tea: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    run(
        make_config(),
        [tea],
        ModelClient(StubBackend([reply("Q?", "A")])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )

    assert [p.name for p in (run_dir / "export").iterdir()] == ["benchmark.jsonl"]


def test_an_empty_benchmark_still_writes_every_format(tea: Path, tmp_path: Path) -> None:
    run_dir = tmp_path / "run-1"
    config = make_config(export_formats=["jsonl", "csv", "parquet", "hf"])
    run(
        config,
        [tea],
        ModelClient(StubBackend([reply("Q?", "A")])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply(1, 1, 1)])),
    )
    out = run_dir / "export"

    assert read_jsonl(out / "benchmark.jsonl") == []
    assert (out / "benchmark.csv").read_text().splitlines()[0].startswith("id,question")
    parquet = pq.read_table(out / "benchmark.parquet")
    assert parquet.num_rows == 0 and str(parquet.schema.field("meta").type) == "string"
    # datasets cannot load a zero-row folder back, so only its existence is checked.
    assert (out / "benchmark_hf").is_dir()
