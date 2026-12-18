"""A changed, replaced or missing run directory file is read, or names the stage to run first."""

import json
import os
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from groundset.cli import app
from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages
from groundset.pipeline.review import ReviewDecision, save_decision
from groundset.pipeline.store import MissingInputError
from tests.pipeline.conftest import LONG_AGO, judge_reply, make_config, read_jsonl, reply

REVIEWS = "review_decisions.jsonl"


def snapshot(run_dir: Path) -> dict[str, tuple[bytes, int]]:
    return {
        str(p.relative_to(run_dir)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in sorted(run_dir.rglob("*"))
        if p.is_file()
    }


def old(path: Path) -> None:
    os.utime(path, ns=(LONG_AGO, LONG_AGO))


def replace_chunks(run_dir: Path, tea: Path, tmp_path: Path) -> bytes:
    """Put the chunks of another document in `chunks.jsonl`, dated long ago; return the old ones."""
    other = tmp_path / "other"
    stages.ingest(make_config(), [tea], other)
    before = (run_dir / "chunks.jsonl").read_bytes()
    shutil.copyfile(other / "chunks.jsonl", run_dir / "chunks.jsonl")
    old(run_dir / "chunks.jsonl")
    return before


def run_judge(run_dir: Path) -> bool:
    return stages.judge(make_config(), ModelClient(StubBackend([])), run_dir)


@pytest.mark.parametrize("stage", ["judge", "export"])
@pytest.mark.parametrize("lost", [False, True], ids=["replaced", "lost-one"])
def test_samples_of_chunks_that_are_gone_name_the_stages_to_run_first(
    finished: Path, tea: Path, tmp_path: Path, stage: str, lost: bool
) -> None:
    if lost:
        path = finished / "chunks.jsonl"
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(lines[1:]))
        old(path)
    else:
        replace_chunks(finished, tea, tmp_path)
    before = snapshot(finished)

    with pytest.raises(MissingInputError) as err:
        run_judge(finished) if stage == "judge" else stages.export(finished)

    order = ["generate", "dedup", "judge"][: 2 if stage == "judge" else 3]
    text = str(err.value)
    assert "not in" in text
    positions = [text.index(f"groundset {name}") for name in order]
    assert positions == sorted(positions)
    assert "--force" in text
    assert snapshot(finished) == before  # no model was called: the empty stub would have failed


@pytest.mark.parametrize("stage", ["judge", "export"])
def test_the_command_gives_one_line_and_exit_code_1_for_samples_of_chunks_that_are_gone(
    finished: Path, tea: Path, tmp_path: Path, stage: str
) -> None:
    replace_chunks(finished, tea, tmp_path)

    result = CliRunner().invoke(app, [stage, str(finished)])

    assert result.exit_code == 1
    assert len(result.output.strip().splitlines()) == 1
    assert "groundset generate" in result.output


def test_with_the_first_chunks_put_back_judge_and_export_are_skipped(
    finished: Path, tea: Path, tmp_path: Path
) -> None:
    before = replace_chunks(finished, tea, tmp_path)
    with pytest.raises(MissingInputError):
        run_judge(finished)
    (finished / "chunks.jsonl").write_bytes(before)
    old(finished / "chunks.jsonl")

    assert not run_judge(finished)
    assert not stages.export(finished)


def test_running_the_named_stages_in_order_gives_a_benchmark_of_the_new_chunks(
    finished: Path, tea: Path, tmp_path: Path
) -> None:
    replace_chunks(finished, tea, tmp_path)
    new_ids = {str(r["id"]) for r in read_jsonl(finished / "chunks.jsonl")}
    config = make_config()

    assert stages.generate(
        config, ModelClient(StubBackend([reply(f"New {i}?", "A") for i in range(9)])), finished
    )
    assert stages.dedup(config, finished)
    assert stages.judge(config, ModelClient(StubBackend([judge_reply()] * 9)), finished)
    assert stages.export(finished)

    judged = read_jsonl(finished / "judged.jsonl")
    benchmark = read_jsonl(finished / "export" / "benchmark.jsonl")
    assert judged
    assert {r["chunk_id"] for r in judged} <= new_ids
    assert benchmark
    assert {r["id"] for r in benchmark} <= {r["id"] for r in judged}


def test_an_older_deduped_file_from_other_chunks_needs_force_on_the_stages_before(
    finished: Path, tea: Path, tmp_path: Path
) -> None:
    other = tmp_path / "other"
    stages.ingest(make_config(), [tea], other)
    stages.generate(
        make_config(), ModelClient(StubBackend([reply(f"Tea {i}?", "A") for i in range(9)])), other
    )
    stages.dedup(make_config(), other)
    shutil.copyfile(other / "deduped.jsonl", finished / "deduped.jsonl")
    old(finished / "deduped.jsonl")

    with pytest.raises(MissingInputError) as err:
        run_judge(finished)
    assert "--force" in str(err.value)

    config = make_config()
    gen = ModelClient(StubBackend([reply(f"Again {i}?", "A") for i in range(9)]))
    assert stages.generate(config, gen, finished, force=True)
    assert stages.dedup(config, finished, force=True)
    assert stages.judge(config, ModelClient(StubBackend([judge_reply()] * 9)), finished)


def test_a_decision_saved_after_a_last_line_without_a_line_end_keeps_both(finished: Path) -> None:
    ids = [str(r["id"]) for r in read_jsonl(finished / "judged.jsonl")]
    first = json.dumps({"sample_id": ids[0], "verdict": "reject", "note": "one"}).encode()
    (finished / REVIEWS).write_bytes(first)

    save_decision(finished, ReviewDecision(sample_id=ids[1], verdict="reject", note="two"))

    assert (finished / REVIEWS).read_bytes().startswith(first + b"\n")
    assert stages.export(finished)
    left = {r["id"] for r in read_jsonl(finished / "export" / "benchmark.jsonl")}
    assert not left & set(ids[:2])
    rejected = [r for r in read_jsonl(finished / "rejected.jsonl") if r["stage"] == "review"]
    assert {(r["sample_id"], r["note"]) for r in rejected} == {(ids[0], "one"), (ids[1], "two")}


def test_saving_a_decision_into_a_new_file_or_one_with_a_line_end_adds_no_blank_line(
    tmp_path: Path,
) -> None:
    for existing in (None, b'{"sample_id": "a", "verdict": "accept"}\n'):
        path = tmp_path / REVIEWS
        path.unlink(missing_ok=True)
        if existing:
            path.write_bytes(existing)

        save_decision(tmp_path, ReviewDecision(sample_id="b", verdict="accept"))

        lines = path.read_bytes().split(b"\n")
        assert lines[-1] == b"" and all(lines[:-1])
