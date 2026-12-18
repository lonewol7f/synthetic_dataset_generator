"""generate, dedup and judge are skipped by the contents of the files they read, not by dates."""

import json
import os
import re
from pathlib import Path

import pytest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages
from groundset.pipeline.runner import run
from groundset.pipeline.stages import MissingInputError
from tests.pipeline.conftest import judge_reply, make_config, reply

LONG_AGO = 1_000_000_000 * 10**9
ORDER = ["generate", "dedup", "judge"]
FILES = {"chunks": "chunks.jsonl", "generated": "generated.jsonl", "deduped": "deduped.jsonl"}


@pytest.fixture
def finished(tea: Path, tmp_path: Path) -> Path:
    run_dir = tmp_path / "run-1"
    run(
        make_config(),
        [tea],
        ModelClient(StubBackend([reply("Q?", "A")])),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()])),
    )
    return run_dir


def call(stage: str, run_dir: Path, *, force: bool = False, answer: str = "A") -> tuple[bool, int]:
    """Run one stage with the stub model: whether it ran, and how many model calls it made."""
    gen = StubBackend([reply("Q?", answer)] * 5)
    judge = StubBackend([judge_reply()] * 5)
    config = make_config()
    if stage == "generate":
        ran = stages.generate(config, ModelClient(gen), run_dir, force=force)
    elif stage == "dedup":
        ran = stages.dedup(config, run_dir, force=force)
    else:
        ran = stages.judge(config, ModelClient(judge), run_dir, force=force)
    return ran, len(gen.prompts) + len(judge.prompts)


def change_with_older_date(path: Path) -> None:
    """Different contents, and a date older than anything the run wrote."""
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row["text" if "text" in row else "question"] += " changed"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    os.utime(path, ns=(LONG_AGO, LONG_AGO))


def newer(path: Path) -> None:
    later = path.stat().st_mtime_ns + 10_000_000_000
    os.utime(path, ns=(later, later))


READS = [
    ("generate", "chunks"),
    ("dedup", "generated"),
    ("judge", "deduped"),
    ("judge", "chunks"),
]


@pytest.mark.parametrize(("stage", "file"), READS)
def test_different_contents_with_an_older_date_make_the_stage_run_again(
    finished: Path, stage: str, file: str
) -> None:
    change_with_older_date(finished / FILES[file])

    ran, calls = call(stage, finished)

    assert ran
    assert calls == (0 if stage == "dedup" else 1)  # judge runs again on the same samples


@pytest.mark.parametrize("reverse", [False, True])
def test_newer_dates_on_the_files_the_stages_read_skip_all_three_with_no_model_calls(
    finished: Path, reverse: bool
) -> None:
    base = max(path.stat().st_mtime_ns for path in finished.rglob("*") if path.is_file())
    names = list(FILES.values())
    for step, name in enumerate(reversed(names) if reverse else names, start=1):
        later = base + step * 100 * 10**9
        os.utime(finished / name, ns=(later, later))

    results = [call(stage, finished) for stage in ORDER]

    assert results == [(False, 0)] * 3


@pytest.mark.parametrize(
    ("answer", "later_ran"), [("A", [False, False]), ("Another answer", [True, True])]
)
def test_a_forced_generate_runs_the_later_stages_only_when_its_samples_differ(
    finished: Path, answer: str, later_ran: list[bool]
) -> None:
    assert call("generate", finished, force=True, answer=answer)[0]

    assert [call(stage, finished)[0] for stage in ["dedup", "judge"]] == later_ran


@pytest.mark.parametrize("stage", ORDER)
def test_force_does_the_work_again_when_nothing_changed(finished: Path, stage: str) -> None:
    ran, calls = call(stage, finished, force=True)

    assert ran
    assert (calls > 0) == (stage != "dedup")


def test_chunks_changed_while_generate_is_working_make_the_next_generate_run_again(
    finished: Path,
) -> None:
    chunks = finished / "chunks.jsonl"

    class ChangesChunks(StubBackend):
        def complete(self, prompt: str, json_schema: dict[str, object]) -> str:
            change_with_older_date(chunks)
            return super().complete(prompt, json_schema)

    backend = ChangesChunks([reply("Q?", "A")])
    assert stages.generate(make_config(), ModelClient(backend), finished, force=True)

    assert call("generate", finished)[0]


DAMAGE = [b"", b'{"finished": tr', b"\xff\xfe\x00 not text", b'{"finished": true}', b"[]"]


@pytest.mark.parametrize("damage", DAMAGE)
@pytest.mark.parametrize("stage", ORDER)
def test_a_damaged_record_makes_only_its_stage_run_again(
    finished: Path, stage: str, damage: bytes
) -> None:
    (finished / f"{stage}.inputs.json").write_bytes(damage)

    ran = {name: call(name, finished)[0] for name in ORDER}

    assert ran == {name: name == stage for name in ORDER}


@pytest.mark.parametrize("stage", ORDER)
def test_a_stage_stopped_before_its_digests_are_saved_is_not_skipped_next_time(
    finished: Path, stage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def stop(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(stages, "save_input_record", stop)
        with pytest.raises(KeyboardInterrupt):
            call(stage, finished, force=True)

    assert call(stage, finished)[0]


@pytest.mark.parametrize(("stage", "file"), READS)
def test_a_finished_stage_whose_input_was_deleted_names_the_stage_to_run_first(
    finished: Path, stage: str, file: str
) -> None:
    (finished / FILES[file]).unlink()
    first = {"chunks": "ingest", "generated": "generate", "deduped": "dedup"}[file]

    with pytest.raises(MissingInputError, match=f"groundset {first}"):
        call(stage, finished)


def pre_version(run_dir: Path) -> None:
    """Keep only the files the previous version wrote, by name, with their dates unchanged."""
    kept = {
        "config.yaml",
        "chunks.jsonl",
        "generated.jsonl",
        "deduped.jsonl",
        "judged.jsonl",
        "rejected.jsonl",
        "export/benchmark.jsonl",
    }
    for path in run_dir.rglob("*"):
        if path.is_file() and path.relative_to(run_dir).as_posix() not in kept:
            path.unlink()


def test_a_finished_run_directory_from_before_records_skips_every_stage(
    finished: Path, tea: Path
) -> None:
    pre_version(finished)
    gen, judge = StubBackend([]), StubBackend([])

    result = run(make_config(), [tea], ModelClient(gen), finished, judge_client=ModelClient(judge))

    assert gen.prompts == [] and judge.prompts == []
    assert result.skipped == ["ingest", "generate", "dedup", "judge", "export"]


@pytest.mark.parametrize(
    ("file", "again"),
    [
        ("chunks", [True, True, True]),
        ("generated", [False, True, True]),
        ("deduped", [False, False, True]),
    ],
)
def test_in_a_run_directory_from_before_records_a_newer_file_makes_its_readers_run_again(
    finished: Path, file: str, again: list[bool]
) -> None:
    pre_version(finished)
    newer(finished / FILES[file])

    assert [call(stage, finished)[0] for stage in ORDER] == again


@pytest.mark.parametrize(("stage", "file"), READS)
def test_in_a_run_directory_from_before_records_each_input_of_a_stage_counts_by_its_date(
    finished: Path, stage: str, file: str
) -> None:
    pre_version(finished)
    newer(finished / FILES[file])

    assert call(stage, finished)[0]


def test_saved_records_hold_only_digests_and_stay_outside_export(finished: Path) -> None:
    records = sorted(finished.rglob("*.inputs.json"))

    names = [*ORDER, "export.jsonl"]
    assert [r.name for r in records] == sorted(f"{stage}.inputs.json" for stage in names)
    for record in records:
        saved = json.loads(record.read_text())
        assert record.parent == finished
        assert saved["finished"] is True
        assert all(re.fullmatch("[0-9a-f]{64}|missing", d) for d in saved["digests"].values())
