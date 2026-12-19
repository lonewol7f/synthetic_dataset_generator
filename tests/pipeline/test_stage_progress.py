"""An interrupted generate or judge continues only when its input files have the same contents."""

import json
import os
import re
from pathlib import Path

import pytest

from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline import stages, store
from groundset.pipeline.records import ProgressUnit
from tests.pipeline.conftest import DAMAGE, LONG_AGO, judge_reply, make_config, newer, reply

TOPICS = ["steeping", "altitude", "harvest", "withering", "kettles", "caffeine", "storage", "oxide"]
QUESTIONS = [f"What does the manual say about {topic} for the tea?" for topic in TOPICS * 4]


def replies() -> list[str]:
    return [reply(q, f"Answer {i}") for i, q in enumerate(QUESTIONS)]


@pytest.fixture
def prepared(tea: Path, kettle: Path, tmp_path: Path) -> Path:
    """A run directory with chunks only: ingested from two documents."""
    run_dir = tmp_path / "run-1"
    stages.ingest(make_config(), [tea, kettle], run_dir)
    return run_dir


def generate_calls(run_dir: Path, *, force: bool = False) -> int:
    backend = StubBackend(replies())
    stages.generate(make_config(), ModelClient(backend), run_dir, force=force)
    return len(backend.prompts)


def judge_calls(run_dir: Path, *, force: bool = False) -> int:
    backend = StubBackend([judge_reply()] * 50)
    stages.judge(make_config(), ModelClient(backend), run_dir, force=force)
    return len(backend.prompts)


def stop_generate(run_dir: Path) -> None:
    """Interrupt generate after one model call."""
    backend = StubBackend(replies()[:1])
    with pytest.raises(IndexError):
        stages.generate(make_config(), ModelClient(backend), run_dir)


def stop_judge(run_dir: Path) -> None:
    """Interrupt judge after one model call."""
    backend = StubBackend([judge_reply()])
    with pytest.raises(IndexError):
        stages.judge(make_config(), ModelClient(backend), run_dir)


@pytest.fixture
def whole(prepared: Path) -> int:
    """The calls a whole generate makes: one for each chunk."""
    return len((prepared / "chunks.jsonl").read_text().splitlines())


def samples_to_judge(run_dir: Path) -> int:
    return len([line for line in (run_dir / "deduped.jsonl").read_text().split("\n") if line])


@pytest.fixture
def judging(prepared: Path) -> Path:
    """The run directory after dedup, with judge interrupted after one sample."""
    generate_calls(prepared)
    stages.dedup(make_config(), prepared)
    assert samples_to_judge(prepared) >= 2
    stop_judge(prepared)
    return prepared


def change(path: Path) -> None:
    """Different contents, and a date older than anything the run wrote."""
    path.write_text(path.read_text() + "\n")
    os.utime(path, ns=(LONG_AGO, LONG_AGO))


def test_an_interrupted_generate_with_different_chunks_and_an_older_date_reuses_nothing(
    prepared: Path, whole: int
) -> None:
    stop_generate(prepared)
    change(prepared / "chunks.jsonl")

    assert generate_calls(prepared) == whole


@pytest.mark.parametrize("file", ["deduped.jsonl", "chunks.jsonl"])
def test_an_interrupted_judge_with_different_inputs_and_an_older_date_reuses_nothing(
    judging: Path, file: str
) -> None:
    change(judging / file)

    assert judge_calls(judging) == samples_to_judge(judging)


def test_an_interrupted_generate_with_the_same_chunks_under_a_newer_date_repeats_no_call(
    prepared: Path, whole: int
) -> None:
    stop_generate(prepared)
    newer(prepared / "chunks.jsonl")

    assert generate_calls(prepared) == whole - 1


def test_an_interrupted_judge_with_the_same_inputs_under_newer_dates_repeats_no_call(
    judging: Path,
) -> None:
    for name in ["deduped.jsonl", "chunks.jsonl"]:
        newer(judging / name)

    assert judge_calls(judging) == samples_to_judge(judging) - 1


def test_chunks_changed_while_generate_works_leave_nothing_for_the_next_generate(
    prepared: Path, whole: int
) -> None:
    chunks = prepared / "chunks.jsonl"

    class ChangesChunks(StubBackend):
        def complete(self, prompt: str, json_schema: dict[str, object]) -> str:
            if len(self.prompts) == 1:
                change(chunks)
            return super().complete(prompt, json_schema)

    with pytest.raises(IndexError):
        stages.generate(make_config(), ModelClient(ChangesChunks(replies()[:2])), prepared)

    assert generate_calls(prepared) == whole


@pytest.mark.parametrize("damage", DAMAGE)
def test_damaged_digests_beside_generate_progress_start_it_again_with_no_error(
    prepared: Path, whole: int, damage: bytes
) -> None:
    stop_generate(prepared)
    (prepared / "generate.progress.inputs.json").write_bytes(damage)

    assert generate_calls(prepared) == whole


@pytest.mark.parametrize("damage", DAMAGE)
def test_damaged_digests_beside_judge_progress_start_it_again_with_no_error(
    judging: Path, damage: bytes
) -> None:
    (judging / "judge.progress.inputs.json").write_bytes(damage)

    assert judge_calls(judging) == samples_to_judge(judging)


def test_a_stop_while_old_progress_is_replaced_leaves_nothing_for_the_old_chunks(
    prepared: Path, whole: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = (prepared / "chunks.jsonl").read_bytes()
    stop_generate(prepared)
    change(prepared / "chunks.jsonl")

    def stop(*args: object, **kwargs: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(store, "save_input_record", stop)
        with pytest.raises(KeyboardInterrupt):
            generate_calls(prepared)
    (prepared / "chunks.jsonl").write_bytes(original)  # the chunks the old progress came from

    assert generate_calls(prepared) == whole


def cut_progress(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])


def test_an_interrupted_generate_with_progress_cut_in_the_middle_of_a_line_starts_again(
    prepared: Path, whole: int
) -> None:
    stop_generate(prepared)
    cut_progress(prepared / "generate.progress.jsonl")

    assert generate_calls(prepared) == whole


def test_an_interrupted_judge_with_progress_cut_in_the_middle_of_a_line_starts_again(
    judging: Path,
) -> None:
    cut_progress(judging / "judge.progress.jsonl")

    assert judge_calls(judging) == samples_to_judge(judging)


def before_this_version(run_dir: Path) -> None:
    """What the previous version left: no digests beside the progress."""
    for path in run_dir.glob("*.progress.inputs.json"):
        path.unlink()


def test_a_generate_interrupted_before_this_version_continues_with_no_calls_for_finished_work(
    prepared: Path, whole: int
) -> None:
    stop_generate(prepared)
    before_this_version(prepared)

    assert generate_calls(prepared) == whole - 1


def test_a_judge_interrupted_before_this_version_continues_with_no_calls_for_finished_work(
    judging: Path,
) -> None:
    before_this_version(judging)

    assert judge_calls(judging) == samples_to_judge(judging) - 1


def test_in_a_run_directory_interrupted_before_this_version_a_newer_input_starts_again(
    prepared: Path, whole: int
) -> None:
    stop_generate(prepared)
    before_this_version(prepared)
    newer(prepared / "chunks.jsonl")

    assert generate_calls(prepared) == whole


@pytest.mark.parametrize("file", ["deduped.jsonl", "chunks.jsonl"])
def test_in_a_judge_interrupted_before_this_version_each_input_with_a_newer_date_starts_again(
    judging: Path, file: str
) -> None:
    before_this_version(judging)
    newer(judging / file)

    assert judge_calls(judging) == samples_to_judge(judging)


def test_a_stop_while_a_finished_stage_deletes_its_progress_leaves_nothing_for_old_chunks(
    prepared: Path, whole: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    finish = store.Progress.finish

    def stop_after_first_deletion(self: store.Progress[ProgressUnit]) -> None:
        real = Path.unlink

        def unlink_then_stop(path: Path, missing_ok: bool = False) -> None:
            real(path, missing_ok=missing_ok)
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", unlink_then_stop)
            finish(self)

    with monkeypatch.context() as patch:
        patch.setattr(store.Progress, "finish", stop_after_first_deletion)
        with pytest.raises(KeyboardInterrupt):
            generate_calls(prepared)
    change(prepared / "chunks.jsonl")

    assert generate_calls(prepared) == whole


def test_progress_from_before_this_version_that_is_continued_and_stopped_again_follows_contents(
    prepared: Path, whole: int
) -> None:
    stop_generate(prepared)
    before_this_version(prepared)
    stop_generate(prepared)  # continued, then stopped again
    change(prepared / "chunks.jsonl")

    assert generate_calls(prepared) == whole


def test_force_on_an_interrupted_generate_reuses_no_saved_progress(
    prepared: Path, whole: int
) -> None:
    stop_generate(prepared)

    assert generate_calls(prepared, force=True) == whole


def test_force_on_an_interrupted_judge_reuses_no_saved_progress(judging: Path) -> None:
    assert judge_calls(judging, force=True) == samples_to_judge(judging)


def assert_only_hashes(record: Path, roles: set[str]) -> None:
    saved = json.loads(record.read_text())
    assert set(saved["digests"]) == roles
    assert all(re.fullmatch("[0-9a-f]{64}", d) for d in saved["digests"].values())


def test_the_digests_beside_generate_progress_hold_only_hashes(prepared: Path) -> None:
    stop_generate(prepared)

    assert_only_hashes(prepared / "generate.progress.inputs.json", {"chunks"})


def test_the_digests_beside_judge_progress_hold_only_hashes(judging: Path) -> None:
    assert_only_hashes(judging / "judge.progress.inputs.json", {"deduped", "chunks"})
