"""Damaged saved verdicts or progress count as changed; the message at max_calls fits --force."""

from collections.abc import Callable
from pathlib import Path

import pytest

from groundset.models.budget import MaxCallsReached
from groundset.pipeline.estimate import Estimate
from tests.scoring.conftest import CONFIG, sample, verdict
from tests.scoring.test_score import Setup
from tests.scoring.test_score_contents import TWO, finished, folder, judged_again
from tests.scoring.test_score_progress import interrupted

Damage = Callable[[bytes], bytes]


def emptied(data: bytes) -> bytes:
    return b""


def not_text(data: bytes) -> bytes:
    return b"\xff\xfe\x00 not text"


def cut_in_the_middle(data: bytes) -> bytes:
    return data[: len(data) // 2 + 5]


def cut_at_a_line_end(data: bytes) -> bytes:
    return data.split(b"\n")[0] + b"\n"


def without_last_line_end(data: bytes) -> bytes:
    return data.rstrip(b"\n")


VERDICT_DAMAGE = [emptied, cut_in_the_middle, cut_at_a_line_end, not_text]
PROGRESS_DAMAGE = [emptied, cut_in_the_middle, without_last_line_end, not_text]


def damage(path: Path, how: Damage) -> None:
    path.write_bytes(how(path.read_bytes()))


@pytest.mark.parametrize("how", VERDICT_DAMAGE)
def test_damaged_saved_verdicts_are_judged_again_and_the_repeat_calls_no_model(
    tmp_path: Path, how: Damage
) -> None:
    setup = finished(tmp_path)
    damage(folder(tmp_path) / "verdicts.jsonl", how)

    again = judged_again(setup)
    result, backend = setup.run([])

    assert backend.prompts == []
    assert result.overall == again


def test_saved_verdicts_with_one_for_a_sample_outside_the_benchmark_are_judged_again(
    tmp_path: Path,
) -> None:
    setup = finished(tmp_path)
    path = folder(tmp_path) / "verdicts.jsonl"
    extra = Setup(tmp_path / "other", [sample(3)])
    extra.run([verdict(True)])
    with path.open("a") as handle:
        handle.write((tmp_path / "other" / "answers.score" / "verdicts.jsonl").read_text())

    judged_again(setup)


@pytest.mark.parametrize("how", PROGRESS_DAMAGE)
def test_an_interrupted_score_with_damaged_progress_judges_every_sample_again(
    tmp_path: Path, how: Damage
) -> None:
    setup = interrupted(tmp_path)
    damage(folder(tmp_path) / "score.progress.jsonl", how)

    judged_again(setup)


@pytest.mark.parametrize(
    ("start", "name", "how"),
    [
        (finished, "verdicts.jsonl", cut_in_the_middle),
        (finished, "verdicts.jsonl", emptied),
        (interrupted, "score.progress.jsonl", cut_in_the_middle),
        (interrupted, "score.progress.jsonl", not_text),
    ],
)
def test_the_estimate_counts_every_sample_and_a_refusal_leaves_the_folder_as_it_was(
    tmp_path: Path, start: Callable[[Path], Setup], name: str, how: Damage
) -> None:
    setup = start(tmp_path)
    damage(folder(tmp_path) / name, how)
    before = {p.name: p.read_bytes() for p in folder(tmp_path).iterdir()}
    seen: list[Estimate] = []

    def refuse(plan: Estimate) -> None:
        seen.append(plan)
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        setup.run([], before=refuse)

    assert [plan.calls for plan in seen] == [2]
    assert {p.name: p.read_bytes() for p in folder(tmp_path).iterdir()} == before


def test_a_forced_score_stopped_at_max_calls_says_to_run_again_without_force(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, TWO, CONFIG + "max_calls: 1\n")

    with pytest.raises(MaxCallsReached) as raised:
        setup.run([verdict(True), verdict(True)], force=True)

    message = str(raised.value)
    assert "without --force" in message
    assert "Run the same command again" not in message
    assert str(folder(tmp_path) / "score.progress.jsonl") in message
    assert "kept when max_calls is raised" in message


def test_after_a_forced_stop_the_next_call_without_force_judges_only_the_second_sample(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, TWO, CONFIG + "max_calls: 1\n")
    with pytest.raises(MaxCallsReached):
        setup.run([verdict(True), verdict(True)], force=True)

    result, backend = setup.run([verdict(False)])

    assert len(backend.prompts) == 1
    assert (result.overall.correct, result.overall.not_correct) == (1, 1)


def test_raising_max_calls_after_a_forced_stop_judges_only_the_samples_without_a_verdict(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, TWO, CONFIG + "max_calls: 1\n")
    with pytest.raises(MaxCallsReached):
        setup.run([verdict(True), verdict(True)], force=True)
    setup.config.write_text(CONFIG + "max_calls: 5\n")

    _, backend = setup.run([verdict(False)])

    assert len(backend.prompts) == 1
