"""An interrupted score continues when its inputs have the same contents, not by file dates."""

from pathlib import Path

import pytest

from groundset.models.budget import MaxCallsReached
from groundset.pipeline import store
from groundset.pipeline.estimate import Estimate
from groundset.pipeline.store import write_jsonl
from groundset.scoring.score import Tally
from tests.scoring.conftest import CONFIG, verdict
from tests.scoring.test_score import Setup, interrupt, older_than
from tests.scoring.test_score_contents import JUDGE, OPENAI, TWO, finished, folder, judged_again

DIGESTS = "score.progress.inputs.json"


def interrupted(tmp_path: Path, config: str = CONFIG) -> Setup:
    """A score of two samples that stopped after the first verdict."""
    setup = Setup(tmp_path, TWO, config)
    interrupt(setup, [verdict(True)])
    return setup


def test_raising_max_calls_continues_a_score_stopped_at_max_calls(tmp_path: Path) -> None:
    setup = Setup(tmp_path, TWO, CONFIG + "max_calls: 1\n")
    with pytest.raises(MaxCallsReached):
        setup.run([verdict(True), verdict(True)])
    setup.config.write_text(CONFIG + "max_calls: 5\n")

    result, backend = setup.run([verdict(False)])

    assert len(backend.prompts) == 1
    assert result.overall == Tally(correct=1, not_correct=1)


@pytest.mark.parametrize("changed", ["answers", "benchmark", "config"])
def test_an_interrupted_score_with_changed_inputs_and_an_older_date_is_judged_again(
    tmp_path: Path, changed: str
) -> None:
    setup = interrupted(tmp_path)
    if changed == "answers":
        setup.answers.write_text(setup.answers.read_text().replace("Pipeline", "Other"))
    elif changed == "benchmark":
        write_jsonl(setup.benchmark, [s.model_copy(update={"answer": "New"}) for s in TWO])
    else:
        setup.config.write_text(CONFIG.replace("model: judge", "model: judge2"))
    older_than(getattr(setup, changed), folder(tmp_path) / "score.progress.jsonl")

    assert judged_again(setup) == Tally(not_correct=2)


def test_an_answers_file_changed_while_an_interrupted_score_judges_is_judged_again(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, TWO)

    def change(plan: Estimate) -> None:
        setup.answers.write_text(setup.answers.read_text().replace("Pipeline", "Late"))

    with pytest.raises(IndexError):
        setup.run([verdict(True)], before=change)

    assert judged_again(setup) == Tally(not_correct=2)


@pytest.mark.parametrize("record", ["", '{"benchmark": "ab', "\x00\xff not json", "[]", '{"a": 1}'])
def test_progress_digests_that_cannot_be_read_make_score_judge_again_without_an_error(
    tmp_path: Path, record: str
) -> None:
    setup = interrupted(tmp_path)
    (folder(tmp_path) / DIGESTS).write_bytes(record.encode("latin-1"))

    assert judged_again(setup) == Tally(not_correct=2)


def test_stopping_before_new_digests_are_saved_never_reuses_old_verdicts_for_new_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = interrupted(tmp_path)
    original = setup.answers.read_text()
    setup.answers.write_text(original.replace("Pipeline", "Other"))
    real = store.write_text

    def stop_at_digests(path: Path, text: str) -> None:
        if path.name == DIGESTS:
            raise KeyboardInterrupt
        real(path, text)

    monkeypatch.setattr(store, "write_text", stop_at_digests)
    with pytest.raises(KeyboardInterrupt):
        setup.run([verdict(True), verdict(True)])
    monkeypatch.undo()
    setup.answers.write_text(original)  # back to what the old verdicts were made from

    assert judged_again(setup) == Tally(not_correct=2)


def test_an_interrupted_folder_made_before_this_version_is_asked_about_and_judged_once(
    tmp_path: Path,
) -> None:
    setup = interrupted(tmp_path)
    (folder(tmp_path) / DIGESTS).unlink()
    seen: list[Estimate] = []

    result, backend = setup.run([verdict(False), verdict(False)], before=seen.append)
    _, third = setup.run([], before=seen.append)

    assert (len(backend.prompts), [plan.calls for plan in seen]) == (2, [2])
    assert result.overall == Tally(not_correct=2)
    assert third.prompts == []


def test_the_digests_beside_the_progress_hold_no_text_and_not_the_key_variable_name(
    tmp_path: Path,
) -> None:
    interrupted(tmp_path, CONFIG.replace(JUDGE, OPENAI))

    record = (folder(tmp_path) / DIGESTS).read_text()

    assert record.startswith("{")
    for text in ("Pipeline s1", "Chunk text", "Question 1", "SECRET_KEY_VAR", "doc.md"):
        assert text not in record


def test_a_finished_score_leaves_no_progress_or_progress_digests(tmp_path: Path) -> None:
    finished(tmp_path)

    assert not (folder(tmp_path) / "score.progress.jsonl").exists()
    assert not (folder(tmp_path) / DIGESTS).exists()
