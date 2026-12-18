"""A finished score is reused when its inputs have the same contents, whatever the file dates."""

import json
import shutil
from pathlib import Path

import pytest

from groundset.pipeline.estimate import Estimate
from groundset.pipeline.store import write_jsonl
from groundset.scoring import score as score_module
from groundset.scoring.score import Tally
from tests.scoring.conftest import CONFIG, sample, verdict
from tests.scoring.test_score import Setup, newer, older_than
from tests.scoring.test_score_retrieval import CHUNK, HALF

JUDGE = "judge: {provider: ollama, model: judge}"
OPENAI = "judge: {provider: openai, model: judge, api_key_env: SECRET_KEY_VAR}"
TWO = [sample(1), sample(2)]


def folder(tmp_path: Path) -> Path:
    return tmp_path / "answers.score"


def finished(tmp_path: Path, config: str = CONFIG) -> Setup:
    setup = Setup(tmp_path, TWO, config)
    setup.run([verdict(True), verdict(True)])
    return setup


def judged_again(setup: Setup) -> Tally:
    result, backend = setup.run([verdict(False), verdict(False)])
    assert len(backend.prompts) == 2
    return result.overall


@pytest.mark.parametrize("changed", ["answers", "benchmark"])
def test_an_input_with_other_contents_and_an_older_date_is_judged_again_with_its_own_result(
    tmp_path: Path, changed: str
) -> None:
    setup = finished(tmp_path)
    if changed == "answers":
        setup.answers.write_text(setup.answers.read_text().replace("Pipeline", "Other"))
    else:
        write_jsonl(setup.benchmark, [s.model_copy(update={"answer": "New"}) for s in TWO])
    older_than(getattr(setup, changed), folder(tmp_path) / "verdicts.jsonl")

    assert judged_again(setup) == Tally(not_correct=2)


@pytest.mark.parametrize(
    "changed",
    [
        OPENAI.replace("api_key_env: SECRET_KEY_VAR", "host: 'https://example.com/v1'"),
        JUDGE.replace("model: judge", "model: judge2"),
        JUDGE.replace("}", ", host: 'http://localhost:1234'}"),
        JUDGE.replace("}", ", think: false}"),
        JUDGE.replace("}", ", temperature: 0.5}"),
        JUDGE.replace("ollama", "openai"),
    ],
)
def test_a_changed_judge_setting_in_an_older_config_is_judged_again(
    tmp_path: Path, changed: str
) -> None:
    setup = finished(tmp_path)
    setup.config.write_text(CONFIG.replace(JUDGE, changed))
    older_than(setup.config, folder(tmp_path) / "verdicts.jsonl")

    assert judged_again(setup) == Tally(not_correct=2)


def test_the_same_contents_with_newer_dates_make_no_calls_and_return_the_same_result(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, TWO)
    first, _ = setup.run([verdict(True), verdict(False)])
    for path in (setup.benchmark, setup.answers, setup.config):
        newer(path)

    second, backend = setup.run([])

    assert backend.prompts == []
    assert second == first


def test_the_same_files_under_other_names_make_no_calls(tmp_path: Path) -> None:
    setup = finished(tmp_path)
    setup.benchmark = Path(shutil.copy(setup.benchmark, tmp_path / "b.jsonl"))
    setup.answers = Path(shutil.copy(setup.answers, tmp_path / "a.jsonl"))

    _, backend = setup.run([], out=folder(tmp_path))

    assert backend.prompts == []


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (CONFIG, CONFIG + "# a comment\n"),
        (CONFIG, CONFIG.replace("model: gen", "model: other-generator")),
        (CONFIG, CONFIG + "max_calls: 50\n"),
        (CONFIG, CONFIG.replace(JUDGE, JUDGE.replace("}", ", temperature: 0}"))),
        (CONFIG, CONFIG.replace(JUDGE, JUDGE.replace("}", ", host: 'http://localhost:11434'}"))),
        (CONFIG.replace(JUDGE, OPENAI), CONFIG.replace(JUDGE, OPENAI.replace("SECRET", "OTHER"))),
    ],
)
def test_a_change_that_is_not_a_judge_setting_makes_no_calls_on_a_finished_score(
    tmp_path: Path, before: str, after: str
) -> None:
    setup = finished(tmp_path, before)
    setup.config.write_text(after)

    _, backend = setup.run([])

    assert backend.prompts == []


def test_a_changed_retrieval_overlap_changes_the_figures_with_no_calls(tmp_path: Path) -> None:
    setup = Setup(tmp_path, [sample(1).model_copy(update={"chunk_text": CHUNK})])
    line = {"id": "s1", "question": "Question 1?", "answer": "A", "retrieved": [HALF]}
    setup.answers.write_text(json.dumps(line) + "\n")
    first, _ = setup.run([verdict(True)])
    setup.config.write_text(CONFIG + "retrieval_overlap: 0.9\n")

    second, backend = setup.run([])

    assert backend.prompts == []
    assert [r.retrieved for r in (first.retrieval, second.retrieval) if r] == [1, 0]


def test_an_answers_file_changed_while_score_judges_makes_the_next_call_judge_again(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, TWO)

    def change(plan: Estimate) -> None:
        setup.answers.write_text(setup.answers.read_text().replace("Pipeline", "Late"))

    setup.run([verdict(True), verdict(True)], before=change)

    assert judged_again(setup) == Tally(not_correct=2)


@pytest.mark.parametrize("record", ["", '{"finished": tr', "\x00\xff not json", "[]", '{"a": 1}'])
def test_a_record_that_cannot_be_read_makes_score_judge_again_without_an_error(
    tmp_path: Path, record: str
) -> None:
    setup = finished(tmp_path)
    (folder(tmp_path) / "score.inputs.json").write_bytes(record.encode("latin-1"))

    assert judged_again(setup) == Tally(not_correct=2)


def test_a_score_stopped_before_its_digests_are_saved_is_not_taken_for_finished(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    setup = Setup(tmp_path, TWO)

    def stop(*args: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(score_module, "save_input_record", stop)
    with pytest.raises(KeyboardInterrupt):
        setup.run([verdict(True), verdict(True)])
    assert (folder(tmp_path) / "verdicts.jsonl").exists()
    monkeypatch.undo()

    assert judged_again(setup) == Tally(not_correct=2)


def test_a_folder_made_before_this_version_is_asked_about_and_judged_once_then_reused(
    tmp_path: Path,
) -> None:
    setup = finished(tmp_path)
    (folder(tmp_path) / "score.inputs.json").unlink()
    seen: list[Estimate] = []

    result, backend = setup.run([verdict(False), verdict(False)], before=seen.append)
    _, third = setup.run([], before=seen.append)

    assert (len(backend.prompts), [plan.calls for plan in seen]) == (2, [2])
    assert result.overall == Tally(not_correct=2)
    assert third.prompts == []


@pytest.mark.parametrize("ending", [b"\r\n", b"\r"])
def test_both_files_with_carriage_return_line_endings_are_still_read(
    tmp_path: Path, ending: bytes
) -> None:
    setup = Setup(tmp_path, TWO)
    for path in (setup.benchmark, setup.answers):
        path.write_bytes(path.read_bytes().replace(b"\n", ending))

    assert setup.run([verdict(True)] * 2)[0].overall == Tally(correct=2)


def test_force_judges_every_sample_again_when_nothing_changed(tmp_path: Path) -> None:
    _, backend = finished(tmp_path).run([verdict(False)] * 2, force=True)

    assert len(backend.prompts) == 2


def test_the_saved_record_holds_no_text_and_not_the_key_variable_name(tmp_path: Path) -> None:
    finished(tmp_path, CONFIG.replace(JUDGE, OPENAI))

    record = (folder(tmp_path) / "score.inputs.json").read_text()

    for text in ("Pipeline s1", "Chunk text", "Question 1", "SECRET_KEY_VAR", "doc.md"):
        assert text not in record
