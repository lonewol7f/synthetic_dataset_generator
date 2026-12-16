from pathlib import Path

import pytest

from groundset import score
from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.scoring.inputs import AnswersFileError, BenchmarkFileError
from tests.scoring.conftest import sample, verdict, write_inputs


def score_without_replies(paths: tuple[Path, Path, Path]) -> None:
    """The stub has no replies, so any model call fails the test."""
    benchmark, answers, config = paths
    score(benchmark, answers, config, ModelClient(StubBackend([])))


def with_second_line(tmp_path: Path, second: str) -> tuple[Path, Path, Path]:
    paths = write_inputs(tmp_path, [sample(1), sample(2)])
    paths[1].write_text(paths[1].read_text().splitlines()[0] + "\n" + second + "\n")
    return paths


def test_an_unknown_id_is_refused_with_its_line_and_no_model_call(tmp_path: Path) -> None:
    unknown = '{"id": "zz", "question": "Q?", "answer": "A"}'

    with pytest.raises(AnswersFileError, match=r"line 2 .*'zz'.*not in the benchmark"):
        score_without_replies(with_second_line(tmp_path, unknown))


def test_a_repeated_id_is_refused_with_both_lines(tmp_path: Path) -> None:
    repeat = '{"id": "s1", "question": "Question 1?", "answer": "again"}'

    with pytest.raises(AnswersFileError, match=r"line 2 repeats the id 's1' from line 1"):
        score_without_replies(with_second_line(tmp_path, repeat))


def test_a_changed_question_is_refused_saying_the_benchmark_changed(tmp_path: Path) -> None:
    changed = '{"id": "s2", "question": "Old question?", "answer": "A"}'

    with pytest.raises(AnswersFileError, match=r"line 2 .*'s2'.*benchmark has changed"):
        score_without_replies(with_second_line(tmp_path, changed))


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("{not json", r"line 2 is not valid JSON"),
        ('{"id": "s2", "question": "Question 2?"}', r"line 2 has no 'answer'"),
        ('{"id": "s2", "question": "Question 2?", "answer": "A", "extra": 1}', r"'extra'"),
        ('{"id": "s2", "question": "Question 2?", "answer": 7}', r"line 2 .*'answer'.*text"),
        ('["s2"]', r"line 2 is not a JSON object"),
    ],
)
def test_a_badly_formed_line_is_refused_with_its_line_number(
    tmp_path: Path, line: str, message: str
) -> None:
    with pytest.raises(AnswersFileError, match=message):
        score_without_replies(with_second_line(tmp_path, line))


def test_a_mistake_on_the_last_line_is_reported_before_any_call_for_the_lines_before_it(
    tmp_path: Path,
) -> None:
    paths = write_inputs(tmp_path, [sample(1), sample(2), sample(3)])
    first, second, _ = paths[1].read_text().splitlines()
    paths[1].write_text(f"{first}\n{second}\n{{not json\n")

    with pytest.raises(AnswersFileError, match=r"line 3 is not valid JSON"):
        score_without_replies(paths)


def test_line_numbers_stay_right_after_a_raw_line_separator_inside_an_answer(
    tmp_path: Path,
) -> None:
    paths = write_inputs(tmp_path, [sample(1), sample(2)])
    first = '{"id": "s1", "question": "Question 1?", "answer": "a\u2028b\u2029c\u0085d"}'
    paths[1].write_text(first + "\n{not json\n")

    with pytest.raises(AnswersFileError, match=r"line 2 is not valid JSON"):
        score_without_replies(paths)


def test_a_missing_answers_file_is_refused_saying_how_to_fix_it(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path, [sample(1)])
    paths[1].unlink()

    with pytest.raises(AnswersFileError, match=r"Cannot read the answers file .*Check the path"):
        score_without_replies(paths)


def test_a_missing_benchmark_file_is_refused_saying_how_to_fix_it(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path, [sample(1)])
    paths[0].unlink()

    with pytest.raises(
        BenchmarkFileError, match=r"Cannot read the benchmark file .*Check the path"
    ):
        score_without_replies(paths)


def test_a_benchmark_with_no_samples_is_refused_without_calling_it_a_bad_export(
    tmp_path: Path,
) -> None:
    paths = write_inputs(tmp_path, [sample(1)])
    paths[0].write_text("")

    with pytest.raises(BenchmarkFileError, match=r"holds no samples.*rejected\.jsonl") as raised:
        score_without_replies(paths)
    assert "not a groundset" not in str(raised.value)


def test_a_utf8_byte_order_mark_is_ignored_in_both_files(tmp_path: Path) -> None:
    paths = write_inputs(tmp_path, [sample(1)])
    for path in paths[:2]:
        path.write_text("\ufeff" + path.read_text(), encoding="utf-8")
    replies = [verdict(True)]

    result = score(*paths, ModelClient(StubBackend(replies)))

    assert result.overall.correct == 1


@pytest.mark.parametrize("content", ['{"id": "s1"}\n', "not json\n"])
def test_a_file_that_is_not_a_groundset_export_is_refused(tmp_path: Path, content: str) -> None:
    paths = write_inputs(tmp_path, [sample(1)])
    paths[0].write_text(content)

    with pytest.raises(BenchmarkFileError, match=r"not a groundset JSONL export.*groundset export"):
        score_without_replies(paths)
