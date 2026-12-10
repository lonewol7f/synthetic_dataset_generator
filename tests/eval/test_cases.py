from pathlib import Path

import pytest

from groundset.eval.cases import EvalDataError, load_labels, load_squad_cases
from tests.eval.conftest import answerable, impossible, label_row, write_jsonl, write_slice


def test_labels_become_cases_keeping_text_label_and_file_name(tmp_path: Path) -> None:
    rows = [label_row(), label_row(sample_id="b", label="bad")]
    path = write_jsonl(tmp_path / "labels.jsonl", rows)

    cases = load_labels(path)

    assert [(c.id, c.label, c.origin) for c in cases] == [
        ("kettle-000-factual-0", "good", "labels.jsonl"),
        ("b", "bad", "labels.jsonl"),
    ]
    assert cases[0].chunk_text == "The kettle boils water in two minutes."


def test_a_label_that_is_not_good_or_bad_names_the_file_and_line(tmp_path: Path) -> None:
    path = write_jsonl(tmp_path / "labels.jsonl", [label_row(), label_row(label="maybe")])

    with pytest.raises(EvalDataError, match=r"labels\.jsonl.*line 2"):
        load_labels(path)


def test_an_answerable_question_gives_a_good_case_and_a_bad_one_with_another_questions_answer(
    tmp_path: Path,
) -> None:
    questions = [answerable("q1", "Q one?", "Alpha"), answerable("q2", "Q two?", "Beta")]
    path = write_slice(tmp_path / "slice.json", questions)

    by_id = {c.id: c for c in load_squad_cases(path, limit=10)}

    assert (by_id["q1:gold"].label, by_id["q1:gold"].answer) == ("good", "Alpha")
    assert (by_id["q1:swapped"].label, by_id["q1:swapped"].answer) == ("bad", "Beta")
    assert by_id["q1:gold"].sample_type == "factual"
    assert by_id["q1:gold"].chunk_text == "Ctx."


def test_an_answerable_question_with_no_other_answer_in_its_paragraph_has_no_swapped_case(
    tmp_path: Path,
) -> None:
    path = write_slice(tmp_path / "slice.json", [answerable("q1", "Q one?", "Alpha")])

    ids = [c.id for c in load_squad_cases(path, limit=10)]

    assert "q1:swapped" not in ids
    assert "q1:gold" in ids


def test_an_impossible_question_is_good_when_declined_and_an_answerable_one_declined_is_bad(
    tmp_path: Path,
) -> None:
    questions = [impossible("u1", "Trick?"), answerable("q1", "Q?", "A")]
    path = write_slice(tmp_path / "slice.json", questions)

    by_id = {c.id: c for c in load_squad_cases(path, limit=10)}

    unanswerable = by_id["u1:declined"]
    assert (unanswerable.label, unanswerable.sample_type) == ("good", "unanswerable")
    assert (by_id["q1:declined"].label, by_id["q1:declined"].sample_type) == (
        "bad",
        "unanswerable",
    )
    assert unanswerable.answer == by_id["q1:declined"].answer


def test_the_limit_counts_questions_in_file_order_not_cases(tmp_path: Path) -> None:
    questions = [answerable("q1", "A?", "a"), answerable("q2", "B?", "b"), impossible("u3", "C?")]
    path = write_slice(tmp_path / "slice.json", questions)

    ids = {c.id.split(":")[0] for c in load_squad_cases(path, limit=2)}

    assert ids == {"q1", "q2"}
