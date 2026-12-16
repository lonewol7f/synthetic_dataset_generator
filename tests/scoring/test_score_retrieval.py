import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest

from groundset import ScoreResult
from groundset.scoring.inputs import AnswersFileError
from tests.scoring.conftest import CONFIG, sample, verdict, write_inputs
from tests.scoring.test_score import Setup, older_than

CHUNK = "one two three four five six seven eight nine ten"
UNRELATED = "red green blue yellow orange purple pink brown black white"
HALF = "one two three four five six seven alpha beta gamma"  # 3 of its 6 sequences are in CHUNK


def scored(
    tmp_path: Path,
    lines: Sequence[Mapping[str, object]],
    chunk: str = CHUNK,
    sample_types: tuple[str, ...] = ("factual",),
    replies: list[str] | None = None,
    config: str = CONFIG,
) -> ScoreResult:
    """Score one sample per type; each answers line gets the fields in the same-position dict."""
    samples = [
        sample(i, kind).model_copy(update={"chunk_text": chunk})
        for i, kind in enumerate(sample_types, start=1)
    ]
    setup = Setup(tmp_path, samples, config)
    answers = [
        {"id": s.id, "question": s.question, "answer": f"Pipeline {s.id}", **extra}
        for s, extra in zip(samples, lines, strict=True)
    ]
    setup.answers.write_text("\n".join(json.dumps(line) for line in answers) + "\n")
    result, _ = setup.run(replies or [verdict(True)] * len(samples))
    return result


def figures(result: ScoreResult) -> tuple[int, int, int, int]:
    """Retrieved, total, wrong answers with the source text, wrong answers without it."""
    found = result.retrieval
    assert found is not None
    return found.retrieved, found.total, found.wrong_with_source, found.wrong_without_source


def found(tmp_path: Path, passages: list[str], chunk: str = CHUNK) -> bool:
    """Whether one sample with these retrieved passages counts as having its source text."""
    return figures(scored(tmp_path, [{"retrieved": passages}], chunk=chunk))[0] == 1


def test_a_passage_that_is_the_chunk_itself_counts_as_retrieved(tmp_path: Path) -> None:
    assert found(tmp_path, [CHUNK])


def test_a_passage_from_another_chunk_is_not_retrieved(tmp_path: Path) -> None:
    # The last shares four words, but five-word sequences are compared.
    assert not found(tmp_path, [UNRELATED, "one two three four zzz"])


def test_a_part_of_the_chunk_and_a_longer_text_holding_it_count_as_retrieved(
    tmp_path: Path,
) -> None:
    part = "one two three four five six seven eight"
    longer = "intro words before " + CHUNK + " and some words after"
    lines = [{"retrieved": [part]}, {"retrieved": [longer]}]

    result = scored(tmp_path, lines, sample_types=("factual", "factual"))

    assert figures(result)[:2] == (2, 2)


def test_case_and_punctuation_do_not_prevent_a_match(tmp_path: Path) -> None:
    assert found(tmp_path, ["One, TWO; three! (Four) five: six... SEVEN -- eight? nine, ten."])


@pytest.mark.parametrize(
    ("chunk", "passage", "matches"),
    [
        ("the _fox jumps_ high", "fox jumps", True),
        (CHUNK, " ".join(f"_{word}_" for word in CHUNK.split()), True),
        ("___", "___", False),
    ],
)
def test_underscores_are_punctuation_not_letters(
    tmp_path: Path, chunk: str, passage: str, matches: bool
) -> None:
    assert found(tmp_path, [passage], chunk) == matches


def test_a_text_under_five_words_matches_when_one_contains_the_other(tmp_path: Path) -> None:
    assert found(tmp_path, ["Fast cars!"], "Very fast cars exist")


def test_a_short_text_is_compared_by_whole_words_not_letters(tmp_path: Path) -> None:
    assert not found(tmp_path, ["art"], "A big party")


def test_a_text_with_no_words_left_is_never_a_match(tmp_path: Path) -> None:
    (tmp_path / "empty_chunk").mkdir()
    passages = ["", " ?! ", "..."]

    assert not found(tmp_path, passages)
    assert not found(tmp_path / "empty_chunk", passages, chunk="!!!")


def test_one_matching_passage_among_several_is_enough_and_an_empty_list_is_not_retrieved(
    tmp_path: Path,
) -> None:
    lines: list[dict[str, object]] = [
        {"retrieved": [UNRELATED, "x y", CHUNK, UNRELATED]},
        {"retrieved": []},
    ]

    result = scored(tmp_path, lines, sample_types=("factual", "factual"))

    assert figures(result)[:2] == (1, 2)


def test_unanswerable_samples_are_left_out_of_the_retrieval_figures(tmp_path: Path) -> None:
    lines = [{"retrieved": [CHUNK]}, {"retrieved": [CHUNK]}]

    result = scored(
        tmp_path,
        lines,
        sample_types=("factual", "unanswerable"),
        replies=[verdict(True), verdict(False)],
    )

    assert figures(result) == (1, 1, 0, 0)


def test_wrong_answers_split_by_the_source_text_leave_out_correct_missing_and_no_verdict(
    tmp_path: Path,
) -> None:
    lines: list[dict[str, object]] = [
        {"retrieved": [CHUNK]},  # wrong, with the source text
        {"retrieved": []},  # wrong, without it
        {"retrieved": []},  # correct
        {"retrieved": [], "answer": "  "},  # missing
        {"retrieved": [CHUNK]},  # no verdict
    ]
    replies = [verdict(False), verdict(False), verdict(True), "not json", "not json"]

    result = scored(tmp_path, lines, sample_types=("factual",) * 5, replies=replies)

    assert result.overall.no_verdict == 1
    assert result.overall.missing == 1
    assert figures(result) == (2, 5, 1, 1)


def test_raising_retrieval_overlap_turns_a_half_overlapping_passage_into_a_miss(
    tmp_path: Path,
) -> None:
    (tmp_path / "strict").mkdir()
    strict = scored(
        tmp_path / "strict", [{"retrieved": [HALF]}], config=CONFIG + "retrieval_overlap: 0.6\n"
    )

    assert found(tmp_path, [HALF])  # exactly half is a match at the default 0.5
    assert figures(strict)[:2] == (0, 1)


def test_without_the_field_there_are_no_retrieval_figures(tmp_path: Path) -> None:
    result = scored(tmp_path, [{}, {}], sample_types=("factual", "factual"))

    assert result.retrieval is None


def test_the_figures_cover_only_the_lines_that_have_the_field(tmp_path: Path) -> None:
    lines: list[dict[str, object]] = [{"retrieved": [CHUNK]}, {}, {"retrieved": []}]

    result = scored(tmp_path, lines, sample_types=("factual",) * 3, replies=[verdict(False)] * 3)

    assert figures(result) == (1, 2, 1, 1)


def test_a_saved_verdict_set_that_lacks_a_sample_of_the_current_files_does_not_crash(
    tmp_path: Path,
) -> None:
    setup = Setup(tmp_path, [sample(1)])
    setup.run([verdict(True)])
    write_inputs(tmp_path, [sample(1), sample(2)])
    lines = [
        {"id": s.id, "question": s.question, "answer": "A", "retrieved": [s.chunk_text]}
        for s in (sample(1), sample(2))
    ]
    setup.answers.write_text("\n".join(json.dumps(line) for line in lines) + "\n")
    for path in (setup.benchmark, setup.answers, setup.config):
        older_than(path, tmp_path / "answers.score" / "verdicts.jsonl")

    result, backend = setup.run([])

    assert backend.prompts == []
    assert figures(result) == (2, 2, 0, 0)


@pytest.mark.parametrize("value", [None, "Chunk text 1.", [1], ["fine", None], {"a": "b"}])
def test_a_retrieved_value_that_is_not_a_list_of_strings_is_refused_with_its_line(
    tmp_path: Path, value: object
) -> None:
    with pytest.raises(AnswersFileError, match=r"line 1 has a 'retrieved' that is not a list of"):
        scored(tmp_path, [{"retrieved": value}])
