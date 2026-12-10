import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from groundset.pipeline.records import SampleType

DECLINE = "The passage does not say."


class EvalDataError(Exception):
    """A label file or SQuAD slice could not be read."""


class Case(BaseModel):
    """A sample with a known right verdict: the judge should accept good, reject bad."""

    id: str
    sample_type: SampleType
    chunk_text: str
    question: str
    answer: str
    label: Literal["good", "bad"]
    origin: str


def load_labels(path: Path) -> list[Case]:
    """Hand labels as frozen JSONL: the sample text is kept with each label."""
    cases: list[Case] = []
    for number, line in enumerate(_read(path).splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            cases.append(
                Case(
                    id=row["sample_id"],
                    sample_type=row["sample_type"],
                    chunk_text=row["chunk_text"],
                    question=row["question"],
                    answer=row["answer"],
                    label=row["label"],
                    origin=path.name,
                )
            )
        except (ValueError, KeyError, ValidationError) as err:
            raise EvalDataError(f"{path.name}, line {number}: {err}") from err
    return cases


class _Answer(BaseModel):
    text: str


class _Question(BaseModel):
    id: str
    question: str
    answers: list[_Answer]
    is_impossible: bool


class _Paragraph(BaseModel):
    context: str
    qas: list[_Question]


class _Article(BaseModel):
    paragraphs: list[_Paragraph]


class _SquadFile(BaseModel):
    data: list[_Article]


def load_squad_cases(path: Path, limit: int) -> list[Case]:
    """Cases from the first `limit` SQuAD 2.0 questions; the bad ones are built, not invented.

    Answerable: gold answer (good); another question's answer from the same paragraph (bad).
    Unanswerable: declining answer (good). Answerable with a declining answer (bad).
    """
    try:
        squad = _SquadFile.model_validate_json(_read(path))
    except ValidationError as err:
        raise EvalDataError(f"{path.name} is not a SQuAD 2.0 file: {err}") from err
    cases: list[Case] = []
    taken = 0
    for article in squad.data:
        for paragraph in article.paragraphs:
            for question in paragraph.qas:
                if taken == limit:
                    return cases
                taken += 1
                cases.extend(_cases_for(question, paragraph, path.name))
    return cases


def _cases_for(question: _Question, paragraph: _Paragraph, origin: str) -> list[Case]:
    def make(
        suffix: str, sample_type: SampleType, answer: str, label: Literal["good", "bad"]
    ) -> Case:
        return Case(
            id=f"{question.id}:{suffix}",
            sample_type=sample_type,
            chunk_text=paragraph.context,
            question=question.question,
            answer=answer,
            label=label,
            origin=origin,
        )

    if question.is_impossible or not question.answers:
        return [make("declined", "unanswerable", DECLINE, "good")]
    gold = question.answers[0].text
    cases = [make("gold", "factual", gold, "good")]
    wrong_answer = next(
        (
            other.answers[0].text
            for other in paragraph.qas
            if other.answers and other.answers[0].text != gold
        ),
        None,
    )
    if wrong_answer is not None:
        cases.append(make("swapped", "factual", wrong_answer, "bad"))
    cases.append(make("declined", "unanswerable", DECLINE, "bad"))
    return cases


def _read(path: Path) -> str:
    try:
        return path.read_text()
    except OSError as err:
        raise EvalDataError(f"Cannot read {path}: {err.strerror}") from err
