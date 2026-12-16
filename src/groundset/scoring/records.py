"""The record `score` saves for each pipeline answer."""

from typing import Literal

from pydantic import BaseModel

from groundset.pipeline.records import SampleType


class AnswerVerdict(BaseModel):
    """`missing` and `no_verdict` are not the judge's: no answer was given, or no valid reply."""

    id: str
    sample_type: SampleType
    pipeline_answer: str
    verdict: Literal["correct", "not_correct", "missing", "no_verdict"]
    rationale: str = ""
    judge_model: str
    rubric_version: str
    raw_text: str | None = None
