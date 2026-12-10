from typing import Literal

from pydantic import BaseModel, Field

SampleType = Literal["factual", "reasoning", "false_premise", "unanswerable"]
Verdict = Literal["accept", "reject", "edit"]


class Chunk(BaseModel):
    id: str
    source_document: str
    text: str
    position: int


class Sample(BaseModel):
    id: str
    question: str
    answer: str
    sample_type: SampleType
    chunk_id: str
    generator_model: str
    prompt_version: str


class CriterionScore(BaseModel):
    score: int = Field(ge=1, le=5)
    rationale: str


class JudgedSample(Sample):
    scores: dict[str, CriterionScore]
    judge_model: str
    rubric_version: str


class RejectedSample(BaseModel):
    stage: str
    reason: str
    chunk_id: str
    sample_type: SampleType | None = None
    raw_text: str | None = None
    sample_id: str | None = None
    duplicate_of: str | None = None
    note: str | None = None  # the reviewer's reason, for a rejection made in review
    failed_criteria: list[str] | None = None
    scores: dict[str, CriterionScore] | None = None


class ReviewMeta(BaseModel):
    """The review decision as recorded in an exported sample's meta."""

    verdict: Verdict
    original_question: str | None = None
    original_answer: str | None = None


class ExportMeta(BaseModel):
    """Provenance and judge verdict that travel with every exported sample."""

    generator_model: str
    judge_model: str
    prompt_version: str
    rubric_version: str
    scores: dict[str, CriterionScore]
    review: ReviewMeta | None = None


class ExportedSample(BaseModel):
    id: str
    question: str
    answer: str
    sample_type: SampleType
    chunk_text: str
    chunk_id: str
    source_document: str
    meta: ExportMeta


class ProgressUnit(BaseModel):
    """The result of one model-calling unit of a stage, saved as soon as it finishes.

    A generate unit is one chunk and sample type; a judge unit is one sample.
    """

    key: str
    samples: list[Sample] = []
    judged: list[JudgedSample] = []
    rejected: list[RejectedSample] = []
