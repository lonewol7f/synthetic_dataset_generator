from typing import Literal

from pydantic import BaseModel

SampleType = Literal["factual", "reasoning", "false_premise", "unanswerable"]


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


class RejectedSample(BaseModel):
    stage: str
    reason: str
    chunk_id: str
    raw_text: str | None = None
    sample_id: str | None = None
    duplicate_of: str | None = None


class ExportedSample(BaseModel):
    id: str
    question: str
    answer: str
    sample_type: SampleType
    chunk_text: str
    chunk_id: str
    source_document: str
    meta: dict[str, str]
