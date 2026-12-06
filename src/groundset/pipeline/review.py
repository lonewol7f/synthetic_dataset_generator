from pathlib import Path

from pydantic import BaseModel, model_validator

from groundset.pipeline.records import Chunk, JudgedSample, Verdict
from groundset.pipeline.store import read_jsonl

REVIEWS = "review_decisions.jsonl"


class ReviewDecision(BaseModel):
    """A person's verdict on one sample, kept apart from the judged sample itself."""

    sample_id: str
    verdict: Verdict
    question: str | None = None
    answer: str | None = None

    @model_validator(mode="after")
    def _edit_needs_new_text(self) -> "ReviewDecision":
        if self.verdict == "edit" and not (self.question or self.answer):
            raise ValueError("an edit needs a new question or a new answer")
        return self


class ReviewItem(BaseModel):
    """What the review app shows: a judged sample, its chunk and any decision so far."""

    sample: JudgedSample
    chunk: Chunk
    decision: ReviewDecision | None


def load_decisions(run_dir: Path) -> dict[str, ReviewDecision]:
    """Decisions by sample id; when a sample has several, the last one wins."""
    path = run_dir / REVIEWS
    if not path.exists():
        return {}
    return {d.sample_id: d for d in read_jsonl(path, ReviewDecision)}


def save_decision(run_dir: Path, decision: ReviewDecision) -> None:
    with (run_dir / REVIEWS).open("a") as handle:
        handle.write(decision.model_dump_json(exclude_none=True) + "\n")


def review_items(run_dir: Path, judged_file: str, chunks_file: str) -> list[ReviewItem]:
    chunks = {c.id: c for c in read_jsonl(run_dir / chunks_file, Chunk)}
    decisions = load_decisions(run_dir)
    return [
        ReviewItem(sample=s, chunk=chunks[s.chunk_id], decision=decisions.get(s.id))
        for s in read_jsonl(run_dir / judged_file, JudgedSample)
    ]
