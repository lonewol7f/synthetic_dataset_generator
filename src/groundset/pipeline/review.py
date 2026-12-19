from pathlib import Path

from pydantic import BaseModel, model_validator

from groundset.pipeline.records import Chunk, JudgedSample, RejectedSample, Verdict
from groundset.pipeline.store import (
    STAGES_BEFORE_JUDGED,
    parse_jsonl,
    read_jsonl,
    require,
    require_chunks,
)

REVIEWS = "review_decisions.jsonl"


class ReviewDecision(BaseModel):
    """A person's verdict on one sample, kept apart from the judged sample itself."""

    sample_id: str
    verdict: Verdict
    question: str | None = None
    answer: str | None = None
    note: str | None = None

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


def parse_decisions(data: bytes | None) -> dict[str, ReviewDecision]:
    """Decisions by sample id from the file's bytes (None: no file); the last one wins."""
    if data is None:
        return {}
    return {d.sample_id: d for d in parse_jsonl(data.decode(), ReviewDecision)}


def load_decisions(run_dir: Path) -> dict[str, ReviewDecision]:
    path = run_dir / REVIEWS
    return parse_decisions(path.read_bytes() if path.exists() else None)


def save_decision(run_dir: Path, decision: ReviewDecision) -> None:
    # Checked on save, not on the model, so decisions written before reasons existed still load.
    if decision.verdict == "reject" and not (decision.note or "").strip():
        raise ValueError("a rejection needs a reason")
    path = run_dir / REVIEWS
    # A hand-edited file may end without a line end: start a new line, keep what is there.
    unfinished = path.exists() and path.read_bytes()[-1:] not in (b"", b"\n", b"\r")
    with path.open("a") as handle:
        handle.write(("\n" if unfinished else "") + decision.model_dump_json(exclude_none=True))
        handle.write("\n")


def review_rejections(
    judged: list[JudgedSample], decisions: dict[str, ReviewDecision]
) -> list[RejectedSample]:
    """A rejected sample record for every sample whose latest decision is reject."""
    return [
        RejectedSample(
            stage="review",
            reason="rejected_in_review",
            chunk_id=sample.chunk_id,
            sample_type=sample.sample_type,
            sample_id=sample.id,
            scores=sample.scores,
            note=decision.note,
        )
        for sample in judged
        if (decision := decisions.get(sample.id)) and decision.verdict == "reject"
    ]


def review_items(run_dir: Path, judged_file: str, chunks_file: str) -> list[ReviewItem]:
    require(run_dir, judged_file, "judge")
    require(run_dir, chunks_file, "ingest")
    chunks = {c.id: c for c in read_jsonl(run_dir / chunks_file, Chunk)}
    samples = read_jsonl(run_dir / judged_file, JudgedSample)
    require_chunks(
        run_dir, samples, chunks.values(), judged_file, chunks_file, STAGES_BEFORE_JUDGED
    )
    decisions = load_decisions(run_dir)
    return [
        ReviewItem(sample=s, chunk=chunks[s.chunk_id], decision=decisions.get(s.id))
        for s in samples
    ]
