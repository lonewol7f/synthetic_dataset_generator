from pydantic import BaseModel

from groundset.config import Config
from groundset.eval.cases import Case
from groundset.models.client import ModelClient
from groundset.pipeline.judge import judge_samples
from groundset.pipeline.records import Chunk, Sample


class Agreement(BaseModel):
    total: int = 0
    agree: int = 0
    accepted_bad: int = 0
    rejected_good: int = 0
    no_verdict: int = 0


class EvalReport(BaseModel):
    overall: Agreement
    by_type: dict[str, Agreement]


def evaluate(cases: list[Case], config: Config, client: ModelClient) -> EvalReport:
    """Judge every case and count where the judge's verdict matches its label."""
    samples = [
        Sample(
            id=c.id,
            question=c.question,
            answer=c.answer,
            sample_type=c.sample_type,
            chunk_id=c.id,
            generator_model="eval",
            prompt_version="eval",
        )
        for c in cases
    ]
    chunks = [
        Chunk(id=c.id, source_document=c.origin, text=c.chunk_text, position=0) for c in cases
    ]
    judged, rejected = judge_samples(samples, chunks, client, config, {}, lambda _unit: None)
    accepted = {s.id for s in judged}
    no_verdict = {r.sample_id for r in rejected if r.reason == "invalid_output"}

    report = EvalReport(overall=Agreement(), by_type={})
    for c in cases:
        tally = report.by_type.setdefault(c.sample_type, Agreement())
        for counts in (report.overall, tally):
            counts.total += 1
            if c.id in no_verdict:
                counts.no_verdict += 1
            elif (c.id in accepted) == (c.label == "good"):
                counts.agree += 1
            elif c.label == "bad":
                counts.accepted_bad += 1
            else:
                counts.rejected_good += 1
    return report
