"""Mark a pipeline's answers against a benchmark with the judge model."""

from collections import Counter
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict

from groundset.config import load_config
from groundset.models.budget import CallBudget
from groundset.models.client import InvalidOutput, ModelClient
from groundset.pipeline.gate import gated_models
from groundset.pipeline.records import ExportedSample, SampleType
from groundset.pipeline.store import read_jsonl, write_jsonl
from groundset.prompts import fill

RUBRIC_VERSIONS: dict[str, str] = {
    "factual": "answer_verdict_factual_reasoning.v1",
    "reasoning": "answer_verdict_factual_reasoning.v1",
    "false_premise": "answer_verdict_false_premise.v1",
    "unanswerable": "answer_verdict_unanswerable.v1",
}


class UnsupportedScoreError(Exception):
    """This version of `score` cannot use the judge model yet."""


class PipelineAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    answer: str


class AnswerReply(BaseModel):
    """The judge's reply. The rationale comes first because models fill fields in order."""

    rationale: str
    verdict: Literal["correct", "not_correct"]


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


class Tally(BaseModel):
    correct: int = 0
    not_correct: int = 0
    missing: int = 0
    no_verdict: int = 0

    @property
    def counted(self) -> int:
        """Every sample but those with no verdict; missing answers stay in."""
        return self.correct + self.not_correct + self.missing

    @property
    def share(self) -> float:
        return self.correct / self.counted if self.counted else 0.0


class ScoreResult(BaseModel):
    judge_model: str
    by_type: dict[SampleType, Tally]

    @property
    def overall(self) -> Tally:
        tallies = [tally.model_dump() for tally in self.by_type.values()]
        return Tally(**{name: sum(t[name] for t in tallies) for name in Tally.model_fields})


def _refuse_unsupported(judge_is_gated: bool) -> None:
    if judge_is_gated:
        raise UnsupportedScoreError(
            "score only works with an Ollama judge on this computer for now. "
            "Set judge to provider: ollama with a localhost host."
        )


def _verdict(sample: ExportedSample, answer: str, client: ModelClient) -> AnswerVerdict:
    version = RUBRIC_VERSIONS[sample.sample_type]
    record = AnswerVerdict(
        id=sample.id,
        sample_type=sample.sample_type,
        pipeline_answer=answer,
        verdict="missing",
        judge_model=client.model,
        rubric_version=version,
    )
    if not answer.strip():
        return record
    prompt = fill(
        version,
        chunk=sample.chunk_text,
        question=sample.question,
        gold_answer=sample.answer,
        pipeline_answer=answer,
    )
    reply = client.generate(prompt, AnswerReply)
    if isinstance(reply, InvalidOutput):
        return record.model_copy(update={"verdict": "no_verdict", "raw_text": reply.raw_text})
    return record.model_copy(update=reply.model_dump())


def score(
    benchmark: Path,
    answers: Path,
    config: Path,
    client: ModelClient,
    *,
    out: Path | None = None,
) -> ScoreResult:
    """Write one verdict per benchmark sample to `verdicts.jsonl`.

    Like `groundset.run`, it does not ask first.
    """
    loaded = load_config(config)
    samples = read_jsonl(benchmark, ExportedSample)
    _refuse_unsupported(bool(gated_models([("judge", loaded.judge)])))
    answers_by_id = {a.id: a for a in read_jsonl(answers, PipelineAnswer)}
    client = client.with_budget(CallBudget(loaded.max_calls))
    verdicts = [
        _verdict(s, answers_by_id[s.id].answer if s.id in answers_by_id else "", client)
        for s in samples
    ]
    out_dir = out or answers.parent / f"{answers.stem}.score"
    write_jsonl(out_dir / "verdicts.jsonl", verdicts)
    counts: dict[SampleType, Counter[str]] = {}
    for v in verdicts:
        counts.setdefault(v.sample_type, Counter())[v.verdict] += 1
    by_type = {name: Tally(**counts[name]) for name in get_args(SampleType) if name in counts}
    return ScoreResult(judge_model=client.model, by_type=by_type)
