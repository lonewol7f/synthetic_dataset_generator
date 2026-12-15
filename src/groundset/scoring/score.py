"""Mark a pipeline's answers against a benchmark with the judge model."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from groundset.config import load_config
from groundset.models.budget import CallBudget
from groundset.models.client import BackendError, InvalidOutput, ModelClient
from groundset.pipeline.gate import gated_models
from groundset.pipeline.records import ExportedSample, SampleType
from groundset.pipeline.store import read_jsonl, write_jsonl
from groundset.prompts import fill

RUBRIC_VERSIONS: dict[str, str] = {
    "factual": "answer_verdict_factual_reasoning.v1",
    "reasoning": "answer_verdict_factual_reasoning.v1",
}


class UnsupportedScoreError(Exception):
    """This version of `score` cannot handle the benchmark or the judge model yet."""


class PipelineAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    question: str
    answer: str


class AnswerReply(BaseModel):
    """The judge's reply. The rationale comes first because models fill fields in order."""

    rationale: str
    verdict: Literal["correct", "not_correct"]


class AnswerVerdict(AnswerReply):
    id: str
    sample_type: SampleType
    pipeline_answer: str
    judge_model: str
    rubric_version: str


class ScoreResult(BaseModel):
    judge_model: str
    correct: int
    total: int

    @property
    def share(self) -> float:
        return self.correct / self.total if self.total else 0.0


def _refuse_unsupported(samples: list[ExportedSample], judge_is_gated: bool) -> None:
    other = sorted({s.sample_type for s in samples} - set(RUBRIC_VERSIONS))
    if other:
        raise UnsupportedScoreError(
            f"This benchmark holds {', '.join(other)} samples, which score cannot mark yet. "
            "Use a benchmark with only factual and reasoning samples for now."
        )
    if judge_is_gated:
        raise UnsupportedScoreError(
            "score only works with an Ollama judge on this computer for now. "
            "Set judge to provider: ollama with a localhost host."
        )


def _verdict(sample: ExportedSample, answer: str, client: ModelClient) -> AnswerVerdict:
    version = RUBRIC_VERSIONS[sample.sample_type]
    prompt = fill(
        version,
        chunk=sample.chunk_text,
        question=sample.question,
        gold_answer=sample.answer,
        pipeline_answer=answer,
    )
    reply = client.generate(prompt, AnswerReply)
    if isinstance(reply, InvalidOutput):
        raise BackendError(
            f"The judge's reply for sample {sample.id} was not valid twice. "
            "Run score again, or use a different judge model."
        )
    return AnswerVerdict(
        **reply.model_dump(),
        id=sample.id,
        sample_type=sample.sample_type,
        pipeline_answer=answer,
        judge_model=client.model,
        rubric_version=version,
    )


def score(
    benchmark: Path,
    answers: Path,
    config: Path,
    client: ModelClient,
    *,
    out: Path | None = None,
) -> ScoreResult:
    """Write `verdicts.jsonl` for every answer. Like `groundset.run`, it does not ask first."""
    loaded = load_config(config)
    samples = read_jsonl(benchmark, ExportedSample)
    _refuse_unsupported(samples, bool(gated_models([("judge", loaded.judge)])))
    answers_by_id = {a.id: a for a in read_jsonl(answers, PipelineAnswer)}
    client = client.with_budget(CallBudget(loaded.max_calls))
    verdicts = [_verdict(s, answers_by_id[s.id].answer, client) for s in samples]
    out_dir = out or answers.parent / f"{answers.stem}.score"
    write_jsonl(out_dir / "verdicts.jsonl", verdicts)
    correct = sum(v.verdict == "correct" for v in verdicts)
    return ScoreResult(judge_model=client.model, correct=correct, total=len(verdicts))
