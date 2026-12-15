"""Mark a pipeline's answers against a benchmark with the judge model."""

from collections import Counter
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel

from groundset.config import load_config
from groundset.models.budget import CallBudget, MaxCallsReached
from groundset.models.client import InvalidOutput, ModelClient
from groundset.pipeline.gate import gated_models
from groundset.pipeline.records import ExportedSample, SampleType
from groundset.pipeline.store import Progress, is_current, read_jsonl, write_jsonl
from groundset.prompts import fill
from groundset.scoring.inputs import PipelineAnswer, read_answers, read_benchmark

VERDICTS = "verdicts.jsonl"

RUBRIC_VERSIONS: dict[str, str] = {
    "factual": "answer_verdict_factual_reasoning.v1",
    "reasoning": "answer_verdict_factual_reasoning.v1",
    "false_premise": "answer_verdict_false_premise.v1",
    "unanswerable": "answer_verdict_unanswerable.v1",
}


class UnsupportedScoreError(Exception):
    """This version of `score` cannot use the judge model yet."""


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


def _verdict_id(verdict: AnswerVerdict) -> str:
    return verdict.id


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


def _judge_all(
    samples: list[ExportedSample],
    answers: dict[str, PipelineAnswer],
    client: ModelClient,
    progress: Progress[AnswerVerdict],
) -> list[AnswerVerdict]:
    """One verdict per sample: a saved one is reused, a new one is saved as soon as it is made."""
    verdicts = []
    for sample in samples:
        saved = progress.done.get(sample.id)
        if saved is None:
            given = answers.get(sample.id)
            saved = _verdict(sample, given.answer if given else "", client)
            progress.add(saved)
        verdicts.append(saved)
    return verdicts


def score(
    benchmark: Path,
    answers: Path,
    config: Path,
    client: ModelClient,
    *,
    out: Path | None = None,
    force: bool = False,
) -> ScoreResult:
    """Write one verdict per benchmark sample to `verdicts.jsonl`.

    Each verdict is saved as it is made, so a second call judges only the samples without one.
    A finished score makes no calls. When the benchmark, the answers or the config file is
    newer than the saved verdicts, or `force` is set, every sample is judged again.
    Like `groundset.run`, it does not ask first.
    """
    loaded = load_config(config)
    samples = read_benchmark(benchmark)
    _refuse_unsupported(bool(gated_models([("judge", loaded.judge)])))
    answers_by_id = read_answers(answers, samples)
    budget = CallBudget(loaded.max_calls)
    client = client.with_budget(budget)
    out_dir = out or answers.parent / f"{answers.stem}.score"
    inputs = (benchmark, answers, config)
    if not force and is_current(out_dir / VERDICTS, *inputs):
        verdicts = read_jsonl(out_dir / VERDICTS, AnswerVerdict)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / VERDICTS).unlink(missing_ok=True)  # old ones must not pass for finished
        progress = Progress(
            out_dir, "score", *inputs, force=force, unit=AnswerVerdict, key=_verdict_id
        )
        try:
            verdicts = _judge_all(samples, answers_by_id, client, progress)
        except MaxCallsReached as err:
            raise MaxCallsReached(
                f"Reached max_calls ({loaded.max_calls}) after {budget.used} model calls. "
                f"The verdicts made so far are saved in {progress.path}. Run the same command "
                "again to continue; the budget restarts. Raising max_calls in the config file "
                "also works, but a changed config file is newer than the saved verdicts, so "
                "every sample is judged again."
            ) from err
        write_jsonl(out_dir / VERDICTS, verdicts)
        progress.finish()
    counts: dict[SampleType, Counter[str]] = {}
    for v in verdicts:
        counts.setdefault(v.sample_type, Counter())[v.verdict] += 1
    by_type = {name: Tally(**counts[name]) for name in get_args(SampleType) if name in counts}
    # A missing answer was not judged; with no model-made verdict the current judge is named.
    judges = dict.fromkeys(v.judge_model for v in verdicts if v.verdict != "missing")
    return ScoreResult(judge_model=", ".join(judges) or client.model, by_type=by_type)
