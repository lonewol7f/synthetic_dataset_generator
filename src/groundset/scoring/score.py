"""Mark a pipeline's answers against a benchmark with the judge model."""

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Literal, get_args

from pydantic import BaseModel

from groundset.config import ModelConfig, load_config
from groundset.models.budget import CallBudget, MaxCallsReached
from groundset.models.client import InvalidOutput, ModelClient
from groundset.pipeline.estimate import Estimate, estimate_scoring
from groundset.pipeline.records import ExportedSample, SampleType
from groundset.pipeline.store import (
    Progress,
    digest_of,
    inputs_unchanged,
    mark_unfinished,
    read_jsonl,
    save_input_record,
    write_jsonl,
    write_text,
)
from groundset.prompts import fill
from groundset.scoring.failures import FAILURES, failures_markdown
from groundset.scoring.inputs import PipelineAnswer, read_answers, read_benchmark
from groundset.scoring.records import AnswerVerdict
from groundset.scoring.retrieval import found_in

VERDICTS = "verdicts.jsonl"
STAGE = "score"

RUBRIC_VERSIONS: dict[str, str] = {
    "factual": "answer_verdict_factual_reasoning.v1",
    "reasoning": "answer_verdict_factual_reasoning.v1",
    "false_premise": "answer_verdict_false_premise.v1",
    "unanswerable": "answer_verdict_unanswerable.v1",
}


class AnswerReply(BaseModel):
    """The judge's reply. The rationale comes first because models fill fields in order."""

    rationale: str
    verdict: Literal["correct", "not_correct"]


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


class Retrieval(BaseModel):
    """How often the pipeline retrieved the source text, over the lines that gave `retrieved`."""

    retrieved: int = 0
    total: int = 0
    wrong_with_source: int = 0
    wrong_without_source: int = 0

    @property
    def share(self) -> float:
        return self.retrieved / self.total if self.total else 0.0


class ScoreResult(BaseModel):
    judge_model: str
    by_type: dict[SampleType, Tally]
    retrieval: Retrieval | None = None
    failures_path: Path

    @property
    def overall(self) -> Tally:
        tallies = [tally.model_dump() for tally in self.by_type.values()]
        return Tally(**{name: sum(t[name] for t in tallies) for name in Tally.model_fields})


def _verdict_id(verdict: AnswerVerdict) -> str:
    return verdict.id


def _answer_text(answers: dict[str, PipelineAnswer], sample: ExportedSample) -> str:
    """The pipeline's answer to a sample, or "" when the answers file has no line for it."""
    given = answers.get(sample.id)
    return given.answer if given else ""


def _is_missing(answer: str) -> bool:
    return not answer.strip()


def _to_judge(
    samples: list[ExportedSample], answers: dict[str, PipelineAnswer], saved: set[str]
) -> list[list[str]]:
    """The texts of each call still to be made: none for a missing answer or a saved verdict."""
    return [
        [s.chunk_text, s.question, s.answer, _answer_text(answers, s)]
        for s in samples
        if s.id not in saved and not _is_missing(_answer_text(answers, s))
    ]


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
    if _is_missing(answer):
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
            saved = _verdict(sample, _answer_text(answers, sample), client)
            progress.add(saved)
        verdicts.append(saved)
    return verdicts


def _retrieval(
    samples: list[ExportedSample],
    answers: dict[str, PipelineAnswer],
    verdicts: list[AnswerVerdict],
    overlap: float,
) -> Retrieval | None:
    """Count over the answers lines that give `retrieved`; `None` when no line does."""
    if all(given.retrieved is None for given in answers.values()):
        return None
    verdict_by_id = {v.id: v for v in verdicts}
    figures = Retrieval()
    for sample in samples:
        given = answers.get(sample.id)
        if given is None or given.retrieved is None or sample.sample_type == "unanswerable":
            continue
        found = found_in(given.retrieved, sample.chunk_text, overlap)
        figures.total += 1
        figures.retrieved += found
        if verdict_by_id[sample.id].verdict == "not_correct":
            if found:
                figures.wrong_with_source += 1
            else:
                figures.wrong_without_source += 1
    return figures


def input_digests(benchmark_digest: str, answers_digest: str, judge: ModelConfig) -> dict[str, str]:
    """One digest per input role: the two files' bytes and the judge settings after defaults."""
    settings = judge.model_dump(include={"provider", "model", "host", "think", "temperature"})
    return {
        "benchmark": benchmark_digest,
        "answers": answers_digest,
        "judge": digest_of(json.dumps(settings, sort_keys=True).encode()),
    }


def _finished_verdicts(path: Path, samples: list[ExportedSample]) -> list[AnswerVerdict] | None:
    """The saved verdicts of a finished score, or `None` when the file is damaged.

    Damaged is: a line that can't be read, or not exactly one verdict for each sample.
    """
    try:
        verdicts = read_jsonl(path, AnswerVerdict)
    except (OSError, ValueError):  # not UTF-8, or a line that isn't a verdict
        return None
    wanted = Counter(sample.id for sample in samples)
    return verdicts if Counter(v.id for v in verdicts) == wanted else None


def score(
    benchmark: Path,
    answers: Path,
    config: Path,
    client: ModelClient,
    *,
    out: Path | None = None,
    force: bool = False,
    before_model_calls: Callable[[Estimate], None] = lambda plan: None,
) -> ScoreResult:
    """Write one verdict per benchmark sample to `verdicts.jsonl`.

    `failures.md` lists the wrong and missing answers; it is rewritten on every call and
    removed with the old verdicts, so an old one never stands for a current score.
    Each verdict is saved as it is made, so a second call judges only the samples without one.
    A finished score makes no calls. When the contents of the benchmark or the answers file, or
    the judge's settings, differ from those the verdicts were made from, or `force` is set,
    every sample is judged again; file dates do not count. The saved progress of an interrupted
    score is kept on the same rule, so one result never mixes verdicts on two answers files.
    `before_model_calls` gets the estimate for the samples to be judged, after both inputs are
    checked and before anything is deleted or any model is called; it is skipped when there is
    nothing to judge. Like `groundset.run`, `score` itself does not ask first.
    """
    loaded = load_config(config)
    samples, benchmark_digest = read_benchmark(benchmark)
    answers_by_id, answers_digest = read_answers(answers, samples)
    budget = CallBudget(loaded.max_calls)
    client = client.with_budget(budget)
    out_dir = out or answers.parent / f"{answers.stem}.score"
    digests = input_digests(benchmark_digest, answers_digest, loaded.judge)
    finished = None
    if not force and (out_dir / VERDICTS).exists() and inputs_unchanged(out_dir, STAGE, digests):
        finished = _finished_verdicts(out_dir / VERDICTS, samples)
    if finished is not None:
        verdicts = finished
    else:
        saved = Progress.saved(
            out_dir, STAGE, digests=digests, force=force, unit=AnswerVerdict, key=_verdict_id
        )
        plan = estimate_scoring(loaded, _to_judge(samples, answers_by_id, set(saved)))
        if plan.calls:
            before_model_calls(plan)
        out_dir.mkdir(parents=True, exist_ok=True)
        mark_unfinished(out_dir, STAGE)  # a stop from here on must not pass for finished
        (out_dir / VERDICTS).unlink(missing_ok=True)
        (out_dir / FAILURES).unlink(missing_ok=True)
        progress = Progress(
            out_dir, STAGE, digests=digests, force=force, unit=AnswerVerdict, key=_verdict_id
        )
        try:
            verdicts = _judge_all(samples, answers_by_id, client, progress)
        except MaxCallsReached as err:
            again = (
                "Run the command again without --force to continue"
                if force
                else "Run the same command again to continue"
            )
            raise MaxCallsReached(
                f"Reached max_calls ({loaded.max_calls}) after {budget.used} model calls. "
                f"The verdicts made so far are saved in {progress.path}. {again}; the budget "
                "restarts. The saved verdicts are also kept when max_calls is raised in the "
                "config file."
            ) from err
        write_jsonl(out_dir / VERDICTS, verdicts)
        progress.finish()
        save_input_record(out_dir, STAGE, digests)
    write_text(out_dir / FAILURES, failures_markdown(samples, verdicts))  # a finished score too
    counts: dict[SampleType, Counter[str]] = {}
    for v in verdicts:
        counts.setdefault(v.sample_type, Counter())[v.verdict] += 1
    by_type = {name: Tally(**counts[name]) for name in get_args(SampleType) if name in counts}
    # A missing answer was not judged; with no model-made verdict the current judge is named.
    judges = dict.fromkeys(v.judge_model for v in verdicts if v.verdict != "missing")
    return ScoreResult(
        judge_model=", ".join(judges) or client.model,
        by_type=by_type,
        retrieval=_retrieval(samples, answers_by_id, verdicts, loaded.retrieval_overlap),
        failures_path=out_dir / FAILURES,
    )
