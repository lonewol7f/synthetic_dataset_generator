from collections.abc import Callable
from importlib import resources

from pydantic import BaseModel, Field, create_model

from groundset.config import CRITERIA_BY_TYPE, Config
from groundset.models.client import InvalidOutput, ModelClient
from groundset.pipeline.records import (
    Chunk,
    CriterionScore,
    JudgedSample,
    ProgressUnit,
    RejectedSample,
    Sample,
)

RUBRIC_VERSIONS: dict[str, str] = {
    "factual": "judge_factual.v1",
    "reasoning": "judge_reasoning.v1",
    "false_premise": "judge_false_premise.v1",
    "unanswerable": "judge_unanswerable.v2",
}


# These rubrics need the judge to look before it scores. Models fill the reply in field order, so
# the rationale comes first in their reply shape.
RATIONALE_FIRST = {"unanswerable"}


class _ReasonedScore(BaseModel):
    rationale: str
    score: int = Field(ge=1, le=5)


def _verdict_model(sample_type: str) -> type[BaseModel]:
    """The reply shape for a type: one scored criterion per name in its rubric."""
    shape = _ReasonedScore if sample_type in RATIONALE_FIRST else CriterionScore
    fields: dict[str, tuple[type[BaseModel], object]] = {
        name: (shape, ...) for name in CRITERIA_BY_TYPE[sample_type]
    }
    return create_model(f"Verdict_{sample_type}", **fields)  # type: ignore[call-overload,no-any-return]


def _prompt(sample: Sample, chunk: Chunk) -> str:
    template = resources.files("groundset.prompts").joinpath(
        f"{RUBRIC_VERSIONS[sample.sample_type]}.md"
    )
    return (
        template.read_text()
        .replace("{chunk}", chunk.text)
        .replace("{question}", sample.question)
        .replace("{answer}", sample.answer)
    )


def _judge_unit(sample: Sample, chunk: Chunk, client: ModelClient, config: Config) -> ProgressUnit:
    result = client.generate(_prompt(sample, chunk), _verdict_model(sample.sample_type))
    if isinstance(result, InvalidOutput):
        invalid = RejectedSample(
            stage="judge",
            reason=InvalidOutput.reason,
            chunk_id=sample.chunk_id,
            sample_type=sample.sample_type,
            sample_id=sample.id,
            raw_text=result.raw_text,
        )
        return ProgressUnit(key=sample.id, rejected=[invalid])
    scores = result.model_dump()
    failed = [name for name in scores if scores[name]["score"] < config.min_score(name)]
    if failed:
        below = RejectedSample(
            stage="judge",
            reason="below_threshold",
            chunk_id=sample.chunk_id,
            sample_type=sample.sample_type,
            sample_id=sample.id,
            failed_criteria=failed,
            scores=scores,
        )
        return ProgressUnit(key=sample.id, rejected=[below])
    judged = JudgedSample(
        **sample.model_dump(),
        scores=scores,
        judge_model=client.model,
        rubric_version=RUBRIC_VERSIONS[sample.sample_type],
    )
    return ProgressUnit(key=sample.id, judged=[judged])


def judge_samples(
    samples: list[Sample],
    chunks: list[Chunk],
    client: ModelClient,
    config: Config,
    done: dict[str, ProgressUnit],
    on_unit: Callable[[ProgressUnit], None],
) -> tuple[list[JudgedSample], list[RejectedSample]]:
    """Judge every sample. Units in `done` are reused, new ones go to `on_unit`."""
    by_id = {chunk.id: chunk for chunk in chunks}
    judged: list[JudgedSample] = []
    rejected: list[RejectedSample] = []
    for sample in samples:
        if sample.id in done:
            unit = done[sample.id]
        else:
            unit = _judge_unit(sample, by_id[sample.chunk_id], client, config)
            on_unit(unit)
        judged.extend(unit.judged)
        rejected.extend(unit.rejected)
    return judged, rejected
