from importlib import resources

from pydantic import BaseModel

from groundset.config import JudgeThresholds
from groundset.models.client import InvalidOutput, ModelClient
from groundset.pipeline.records import Chunk, CriterionScore, JudgedSample, RejectedSample, Sample

FACTUAL_RUBRIC_VERSION = "judge_factual.v1"


class _Verdict(BaseModel):
    faithfulness: CriterionScore
    clarity: CriterionScore
    answer_correctness: CriterionScore


def _prompt(sample: Sample, chunk: Chunk) -> str:
    template = resources.files("groundset.prompts").joinpath(f"{FACTUAL_RUBRIC_VERSION}.md")
    return (
        template.read_text()
        .replace("{chunk}", chunk.text)
        .replace("{question}", sample.question)
        .replace("{answer}", sample.answer)
    )


def judge_factual(
    samples: list[Sample], chunks: list[Chunk], client: ModelClient, thresholds: JudgeThresholds
) -> tuple[list[JudgedSample], list[RejectedSample]]:
    by_id = {chunk.id: chunk for chunk in chunks}
    judged: list[JudgedSample] = []
    rejected: list[RejectedSample] = []
    for sample in samples:
        result = client.generate(_prompt(sample, by_id[sample.chunk_id]), _Verdict)
        if isinstance(result, InvalidOutput):
            rejected.append(
                RejectedSample(
                    stage="judge",
                    reason=InvalidOutput.reason,
                    chunk_id=sample.chunk_id,
                    sample_id=sample.id,
                    raw_text=result.raw_text,
                )
            )
            continue
        scores = result.model_dump()
        failed = [
            name
            for name, minimum in thresholds.model_dump().items()
            if scores[name]["score"] < minimum
        ]
        if failed:
            rejected.append(
                RejectedSample(
                    stage="judge",
                    reason="below_threshold",
                    chunk_id=sample.chunk_id,
                    sample_id=sample.id,
                    failed_criteria=failed,
                    scores=scores,
                )
            )
            continue
        judged.append(
            JudgedSample(
                **sample.model_dump(),
                scores=scores,
                judge_model=client.model,
                rubric_version=FACTUAL_RUBRIC_VERSION,
            )
        )
    return judged, rejected
