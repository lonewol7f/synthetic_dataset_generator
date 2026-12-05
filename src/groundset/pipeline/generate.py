from importlib import resources

from pydantic import BaseModel

from groundset.config import Config
from groundset.models.client import InvalidOutput, ModelClient
from groundset.pipeline.records import Chunk, RejectedSample, Sample

FACTUAL_PROMPT_VERSION = "factual.v1"


class _GeneratedSample(BaseModel):
    question: str
    answer: str


class _Reply(BaseModel):
    samples: list[_GeneratedSample]


def _prompt(chunk: Chunk, count: int) -> str:
    template = (
        resources.files("groundset.prompts").joinpath(f"{FACTUAL_PROMPT_VERSION}.md").read_text()
    )
    return template.replace("{n}", str(count)).replace("{chunk}", chunk.text)


def generate_factual(
    chunks: list[Chunk], client: ModelClient, config: Config
) -> tuple[list[Sample], list[RejectedSample]]:
    samples: list[Sample] = []
    rejected: list[RejectedSample] = []
    for chunk in chunks:
        result = client.generate(_prompt(chunk, config.samples_per_chunk), _Reply)
        if isinstance(result, InvalidOutput):
            rejected.append(
                RejectedSample(
                    stage="generate",
                    reason=InvalidOutput.reason,
                    chunk_id=chunk.id,
                    raw_text=result.raw_text,
                )
            )
            continue
        if not result.samples:
            rejected.append(
                RejectedSample(stage="generate", reason="no_samples", chunk_id=chunk.id)
            )
            continue
        for index, draft in enumerate(result.samples):
            samples.append(
                Sample(
                    id=f"{chunk.id}-factual-{index}",
                    question=draft.question,
                    answer=draft.answer,
                    sample_type="factual",
                    chunk_id=chunk.id,
                    generator_model=client.model,
                    prompt_version=FACTUAL_PROMPT_VERSION,
                )
            )
    return samples, rejected
