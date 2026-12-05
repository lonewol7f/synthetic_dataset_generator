import math
from importlib import resources

from pydantic import BaseModel

from groundset.config import Config, GeneratedType
from groundset.models.client import InvalidOutput, ModelClient
from groundset.pipeline.records import Chunk, RejectedSample, Sample

PROMPT_VERSIONS: dict[GeneratedType, str] = {"factual": "factual.v1", "reasoning": "reasoning.v1"}


class _GeneratedSample(BaseModel):
    question: str
    answer: str


class _Reply(BaseModel):
    samples: list[_GeneratedSample]


def _prompt(sample_type: GeneratedType, chunk: Chunk, count: int) -> str:
    version = PROMPT_VERSIONS[sample_type]
    template = resources.files("groundset.prompts").joinpath(f"{version}.md").read_text()
    return template.replace("{n}", str(count)).replace("{chunk}", chunk.text)


def _per_chunk(config: Config, share: float, chunk_count: int) -> int:
    """Ask for a little more than the target, spread over the chunks."""
    wanted = config.target_samples * share * config.overgenerate
    return max(1, math.ceil(wanted / chunk_count))


def generate_samples(
    chunks: list[Chunk], client: ModelClient, config: Config
) -> tuple[list[Sample], list[RejectedSample]]:
    samples: list[Sample] = []
    rejected: list[RejectedSample] = []
    for chunk in chunks:
        for sample_type, share in config.type_mix.items():
            count = _per_chunk(config, share, len(chunks))
            result = client.generate(_prompt(sample_type, chunk, count), _Reply)
            if isinstance(result, InvalidOutput):
                rejected.append(
                    RejectedSample(
                        stage="generate",
                        reason=InvalidOutput.reason,
                        chunk_id=chunk.id,
                        sample_type=sample_type,
                        raw_text=result.raw_text,
                    )
                )
                continue
            if not result.samples:
                rejected.append(
                    RejectedSample(
                        stage="generate",
                        reason="no_samples",
                        chunk_id=chunk.id,
                        sample_type=sample_type,
                    )
                )
                continue
            for index, draft in enumerate(result.samples):
                samples.append(
                    Sample(
                        id=f"{chunk.id}-{sample_type}-{index}",
                        question=draft.question,
                        answer=draft.answer,
                        sample_type=sample_type,
                        chunk_id=chunk.id,
                        generator_model=client.model,
                        prompt_version=PROMPT_VERSIONS[sample_type],
                    )
                )
    return samples, rejected
