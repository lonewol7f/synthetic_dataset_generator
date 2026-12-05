import math
from importlib import resources

from pydantic import BaseModel

from groundset.config import Config, GeneratedType
from groundset.models.client import InvalidOutput, ModelClient
from groundset.pipeline.records import Chunk, RejectedSample, Sample
from groundset.pipeline.seeds import Seed

PROMPT_VERSIONS: dict[GeneratedType, str] = {"factual": "factual.v1", "reasoning": "reasoning.v1"}


class _GeneratedSample(BaseModel):
    question: str
    answer: str


class _Reply(BaseModel):
    samples: list[_GeneratedSample]


EXAMPLES_VERSION = "examples.v1"


def _prompt_version(sample_type: GeneratedType, seeds: list[Seed]) -> str:
    version = PROMPT_VERSIONS[sample_type]
    has_examples = any(seed.sample_type == sample_type for seed in seeds)
    return f"{version}+{EXAMPLES_VERSION}" if has_examples else version


def _prompt(sample_type: GeneratedType, chunk: Chunk, count: int, seeds: list[Seed]) -> str:
    prompts = resources.files("groundset.prompts")
    template = prompts.joinpath(f"{PROMPT_VERSIONS[sample_type]}.md").read_text()
    prompt = template.replace("{n}", str(count)).replace("{chunk}", chunk.text)
    same_type = [seed for seed in seeds if seed.sample_type == sample_type]
    if not same_type:
        return prompt
    lines = "\n".join(f"- Question: {seed.question}\n  Answer: {seed.answer}" for seed in same_type)
    examples = prompts.joinpath(f"{EXAMPLES_VERSION}.md").read_text()
    return prompt + examples.replace("{examples}", lines)


def _per_chunk(config: Config, share: float, chunk_count: int) -> int:
    """Ask for a little more than the target, spread over the chunks."""
    wanted = config.target_samples * share * config.overgenerate
    return max(1, math.ceil(wanted / chunk_count))


def generate_samples(
    chunks: list[Chunk], client: ModelClient, config: Config, seeds: list[Seed]
) -> tuple[list[Sample], list[RejectedSample]]:
    samples: list[Sample] = []
    rejected: list[RejectedSample] = []
    for chunk in chunks:
        for sample_type, share in config.type_mix.items():
            count = _per_chunk(config, share, len(chunks))
            result = client.generate(_prompt(sample_type, chunk, count, seeds), _Reply)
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
                        prompt_version=_prompt_version(sample_type, seeds),
                    )
                )
    return samples, rejected
