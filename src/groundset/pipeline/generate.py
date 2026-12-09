import math
from collections.abc import Callable
from importlib import resources

from pydantic import BaseModel

from groundset.config import Config, GeneratedType
from groundset.models.client import InvalidOutput, ModelClient
from groundset.pipeline.records import Chunk, ProgressUnit, RejectedSample, Sample
from groundset.pipeline.seeds import Seed

PROMPT_VERSIONS: dict[GeneratedType, str] = {
    "factual": "factual.v1",
    "reasoning": "reasoning.v1",
    "false_premise": "false_premise.v1",
    "unanswerable": "unanswerable.v1",
}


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


def plan(config: Config, chunk_count: int) -> dict[GeneratedType, list[int]]:
    """How many samples of each type to ask each chunk for.

    Each type gets a little more than its share of the target. The samples of all types
    are interleaved in proportion and laid evenly over the chunks, so a small target
    asks only some chunks, and different types land on different text.
    """
    wanted = {
        sample_type: math.ceil(config.target_samples * share * config.overgenerate)
        for sample_type, share in config.type_mix.items()
    }
    order = sorted(
        ((j + 0.5) / count, sample_type)
        for sample_type, count in wanted.items()
        for j in range(count)
    )
    counts = {sample_type: [0] * chunk_count for sample_type in wanted}
    for k, (_, sample_type) in enumerate(order):
        counts[sample_type][k * chunk_count // len(order)] += 1
    return counts


def _generate_unit(
    chunk: Chunk,
    sample_type: GeneratedType,
    count: int,
    client: ModelClient,
    seeds: list[Seed],
) -> ProgressUnit:
    key = f"{chunk.id}|{sample_type}"
    result = client.generate(_prompt(sample_type, chunk, count, seeds), _Reply)
    if isinstance(result, InvalidOutput):
        rejection = RejectedSample(
            stage="generate",
            reason=InvalidOutput.reason,
            chunk_id=chunk.id,
            sample_type=sample_type,
            raw_text=result.raw_text,
        )
        return ProgressUnit(key=key, rejected=[rejection])
    if not result.samples:
        rejection = RejectedSample(
            stage="generate", reason="no_samples", chunk_id=chunk.id, sample_type=sample_type
        )
        return ProgressUnit(key=key, rejected=[rejection])
    samples = [
        Sample(
            id=f"{chunk.id}-{sample_type}-{index}",
            question=draft.question,
            answer=draft.answer,
            sample_type=sample_type,
            chunk_id=chunk.id,
            generator_model=client.model,
            prompt_version=_prompt_version(sample_type, seeds),
        )
        for index, draft in enumerate(result.samples[:count])
    ]
    return ProgressUnit(key=key, samples=samples)


def generate_samples(
    chunks: list[Chunk],
    client: ModelClient,
    config: Config,
    seeds: list[Seed],
    done: dict[str, ProgressUnit],
    on_unit: Callable[[ProgressUnit], None],
) -> tuple[list[Sample], list[RejectedSample]]:
    """Generate what the plan asks of each chunk; reuse units in `done`, report new ones."""
    samples: list[Sample] = []
    rejected: list[RejectedSample] = []
    counts = plan(config, len(chunks))
    for position, chunk in enumerate(chunks):
        for sample_type, per_chunk in counts.items():
            count = per_chunk[position]
            if count == 0:
                continue
            key = f"{chunk.id}|{sample_type}"
            if key in done:
                unit = done[key]
            else:
                unit = _generate_unit(chunk, sample_type, count, client, seeds)
                on_unit(unit)
            samples.extend(unit.samples)
            rejected.extend(unit.rejected)
    return samples, rejected
