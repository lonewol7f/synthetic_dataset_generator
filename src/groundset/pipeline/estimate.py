from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from groundset.config import Config
from groundset.pipeline import stages
from groundset.pipeline.gate import GatedModel, gated_models
from groundset.pipeline.generate import plan
from groundset.pipeline.records import Chunk
from groundset.pipeline.store import read_jsonl

# Rough sizes, so the estimate is an order of magnitude and not a quote.
TOKENS_PER_WORD = 1.3
PROMPT_OVERHEAD_TOKENS = 250
TOKENS_PER_SAMPLE = 60


class Estimate(BaseModel):
    calls: int
    tokens: int
    remote: list[GatedModel]


def estimate(config: Config, run_dir: Path, which: set[Literal["generate", "judge"]]) -> Estimate:
    """Model calls and tokens the given stages would use, from the chunks already written."""
    return estimate_chunks(config, read_jsonl(run_dir / stages.CHUNKS, Chunk), which)


def estimate_chunks(
    config: Config, chunks: list[Chunk], which: set[Literal["generate", "judge"]]
) -> Estimate:
    words = sum(len(chunk.text.split()) for chunk in chunks)
    calls = tokens = 0
    words_per_chunk = words / max(len(chunks), 1)
    for per_chunk in plan(config, len(chunks)).values():
        asked = [count for count in per_chunk if count]
        judged = sum(asked)
        if "generate" in which:
            calls += len(asked)
            tokens += int(words_per_chunk * len(asked) * TOKENS_PER_WORD)
            tokens += len(asked) * PROMPT_OVERHEAD_TOKENS + judged * TOKENS_PER_SAMPLE
        if "judge" in which:
            calls += judged
            tokens += judged * PROMPT_OVERHEAD_TOKENS
            tokens += int(words_per_chunk * TOKENS_PER_WORD) * judged
    used = [("generator", config.generator)] if "generate" in which else []
    used += [("judge", config.judge)] if "judge" in which else []
    return Estimate(calls=calls, tokens=tokens, remote=gated_models(used))


def estimate_scoring(config: Config, texts: Iterable[list[str]]) -> Estimate:
    """One judge call per item, each item being every text sent in that call."""
    calls = tokens = 0
    for sent in texts:
        calls += 1
        words = sum(len(text.split()) for text in sent)
        tokens += PROMPT_OVERHEAD_TOKENS + int(words * TOKENS_PER_WORD)
    return Estimate(calls=calls, tokens=tokens, remote=gated_models([("judge", config.judge)]))
