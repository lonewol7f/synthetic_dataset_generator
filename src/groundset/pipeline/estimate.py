from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from groundset.config import Config, ModelConfig
from groundset.pipeline import stages
from groundset.pipeline.generate import per_chunk
from groundset.pipeline.records import Chunk
from groundset.pipeline.store import read_jsonl

# Rough sizes, so the estimate is an order of magnitude and not a quote.
TOKENS_PER_WORD = 1.3
PROMPT_OVERHEAD_TOKENS = 250
TOKENS_PER_SAMPLE = 60


class Estimate(BaseModel):
    calls: int
    tokens: int
    remote: list[tuple[str, ModelConfig]]  # (role, model) for every non-Ollama model in use


def estimate(config: Config, run_dir: Path, which: set[Literal["generate", "judge"]]) -> Estimate:
    """Model calls and tokens the given stages would use, from the chunks already written."""
    chunks = read_jsonl(run_dir / stages.CHUNKS, Chunk)
    words = sum(len(chunk.text.split()) for chunk in chunks)
    calls = tokens = 0
    for share in config.type_mix.values():
        count = per_chunk(config, share, len(chunks))
        if "generate" in which:
            calls += len(chunks)
            tokens += int(words * TOKENS_PER_WORD)
            tokens += len(chunks) * (PROMPT_OVERHEAD_TOKENS + count * TOKENS_PER_SAMPLE)
        if "judge" in which:
            judged = count * len(chunks)
            calls += judged
            tokens += judged * PROMPT_OVERHEAD_TOKENS
            tokens += int(words / max(len(chunks), 1) * TOKENS_PER_WORD) * judged
    used = [("generator", config.generator)] if "generate" in which else []
    used += [("judge", config.judge)] if "judge" in which else []
    return Estimate(
        calls=calls, tokens=tokens, remote=[(r, m) for r, m in used if m.provider != "ollama"]
    )
