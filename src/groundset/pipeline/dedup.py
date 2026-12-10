import os
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
from fastembed import TextEmbedding

from groundset.pipeline.records import RejectedSample, Sample
from groundset.pipeline.seeds import Seed


def _cache_dir() -> Path:
    """The user's own cache: fastembed defaults to the temp folder, which others can write to."""
    xdg = Path(os.environ.get("XDG_CACHE_HOME", ""))
    base = xdg if xdg.is_absolute() else Path.home() / ".cache"
    return base / "groundset"


@cache
def _embedder(model_name: str) -> TextEmbedding:
    return TextEmbedding(model_name, cache_dir=str(_cache_dir()))


def dedup(
    samples: list[Sample], threshold: float, embedding_model: str, seeds: list[Seed]
) -> tuple[list[Sample], list[RejectedSample]]:
    """Keep the first of each group of similar questions, compared within one sample type.

    Seed questions come first, so a sample that duplicates a seed is always the one dropped.
    """
    if not samples:
        return [], []
    questions = [seed.question for seed in seeds] + [s.question for s in samples]
    ids = [seed.id for seed in seeds] + [s.id for s in samples]
    types = [seed.sample_type for seed in seeds] + [s.sample_type for s in samples]
    vectors = np.array(list(_embedder(embedding_model).embed(questions)), dtype=float)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    kept_by_type: dict[str, list[int]] = defaultdict(list)
    for index in range(len(seeds)):
        kept_by_type[types[index]].append(index)
    kept: list[Sample] = []
    rejected: list[RejectedSample] = []
    for index, sample in enumerate(samples, start=len(seeds)):
        earlier = kept_by_type[types[index]]
        if earlier:
            similarity = vectors[earlier] @ vectors[index]
            best = int(np.argmax(similarity))
            if similarity[best] >= threshold:
                rejected.append(
                    RejectedSample(
                        stage="dedup",
                        reason="duplicate",
                        chunk_id=sample.chunk_id,
                        sample_id=sample.id,
                        duplicate_of=ids[earlier[best]],
                    )
                )
                continue
        earlier.append(index)
        kept.append(sample)
    return kept, rejected
