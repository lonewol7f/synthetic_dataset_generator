from collections import defaultdict
from functools import cache

import numpy as np
from fastembed import TextEmbedding

from groundset.pipeline.records import RejectedSample, Sample


@cache
def _embedder(model_name: str) -> TextEmbedding:
    return TextEmbedding(model_name)


def dedup(
    samples: list[Sample], threshold: float, embedding_model: str
) -> tuple[list[Sample], list[RejectedSample]]:
    """Keep the first of each group of similar questions, compared within one sample type."""
    if not samples:
        return [], []
    vectors = np.array(
        list(_embedder(embedding_model).embed([s.question for s in samples])), dtype=float
    )
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    kept_by_type: dict[str, list[int]] = defaultdict(list)
    kept: list[Sample] = []
    rejected: list[RejectedSample] = []
    for index, sample in enumerate(samples):
        earlier = kept_by_type[sample.sample_type]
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
                        duplicate_of=samples[earlier[best]].id,
                    )
                )
                continue
        earlier.append(index)
        kept.append(sample)
    return kept, rejected
