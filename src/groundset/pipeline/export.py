from collections.abc import Sequence

from groundset.pipeline.records import Chunk, ExportedSample, Sample


def to_exported(samples: Sequence[Sample], chunks: Sequence[Chunk]) -> list[ExportedSample]:
    by_id = {chunk.id: chunk for chunk in chunks}
    return [
        ExportedSample(
            id=sample.id,
            question=sample.question,
            answer=sample.answer,
            sample_type=sample.sample_type,
            chunk_text=by_id[sample.chunk_id].text,
            chunk_id=sample.chunk_id,
            source_document=by_id[sample.chunk_id].source_document,
            meta={
                "generator_model": sample.generator_model,
                "prompt_version": sample.prompt_version,
            },
        )
        for sample in samples
    ]
