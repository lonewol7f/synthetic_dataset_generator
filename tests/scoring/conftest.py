import json
from pathlib import Path

from groundset.pipeline.records import ExportedSample
from groundset.pipeline.store import write_jsonl

CONFIG = "generator: {provider: ollama, model: gen}\njudge: {provider: ollama, model: judge}\n"


def sample(index: int, sample_type: str = "factual") -> ExportedSample:
    meta = dict.fromkeys(
        ("generator_model", "judge_model", "prompt_version", "rubric_version"), "x"
    )
    return ExportedSample.model_validate(
        {
            "id": f"s{index}",
            "question": f"Question {index}?",
            "answer": f"Gold {index}",
            "sample_type": sample_type,
            "chunk_text": f"Chunk text {index}.",
            "chunk_id": f"c{index}",
            "source_document": "doc.md",
            "meta": meta | {"scores": {}},
        }
    )


def verdict(correct: bool) -> str:
    return json.dumps({"rationale": "because", "verdict": "correct" if correct else "not_correct"})


def saved_verdicts(tmp_path: Path) -> list[dict[str, object]]:
    """The records `score` saved beside the answers file in `tmp_path`."""
    path = tmp_path / "answers.score" / "verdicts.jsonl"
    return [json.loads(line) for line in path.read_text().split("\n") if line]


def write_inputs(
    tmp_path: Path, samples: list[ExportedSample], config: str = CONFIG
) -> tuple[Path, Path, Path]:
    benchmark, answers, path = (
        tmp_path / n for n in ("benchmark.jsonl", "answers.jsonl", "c.yaml")
    )
    write_jsonl(benchmark, samples)
    lines = (
        json.dumps({"id": s.id, "question": s.question, "answer": f"Pipeline {s.id}"})
        for s in samples
    )
    answers.write_text("\n".join(lines) + "\n")
    path.write_text(config)
    return benchmark, answers, path
