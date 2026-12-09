import json
from pathlib import Path


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def label_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "sample_id": "kettle-000-factual-0",
        "sample_type": "factual",
        "source_document": "kettle.md",
        "chunk_text": "The kettle boils water in two minutes.",
        "question": "How long does it take?",
        "answer": "Two minutes",
        "label": "good",
        "note": "",
    }
    return row | overrides


def write_slice(path: Path, questions: list[dict[str, object]]) -> Path:
    data = {
        "version": "v2.0",
        "data": [{"title": "T", "paragraphs": [{"context": "Ctx.", "qas": questions}]}],
    }
    path.write_text(json.dumps(data))
    return path


def answerable(qid: str, question: str, answer: str) -> dict[str, object]:
    return {
        "id": qid,
        "question": question,
        "answers": [{"text": answer, "answer_start": 0}],
        "is_impossible": False,
    }


def impossible(qid: str, question: str) -> dict[str, object]:
    return {
        "id": qid,
        "question": question,
        "answers": [],
        "plausible_answers": [{"text": "x", "answer_start": 0}],
        "is_impossible": True,
    }
