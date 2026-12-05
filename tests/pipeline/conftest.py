import json
from pathlib import Path

import pytest

from groundset.config import Config, ModelConfig
from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend

FIXTURES = Path(__file__).parent.parent / "fixtures" / "docs"


@pytest.fixture
def kettle() -> Path:
    return FIXTURES / "kettle.md"


@pytest.fixture
def tea() -> Path:
    return FIXTURES / "tea.md"


def make_config(**overrides: object) -> Config:
    base: dict[str, object] = {
        "generator": ModelConfig(provider="ollama", model="gen-model"),
        "judge": ModelConfig(provider="ollama", model="judge-model"),
    }
    return Config.model_validate(base | overrides)


def read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def reply(question: str, answer: str) -> str:
    return json.dumps({"samples": [{"question": question, "answer": answer}]})


def judge_reply(faithfulness: int = 5, clarity: int = 5, answer_correctness: int = 5) -> str:
    def criterion(score: int) -> dict[str, object]:
        return {"score": score, "rationale": f"scored {score}"}

    return json.dumps(
        {
            "faithfulness": criterion(faithfulness),
            "clarity": criterion(clarity),
            "answer_correctness": criterion(answer_correctness),
        }
    )


def passing_judge() -> ModelClient:
    return ModelClient(StubBackend([judge_reply()] * 100))


PDFS = Path(__file__).parent.parent / "fixtures" / "pdf"


@pytest.fixture
def pump_pdf() -> Path:
    return PDFS / "pump.pdf"


@pytest.fixture
def blank_page_pdf() -> Path:
    return PDFS / "blank_page.pdf"
