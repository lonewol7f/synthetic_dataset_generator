import json
import os
from pathlib import Path

import pytest

from groundset.config import Config, ModelConfig
from groundset.models.client import ModelClient
from groundset.models.stub import StubBackend
from groundset.pipeline.runner import run

FIXTURES = Path(__file__).parent.parent / "fixtures" / "docs"

LONG_AGO = 1_000_000_000 * 10**9  # a file date older than anything a run writes
DAMAGE = [b"", b'{"finished": tr', b"\xff\xfe\x00 not text", b'{"finished": true}', b"[]"]


def newer(path: Path) -> None:
    """Give the file a date later than it has, without changing its contents."""
    later = path.stat().st_mtime_ns + 10_000_000_000
    os.utime(path, ns=(later, later))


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
    """Records split on newlines only: `splitlines` would split at a raw U+2028 in a string."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]


QUESTIONS = ["How long to boil?", "What happens when lifted?", "How often to descale?"]


@pytest.fixture
def finished(kettle: Path, tmp_path: Path) -> Path:
    """A finished run with three chunks and three different samples in every file."""
    run_dir = tmp_path / "run-1"
    run(
        make_config(),
        [kettle],
        ModelClient(StubBackend(GENERATION_REPLIES)),
        run_dir,
        judge_client=ModelClient(StubBackend([judge_reply()] * 3)),
    )
    return run_dir


def reply(question: str, answer: str) -> str:
    return json.dumps({"samples": [{"question": question, "answer": answer}]})


GENERATION_REPLIES = [reply(q, f"Answer {i}") for i, q in enumerate(QUESTIONS)]


def judge_reply(faithfulness: int = 5, clarity: int = 5, answer_correctness: int = 5) -> str:
    return verdict_reply(
        faithfulness=faithfulness, clarity=clarity, answer_correctness=answer_correctness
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


def verdict_reply(**scores: int) -> str:
    """A judge reply with the named criteria, each scored with a one-line rationale."""
    return json.dumps(
        {name: {"score": score, "rationale": f"scored {score}"} for name, score in scores.items()}
    )
