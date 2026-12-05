from pathlib import Path

import pytest

from groundset.config import Config, ModelConfig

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
