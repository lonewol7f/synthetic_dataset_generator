from pathlib import Path

import pytest

from groundset.config import ConfigError, load_config

VALID = """
generator:
  provider: ollama
  model: llama3.1:8b
  host: http://localhost:11434
judge:
  provider: ollama
  model: qwen2.5:14b
chunk_token_cap: 300
"""


def test_valid_yaml_loads_into_a_config(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(VALID)

    config = load_config(path)

    assert config.generator.model == "llama3.1:8b"
    assert config.judge.model == "qwen2.5:14b"
    assert config.judge.host == "http://localhost:11434"
    assert config.chunk_token_cap == 300


def test_bad_value_raises_an_error_naming_the_field(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(VALID.replace("chunk_token_cap: 300", "chunk_token_cap: -5"))

    with pytest.raises(ConfigError, match="chunk_token_cap"):
        load_config(path)


def test_missing_file_raises_an_error_naming_the_path(tmp_path: Path) -> None:
    path = tmp_path / "nope.yaml"

    with pytest.raises(ConfigError, match="nope.yaml"):
        load_config(path)


def test_an_openai_model_gets_its_own_default_host_and_key_variable(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        VALID.replace(
            "judge:\n  provider: ollama\n  model: qwen2.5:14b",
            "judge:\n  provider: openai\n  model: gpt-small",
        )
    )

    config = load_config(path)

    assert config.judge.provider == "openai"
    assert config.judge.host == "https://api.openai.com/v1"
    assert config.judge.api_key_env == "OPENAI_API_KEY"
    assert config.generator.host == "http://localhost:11434"


def test_max_calls_must_be_positive(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(VALID + "max_calls: 0\n")

    with pytest.raises(ConfigError, match="max_calls"):
        load_config(path)


def test_think_is_only_for_ollama_models(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        VALID.replace(
            "judge:\n  provider: ollama\n  model: qwen2.5:14b",
            "judge:\n  provider: openai\n  model: gpt-small\n  think: false",
        )
    )

    with pytest.raises(ConfigError, match="think"):
        load_config(path)
