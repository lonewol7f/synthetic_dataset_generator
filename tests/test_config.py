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
