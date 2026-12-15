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


def test_retrieval_overlap_defaults_to_half_so_a_config_without_it_still_loads(
    tmp_path: Path,
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(VALID)
    assert load_config(path).retrieval_overlap == 0.5


@pytest.mark.parametrize("value", ["0", "1.5"])
def test_retrieval_overlap_must_be_above_0_and_at_most_1(tmp_path: Path, value: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(VALID + f"retrieval_overlap: {value}\n")

    with pytest.raises(ConfigError, match="retrieval_overlap"):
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


def with_generator_host(tmp_path: Path, host: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(VALID.replace("host: http://localhost:11434", f'host: "{host}"'))
    return path


@pytest.mark.parametrize(
    "host",
    [
        "http://api.example.com/v1",
        "http://127.0.0.1@api.example.com/v1",
        "file:///tmp/x",
        "file://localhost/tmp/x",
        "ftp://localhost/x",
        "localhost:11434",
        "https://[bad",
    ],
)
def test_a_host_that_would_send_text_unencrypted_or_not_over_http_is_refused(
    tmp_path: Path, host: str
) -> None:
    with pytest.raises(ConfigError, match=r"(?s)generator\.host.*use https://"):
        load_config(with_generator_host(tmp_path, host))


@pytest.mark.parametrize(
    "host",
    [
        "http://localhost:8000/v1",
        "http://127.0.0.1:11434",
        "http://[::1]:11434",
        "https://api.example.com/v1",
        "HTTPS://api.example.com/v1",
    ],
)
def test_https_anywhere_and_http_on_this_computer_load(tmp_path: Path, host: str) -> None:
    assert load_config(with_generator_host(tmp_path, host)).generator.host == host
