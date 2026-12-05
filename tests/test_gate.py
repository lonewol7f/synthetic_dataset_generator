from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from groundset.cli import app
from tests.models.fake_server import serve

DOCS = Path(__file__).parent / "fixtures" / "docs"

OPENAI_CONFIG = """
generator: {provider: openai, model: big, host: "http://127.0.0.1:1/v1"}
judge: {provider: ollama, model: small, host: "http://127.0.0.1:1"}
target_samples: 4
overgenerate: 1
"""
OLLAMA_CONFIG = """
generator: {provider: ollama, model: big, host: "http://127.0.0.1:1"}
judge: {provider: ollama, model: small, host: "http://127.0.0.1:1"}
"""


def invoke(tmp_path: Path, config_text: str, *extra: str, user_input: str | None = None) -> Result:
    config = tmp_path / "config.yaml"
    config.write_text(config_text)
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "tea.md").write_text((DOCS / "tea.md").read_text())
    args = ["run", str(docs), "--config", str(config), "--run-dir", str(tmp_path / "run"), *extra]
    return CliRunner().invoke(app, args, input=user_input)


def test_a_non_ollama_run_prints_the_estimate_and_host_and_stops_without_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = invoke(tmp_path, OPENAI_CONFIG, user_input="n\n")

    assert result.exit_code != 0
    assert "5 model calls" in result.output
    assert "127.0.0.1:1/v1" in result.output
    assert not (tmp_path / "run" / "generated.jsonl").exists()


def test_yes_skips_the_confirmation_and_the_run_goes_on_to_call_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    result = invoke(tmp_path, OPENAI_CONFIG, "--yes")

    assert "5 model calls" in result.output
    assert "OPENAI_API_KEY" in result.output  # the first call was attempted and failed on the key


def test_an_ollama_only_run_skips_the_gate(tmp_path: Path) -> None:
    result = invoke(tmp_path, OLLAMA_CONFIG)

    assert "model calls" not in result.output
    assert "ollama serve" in result.output  # went straight to the first call


def test_reaching_max_calls_from_the_cli_is_a_clear_error_not_a_traceback(
    tmp_path: Path,
) -> None:
    reply = '{"samples": [{"question": "Q?", "answer": "A"}]}'
    with serve({"message": {"role": "assistant", "content": reply}}) as server:
        host = f"http://127.0.0.1:{server.server_port}"
        config = (
            f"generator: {{provider: ollama, model: g, host: '{host}'}}\n"
            f"judge: {{provider: ollama, model: j, host: '{host}'}}\n"
            "max_calls: 1\n"
        )

        result = invoke(tmp_path, config)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "max_calls" in result.output
    assert (tmp_path / "run" / "generated.jsonl").exists()
