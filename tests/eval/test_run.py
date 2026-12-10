import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from groundset.eval.cli import app
from tests.eval.conftest import label_row, write_jsonl, write_slice
from tests.models.fake_server import serve
from tests.pipeline.conftest import judge_reply

CONFIG = """
generator: {{provider: ollama, model: gen, host: "{host}"}}
judge: {{provider: {provider}, model: small, host: "{host}"}}
max_calls: {max_calls}
"""


def eval_dir(tmp_path: Path) -> Path:
    data = tmp_path / "eval"
    data.mkdir()
    write_jsonl(data / "labels-v1.jsonl", [label_row(), label_row(sample_id="b", label="bad")])
    write_jsonl(data / "labels-rejects-v1.jsonl", [label_row(sample_id="r", label="good")])
    write_slice(data / "squad-slice-v1.json", [])
    return data


def invoke(
    tmp_path: Path,
    host: str,
    *args: str,
    provider: str = "ollama",
    answer: str = "",
    max_calls: int = 100,
) -> str:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG.format(host=host, provider=provider, max_calls=max_calls))
    data = eval_dir(tmp_path)
    result = CliRunner().invoke(
        app,
        ["--config", str(config), "--data", str(data), "--squad-limit", "0", *args],
        input=answer,
    )
    return result.output + f"\nexit={result.exit_code}"


def test_reports_agreement_per_type_and_overall_for_each_label_set(tmp_path: Path) -> None:
    with serve({"message": {"content": judge_reply()}}) as server:
        output = invoke(tmp_path, f"http://127.0.0.1:{server.server_port}")

    assert "Blind labels (labels-v1.jsonl)" in output
    assert "Judge rejections (labels-rejects-v1.jsonl, not blind)" in output
    blind = output.split("Judge rejections")[0]
    assert "factual" in blind and "1/2" in blind
    assert "overall" in blind
    assert "accepted bad: 1" in blind
    assert output.endswith("exit=0")


def test_a_remote_judge_shows_the_host_and_makes_no_calls_without_consent(tmp_path: Path) -> None:
    with serve({"choices": []}) as server:
        host = f"http://127.0.0.1:{server.server_port}"
        output = invoke(tmp_path, host, provider="openai", answer="n\n")
        calls = len(server.requests)

    assert host in output
    assert "No model calls were made." in output
    assert "exit=1" in output
    assert calls == 0


def test_the_report_names_the_judge_model_so_runs_can_be_compared(tmp_path: Path) -> None:
    with serve({"message": {"content": json.dumps({})}}) as server:
        output = invoke(tmp_path, f"http://127.0.0.1:{server.server_port}")

    assert "Judge: small" in output


def test_a_remote_judge_gate_shows_an_estimate_of_calls_and_tokens(tmp_path: Path) -> None:
    with serve({"choices": []}) as server:
        host = f"http://127.0.0.1:{server.server_port}"
        output = invoke(tmp_path, host, provider="openai", answer="n\n")

    assert "about 3 judge calls" in output
    assert "tokens" in output


def test_max_calls_stops_the_eval_with_a_message(tmp_path: Path) -> None:
    with serve({"message": {"content": judge_reply()}}) as server:
        output = invoke(tmp_path, f"http://127.0.0.1:{server.server_port}", max_calls=1)

    assert "max_calls" in output
    assert output.endswith("exit=1")


REMOTE_OLLAMA = "https://ollama.example.invalid"


def test_a_remote_ollama_judge_is_asked_about_even_with_yes(tmp_path: Path) -> None:
    output = invoke(tmp_path, REMOTE_OLLAMA, "--yes", answer="n\n")

    assert f"judge: small at {REMOTE_OLLAMA}" in output
    assert "about 3 judge calls" in output
    assert "No model calls were made." in output
    assert "exit=1" in output


def test_trust_config_with_yes_lets_the_eval_call_a_remote_judge(tmp_path: Path) -> None:
    output = invoke(tmp_path, REMOTE_OLLAMA, "--yes", "--trust-config")

    assert "No model calls were made." not in output
    assert "Cannot reach Ollama" in output


def test_yes_does_not_send_a_custom_key_variable_from_the_eval(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTHER_SECRET", "canary")
    with serve({"choices": []}) as server:
        config = tmp_path / "config.yaml"
        host = f"http://127.0.0.1:{server.server_port}"
        config.write_text(
            "generator: {provider: ollama, model: gen}\n"
            f"judge: {{provider: openai, model: small, host: '{host}', "
            "api_key_env: OTHER_SECRET}\n"
        )
        args = ["--config", str(config), "--data", str(eval_dir(tmp_path)), "--squad-limit", "0"]

        result = CliRunner().invoke(app, [*args, "--yes"], input="")
        calls = len(server.requests)

    assert calls == 0
    assert "key from $OTHER_SECRET" in result.output
