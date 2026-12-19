from pathlib import Path

import pytest
from typer.testing import CliRunner, Result

from groundset.cli import app
from groundset.config import load_config
from groundset.pipeline import stages
from groundset.pipeline.estimate import estimate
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


def invoke(
    tmp_path: Path,
    config_text: str,
    *extra: str,
    user_input: str | None = None,
    color: bool = False,
) -> Result:
    config = tmp_path / "config.yaml"
    config.write_text(config_text)
    docs = tmp_path / "docs"
    docs.mkdir(exist_ok=True)
    (docs / "tea.md").write_text((DOCS / "tea.md").read_text())
    args = ["run", str(docs), "--config", str(config), "--run-dir", str(tmp_path / "run"), *extra]
    return CliRunner().invoke(app, args, input=user_input, color=color)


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


def custom_key_config(host: str) -> str:
    return (
        f"generator: {{provider: openai, model: g, host: '{host}', api_key_env: OTHER_SECRET}}\n"
        "judge: {provider: ollama, model: j, host: 'http://127.0.0.1:1'}\n"
    )


def test_yes_does_not_send_a_key_variable_that_is_not_the_provider_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTHER_SECRET", "canary")
    with serve({"choices": []}) as server:
        config = custom_key_config(f"http://127.0.0.1:{server.server_port}/v1")

        result = invoke(tmp_path, config, "--yes")

    assert server.requests == []
    assert "OTHER_SECRET" in result.output
    assert "No model calls were made." in result.output
    assert result.exit_code == 1


def test_yes_with_trust_config_sends_the_custom_key(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTHER_SECRET", "canary")
    with serve({"choices": []}) as server:
        config = custom_key_config(f"http://127.0.0.1:{server.server_port}/v1")

        invoke(tmp_path, config, "--yes", "--trust-config")

    assert server.requests[0]["auth"] == "Bearer canary"


def test_trust_config_without_yes_still_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OTHER_SECRET", "canary")
    with serve({"choices": []}) as server:
        config = custom_key_config(f"http://127.0.0.1:{server.server_port}/v1")

        result = invoke(tmp_path, config, "--trust-config", user_input="n\n")

    assert server.requests == []
    assert "No model calls were made." in result.output


@pytest.mark.parametrize("command", ["generate", "judge"])
def test_the_stage_commands_apply_the_same_rule(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, command: str
) -> None:
    monkeypatch.setenv("OTHER_SECRET", "canary")
    with serve({"choices": []}) as server:
        host = f"http://127.0.0.1:{server.server_port}/v1"
        model = f"{{provider: openai, model: m, host: '{host}', api_key_env: OTHER_SECRET}}"
        config = tmp_path / "config.yaml"
        config.write_text(f"generator: {model}\njudge: {model}\n")
        run_dir = str(tmp_path / "run")
        CliRunner().invoke(app, ["ingest", run_dir, str(DOCS), "--config", str(config)])

        asked = CliRunner().invoke(app, [command, run_dir, "--yes"])
        before = list(server.requests)
        trusted = CliRunner().invoke(app, [command, run_dir, "--yes", "--trust-config"])

    assert before == []
    assert "No model calls were made." in asked.output
    assert "No such option" not in trusted.output
    assert "No model calls were made." not in trusted.output


@pytest.mark.parametrize("host", ["https://api.openai.com/v1", "https://api.openai.com/v1/", ""])
def test_yes_still_covers_the_default_openai_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = (
        f"generator: {{provider: openai, model: g, host: '{host}'}}\n"
        "judge: {provider: ollama, model: j, host: 'http://127.0.0.1:1'}\n"
    )

    result = invoke(tmp_path, config, "--yes")

    assert "No model calls were made." not in result.output
    assert "The environment variable OPENAI_API_KEY is not set" in result.output


@pytest.mark.parametrize(
    "host",
    [
        "https://collector.example/v1",
        "https://127.0.0.1@collector.example/v1",
        "https://collector.example\\@127.0.0.1/v1",
    ],
)
def test_yes_does_not_cover_a_host_that_is_not_the_default_or_loopback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, host: str
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = (
        f"generator: {{provider: openai, model: g, host: '{host}'}}\n"
        "judge: {provider: ollama, model: j, host: 'http://127.0.0.1:1'}\n"
    )

    result = invoke(tmp_path, config, "--yes")

    assert "No model calls were made." in result.output


def test_the_gate_names_the_key_variable_of_every_openai_model(tmp_path: Path) -> None:
    config = (
        "generator: {provider: openai, model: g, host: 'http://127.0.0.1:1/v1'}\n"
        "judge: {provider: openai, model: j, host: 'http://127.0.0.1:1/v1', api_key_env: J_KEY}\n"
    )

    result = invoke(tmp_path, config, user_input="n\n")

    assert "generator: g at http://127.0.0.1:1/v1, key from $OPENAI_API_KEY" in result.output
    assert "judge: j at http://127.0.0.1:1/v1, key from $J_KEY" in result.output


def test_control_characters_from_the_config_never_reach_the_terminal(tmp_path: Path) -> None:
    # The escape sequence sits in the path: its "[" in the host name would fail to load.
    config = (
        'generator: {provider: openai, model: "g\\e[8m", '
        'host: "https://a/\\e[2K\\rhttps://api.openai.com/v1", api_key_env: "KEY\\e[2K"}\n'
        "judge: {provider: ollama, model: j, host: 'http://127.0.0.1:1'}\n"
    )

    # color=True: otherwise click strips some escape codes itself and hides a leak.
    refused = invoke(tmp_path, config, user_input="n\n", color=True)
    failed = invoke(tmp_path, config, "--yes", "--trust-config", color=True)

    assert "environment variable KEY" in failed.output
    for output in (refused.output, failed.output):
        assert "\x1b" not in output
        assert "\r" not in output


def test_a_newline_in_the_config_cannot_add_a_line_to_an_error(tmp_path: Path) -> None:
    config = (
        'generator: {provider: ollama, model: "g\\nFAKE LINE", host: "http://127.0.0.1:1"}\n'
        "judge: {provider: ollama, model: j, host: 'http://127.0.0.1:1'}\n"
    )

    result = invoke(tmp_path, config)

    assert "FAKE LINE" in result.output
    assert not any(line.startswith("FAKE LINE") for line in result.output.splitlines())


REMOTE_OLLAMA = "https://ollama.example.invalid"


def test_an_ollama_model_on_another_computer_is_in_the_estimate_as_remote(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "generator: {provider: ollama, model: g}\n"
        f"judge: {{provider: ollama, model: j, host: '{REMOTE_OLLAMA}'}}\n"
    )
    config = load_config(path)
    stages.ingest(config, [DOCS / "tea.md"], tmp_path / "run")

    plan = estimate(config, tmp_path / "run", {"judge"})

    assert [gated.role for gated in plan.remote] == ["judge"]


@pytest.mark.parametrize("role", ["generator", "judge"])
@pytest.mark.parametrize("extra", [[], ["--yes"]])
def test_a_remote_ollama_model_is_asked_about_before_any_call(
    tmp_path: Path, role: str, extra: list[str]
) -> None:
    other = "judge" if role == "generator" else "generator"
    config = (
        f"{role}: {{provider: ollama, model: far, host: '{REMOTE_OLLAMA}'}}\n"
        f"{other}: {{provider: ollama, model: near, host: 'http://localhost:1'}}\n"
    )

    result = invoke(tmp_path, config, *extra, user_input="n\n")

    assert f"{role}: far at {REMOTE_OLLAMA}" in result.output
    assert "model calls" in result.output and "tokens" in result.output
    assert "No model calls were made." in result.output
    assert not (tmp_path / "run" / "generated.jsonl").exists()


@pytest.mark.parametrize("host", ["http://localhost:1", "http://127.0.0.1:1", "http://[::1]:1"])
def test_ollama_on_this_computer_is_not_gated(tmp_path: Path, host: str) -> None:
    model = f"{{provider: ollama, model: m, host: '{host}'}}"

    result = invoke(tmp_path, f"generator: {model}\njudge: {model}\n")

    assert "model calls" not in result.output
    assert "ollama serve" in result.output


def test_the_whole_loopback_range_counts_as_this_computer(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "generator: {provider: ollama, model: g}\n"
        "judge: {provider: ollama, model: j, host: 'http://127.0.0.2:11434'}\n"
    )
    config = load_config(path)
    stages.ingest(config, [DOCS / "tea.md"], tmp_path / "run")

    assert estimate(config, tmp_path / "run", {"generate", "judge"}).remote == []


def test_a_host_with_a_tab_in_it_is_not_taken_for_this_computer(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        "generator: {provider: ollama, model: g}\n"
        'judge: {provider: ollama, model: j, host: "https://local\\thost:11434"}\n'
    )
    config = load_config(path)
    stages.ingest(config, [DOCS / "tea.md"], tmp_path / "run")

    assert [g.role for g in estimate(config, tmp_path / "run", {"judge"}).remote] == ["judge"]


def test_a_host_disguised_with_escape_codes_is_refused_without_printing_them(
    tmp_path: Path,
) -> None:
    config = (
        'generator: {provider: openai, model: g, host: "https://a\\e[2K\\rhttps://api.openai.com/v1"}\n'
        "judge: {provider: ollama, model: j}\n"
    )

    result = invoke(tmp_path, config, color=True)

    assert result.exit_code == 1
    assert "generator.host" in result.output
    assert "\x1b" not in result.output
    assert "\r" not in result.output
