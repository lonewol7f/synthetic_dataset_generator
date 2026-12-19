from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner, Result

from groundset.cli import app
from tests.models.fake_server import FakeServer, serve

DOCS = Path(__file__).parent / "fixtures" / "docs"
REPLY: dict[str, object] = {
    "message": {"role": "assistant", "content": '{"samples": [{"question": "Q?", "answer": "A"}]}'}
}


def config_text(host: str, generator: str, judge: str, provider: str = "ollama") -> str:
    return (
        f'generator: {{provider: {provider}, model: {generator}, host: "{host}"}}\n'
        f'judge: {{provider: ollama, model: {judge}, host: "{host}"}}\n'
        "target_samples: 4\novergenerate: 1\n"
    )


def models_asked(server: FakeServer) -> set[object]:
    asked: set[object] = set()
    for request in server.requests:
        body = request["body"]
        assert isinstance(body, dict)
        asked.add(body["model"])
    return asked


@dataclass
class ExistingRun:
    """A run directory whose snapshot names the models old-gen and old-judge."""

    server: FakeServer
    host: str
    docs: Path
    run_dir: Path
    tmp_path: Path

    def write_config(self, name: str, generator: str, judge: str) -> Path:
        path = self.tmp_path / name
        path.write_text(config_text(self.host, generator, judge))
        return path

    def run(self, *extra: str, user_input: str | None = None) -> Result:
        args = ["run", str(self.docs), "--run-dir", str(self.run_dir), *extra]
        return CliRunner().invoke(app, args, input=user_input)


@pytest.fixture
def existing(tmp_path: Path) -> Iterator[ExistingRun]:
    with serve(REPLY) as server:
        host = f"http://127.0.0.1:{server.server_port}"
        docs = tmp_path / "docs"
        docs.mkdir()
        (docs / "tea.md").write_text((DOCS / "tea.md").read_text())
        run_dir = tmp_path / "run"
        found = ExistingRun(server, host, docs, run_dir, tmp_path)
        old = found.write_config("old.yaml", "old-gen", "old-judge")
        made = CliRunner().invoke(app, ["ingest", str(run_dir), str(docs), "--config", str(old)])
        assert made.exit_code == 0, made.output
        yield found


def test_force_with_a_config_asks_the_server_only_for_the_new_models_and_saves_them(
    existing: ExistingRun,
) -> None:
    new = existing.write_config("new.yaml", "new-gen", "new-judge")

    existing.run("--force", "--config", str(new))

    assert models_asked(existing.server) == {"new-gen", "new-judge"}
    saved = yaml.safe_load((existing.run_dir / "config.yaml").read_text())
    assert saved["generator"]["model"] == "new-gen"
    assert saved["judge"]["model"] == "new-judge"


def test_force_without_a_config_uses_the_run_snapshot_not_the_folders_groundset_yaml(
    existing: ExistingRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    existing.run("--force")
    (elsewhere / "groundset.yaml").write_text(config_text(existing.host, "cwd-gen", "cwd-judge"))
    existing.run("--force")

    assert models_asked(existing.server) == {"old-gen", "old-judge"}


def test_force_with_groundset_yaml_typed_out_uses_that_file(
    existing: ExistingRun, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "groundset.yaml").write_text(config_text(existing.host, "cwd-gen", "cwd-judge"))
    monkeypatch.chdir(elsewhere)

    existing.run("--force", "--config", "groundset.yaml")

    assert models_asked(existing.server) == {"cwd-gen", "cwd-judge"}


def test_another_config_without_force_keeps_the_runs_settings(existing: ExistingRun) -> None:
    new = existing.write_config("new.yaml", "new-gen", "new-judge")
    before = (existing.run_dir / "config.yaml").read_text()

    existing.run("--config", str(new))

    assert models_asked(existing.server) == {"old-gen", "old-judge"}
    assert (existing.run_dir / "config.yaml").read_text() == before


def test_the_question_for_a_forced_config_names_its_host_before_any_call(
    existing: ExistingRun,
) -> None:
    new = existing.write_config("new.yaml", "new-gen", "new-judge")
    new.write_text(config_text("https://203.0.113.9:1/v1", "new-gen", "new-judge", "openai"))

    result = existing.run("--force", "--config", str(new), user_input="n\n")

    assert "Text from your documents is sent to" in result.output
    assert "203.0.113.9" in result.output
    assert "No model calls were made." in result.output
    assert existing.server.requests == []


def test_a_forced_config_that_cannot_be_read_changes_nothing(
    existing: ExistingRun, tmp_path: Path
) -> None:
    files = {p.name: p.read_bytes() for p in existing.run_dir.iterdir()}
    bad = tmp_path / "bad.yaml"
    bad.write_text("generator: [unclosed\n")
    missing = tmp_path / "missing.yaml"

    for path, message in ((bad, "Invalid config in"), (missing, "Cannot read config file")):
        result = existing.run("--force", "--config", str(path))
        assert result.exit_code == 1
        assert isinstance(result.exception, SystemExit)
        assert message in result.output

    assert existing.server.requests == []
    assert {p.name: p.read_bytes() for p in existing.run_dir.iterdir()} == files


def test_refusing_a_forced_config_leaves_the_run_as_it_was(existing: ExistingRun) -> None:
    files = {p.name: p.read_bytes() for p in existing.run_dir.iterdir()}
    (existing.docs / "tea.md").write_text("# Tea\n\nGreen tea steeps for two minutes.\n")
    new = existing.tmp_path / "new.yaml"
    new.write_text(config_text("https://203.0.113.9:1/v1", "new-gen", "new-judge", "openai"))

    result = existing.run("--force", "--config", str(new), user_input="n\n")

    assert result.exit_code == 1
    assert "No model calls were made." in result.output
    assert {p.name: p.read_bytes() for p in existing.run_dir.iterdir()} == files


def test_refusing_a_new_run_saves_no_settings(existing: ExistingRun) -> None:
    existing.run_dir = existing.tmp_path / "another"
    new = existing.tmp_path / "new.yaml"
    new.write_text(config_text("https://203.0.113.9:1/v1", "new-gen", "new-judge", "openai"))

    result = existing.run("--config", str(new), user_input="n\n")

    assert "No model calls were made." in result.output
    assert not existing.run_dir.exists()


def test_agreeing_saves_the_forced_config_before_the_first_call(
    existing: ExistingRun, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    new = existing.tmp_path / "new.yaml"
    new.write_text(config_text(existing.host, "new-gen", "new-judge", "openai"))

    result = existing.run("--force", "--config", str(new), user_input="y\n")

    assert "OPENAI_API_KEY is not set" in result.output  # went on to the first call
    saved = yaml.safe_load((existing.run_dir / "config.yaml").read_text())
    assert saved["generator"]["model"] == "new-gen"
