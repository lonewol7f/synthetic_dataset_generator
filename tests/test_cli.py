import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from groundset.cli import app

CONFIG = """
generator: {provider: ollama, model: gen}
judge: {provider: ollama, model: judge}
"""


def test_help_runs() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "groundset" in result.output.lower()


def test_help_lists_the_stage_commands() -> None:
    result = CliRunner().invoke(app, ["--help"])

    for command in ("ingest", "generate", "dedup", "judge", "export", "run"):
        assert command in result.output


def test_ingest_takes_a_run_directory_and_skips_unless_forced(tmp_path: Path) -> None:
    config = tmp_path / "config.yaml"
    config.write_text(CONFIG)
    docs = Path(__file__).parent / "fixtures" / "docs"
    run_dir = tmp_path / "run-1"
    args = ["ingest", str(run_dir), str(docs), "--config", str(config)]

    first = CliRunner().invoke(app, args)
    second = CliRunner().invoke(app, args)
    forced = CliRunner().invoke(app, [*args, "--force"])

    assert first.exit_code == 0 and (run_dir / "chunks.jsonl").exists()
    assert "skipped" in second.output.lower()
    assert "skipped" not in forced.output.lower()


def test_export_rejects_an_unknown_format(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["export", str(tmp_path), "--format", "xml"])

    assert result.exit_code != 0
    assert "jsonl, csv, parquet, hf" in result.output


def test_review_starts_the_app_bound_to_localhost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "judged.jsonl").write_text("")
    (tmp_path / "chunks.jsonl").write_text("")
    started: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **_: started.append(argv))

    result = CliRunner().invoke(app, ["review", str(tmp_path)])

    assert result.exit_code == 0
    assert "--server.address" in started[0]
    assert started[0][started[0].index("--server.address") + 1] == "localhost"
    assert started[0][-1] == str(tmp_path)
    assert "http://localhost:8501" in result.output


def test_review_without_the_chunks_names_ingest_and_does_not_start_the_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "judged.jsonl").write_text("")
    started: list[list[str]] = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **_: started.append(argv))

    result = CliRunner().invoke(app, ["review", str(tmp_path)])

    assert result.exit_code == 1
    assert "groundset ingest" in result.output
    assert not started


def test_review_before_judging_says_which_stage_to_run_first(tmp_path: Path) -> None:
    result = CliRunner().invoke(app, ["review", str(tmp_path)])

    assert result.exit_code == 1
    assert "groundset judge" in result.output
