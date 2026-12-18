import subprocess
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner, Result

from groundset.cli import app
from groundset.review.launch import PORT


def review(
    run_dir: Path, monkeypatch: pytest.MonkeyPatch, argument: str | None = None
) -> tuple[Result, list[tuple[list[str], dict[str, Any]]]]:
    """Run `groundset review`, recording how Streamlit would have been started."""
    run_dir.mkdir(exist_ok=True)
    (run_dir / "judged.jsonl").write_text("")
    (run_dir / "chunks.jsonl").write_text("")
    started: list[tuple[list[str], dict[str, Any]]] = []
    monkeypatch.setattr(subprocess, "run", lambda argv, **kwargs: started.append((argv, kwargs)))
    result = CliRunner().invoke(app, ["review", argument or str(run_dir)])
    return result, started


def values(argv: list[str], flag: str) -> list[str]:
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == flag]


def test_only_loopback_host_names_may_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, [(argv, _)] = review(tmp_path / "run", monkeypatch)

    assert values(argv, "--server.allowedHosts") == ["localhost", "127.0.0.1", "::1"]


def test_cors_and_xsrf_protection_are_turned_on_explicitly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, [(argv, _)] = review(tmp_path / "run", monkeypatch)

    assert values(argv, "--server.enableCORS") == ["true"]
    assert values(argv, "--server.enableXsrfProtection") == ["true"]


def test_streamlit_runs_in_the_run_directory_not_the_callers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    _, [(argv, kwargs)] = review(tmp_path / "run", monkeypatch, argument="run")

    assert Path(kwargs["cwd"]) == (tmp_path / "run").resolve()
    # Absolute, because a relative path would now be read from inside the run directory.
    assert argv[-1] == str((tmp_path / "run").resolve())


def test_files_in_the_run_directory_cannot_be_imported_as_python_modules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, [(argv, _)] = review(tmp_path / "run", monkeypatch)

    assert "-P" in argv[: argv.index("-m")]


def test_a_run_directory_with_its_own_streamlit_folder_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "run" / ".streamlit").mkdir(parents=True)

    result, started = review(tmp_path / "run", monkeypatch)

    assert started == []
    assert result.exit_code == 1
    assert ".streamlit" in result.output
    assert f"http://localhost:{PORT}" not in result.output
