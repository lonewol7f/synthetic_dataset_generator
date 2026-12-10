"""A missing optional dependency is installed from the lockfile, like everything else."""

import importlib.util
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from groundset.cli import app

COMMAND = "uv sync --frozen --inexact --no-dev --extra {}"


def empty_run(tmp_path: Path) -> str:
    (tmp_path / "chunks.jsonl").write_text("")
    (tmp_path / "judged.jsonl").write_text("")
    return str(tmp_path)


@pytest.mark.parametrize(
    ("export_format", "module", "extra"),
    [("parquet", "pyarrow", "parquet"), ("hf", "datasets", "hf")],
)
def test_an_export_without_its_extra_says_how_to_install_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    export_format: str,
    module: str,
    extra: str,
) -> None:
    monkeypatch.setitem(sys.modules, module, None)  # makes the import fail

    result = CliRunner().invoke(app, ["export", empty_run(tmp_path), "--format", export_format])

    assert result.exit_code == 1
    assert COMMAND.format(extra) in result.output
    assert "pip install" not in result.output


def test_review_without_streamlit_says_how_to_install_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)

    result = CliRunner().invoke(app, ["review", empty_run(tmp_path)])

    assert result.exit_code == 1
    assert COMMAND.format("review") in result.output
    assert "pip install" not in result.output
