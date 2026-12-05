from typer.testing import CliRunner

from groundset.cli import app


def test_help_runs() -> None:
    result = CliRunner().invoke(app, ["--help"])

    assert result.exit_code == 0
    assert "groundset" in result.output.lower()
