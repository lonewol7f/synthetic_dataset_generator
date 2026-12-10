import re
from pathlib import Path

import click
from typer.testing import CliRunner

from groundset.cli import app

README = Path(__file__).parent.parent / "README.md"


def readme_commands() -> list[list[str]]:
    """Every `groundset ...` line in the README's bash blocks, split into words."""
    blocks = re.findall(r"```bash\n(.*?)```", README.read_text(), flags=re.DOTALL)
    lines = [line.strip() for block in blocks for line in block.splitlines()]
    return [line.split() for line in lines if line.startswith("groundset ")]


def test_the_readme_shows_groundset_commands() -> None:
    assert readme_commands()


def test_every_command_and_flag_in_the_readme_exists_in_the_cli() -> None:
    runner = CliRunner()
    for words in readme_commands():
        command = words[1]
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0, f"README uses a command that does not exist: {command}"
        # CI forces colour, and the colour codes land in the middle of flag names.
        help_text = click.unstyle(result.output)
        for flag in (w for w in words if w.startswith("--")):
            assert flag in help_text, f"README uses {flag}, which `groundset {command}` lacks"


def test_the_readme_installs_the_locked_dependency_versions() -> None:
    text = README.read_text()

    assert "uv sync --frozen" in text
    # These resolve the newest versions instead of the ones in uv.lock.
    assert "pip install" not in text
    assert "uvx --from" not in text
