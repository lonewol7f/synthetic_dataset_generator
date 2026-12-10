import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent


@pytest.mark.skipif(not (REPO / ".git").exists(), reason="needs a git checkout")
@pytest.mark.parametrize(
    "path", [".env", ".env.local", "key.pem", "id.key", ".streamlit/secrets.toml"]
)
def test_common_secret_files_are_ignored(path: str) -> None:
    # Without the user's global ignore file, which could cover a pattern this repo lacks.
    command = ["git", "-c", "core.excludesFile=/dev/null", "check-ignore", "--no-index", "-q", path]

    assert subprocess.run(command, cwd=REPO, check=False).returncode == 0
