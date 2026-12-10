import importlib.util
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from groundset.pipeline.export import MissingExtraError

PORT = 8501
APP = Path(__file__).parent / "app.py"
# Any other Host header is refused, so a web page cannot reach the app by rebinding its own name.
LOOPBACK_NAMES = ("localhost", "127.0.0.1", "::1")


class UntrustedRunDirError(Exception):
    """The run directory brings settings that would apply to the review app."""


def launch(run_dir: Path, before_start: Callable[[], None] = lambda: None) -> None:
    """Run the review app for a run directory, reachable from this computer only."""
    if importlib.util.find_spec("streamlit") is None:
        raise MissingExtraError(
            "The review app needs streamlit. Install it with: pip install 'groundset[review]'"
        )
    run_dir = run_dir.resolve()
    if (run_dir / ".streamlit").exists():
        raise UntrustedRunDirError(
            f"{run_dir / '.streamlit'} would change how the review app runs, and groundset does "
            "not create it. Check what is in it, then delete or move it."
        )
    before_start()
    allowed_hosts = [arg for name in LOOPBACK_NAMES for arg in ("--server.allowedHosts", name)]
    subprocess.run(
        [
            # -P keeps the working directory off the import path: no code runs from the run dir.
            sys.executable, "-P", "-m", "streamlit", "run", str(APP),
            "--server.address", "localhost",
            "--server.port", str(PORT),
            "--server.headless", "true",
            *allowed_hosts,
            "--server.enableCORS", "true",
            "--server.enableXsrfProtection", "true",
            "--browser.gatherUsageStats", "false",
            "--", str(run_dir),
        ],
        # Streamlit reads .streamlit/ from here, so the caller's folder does not apply.
        cwd=run_dir,
        check=False,
    )  # fmt: skip
