import importlib.util
import subprocess
import sys
from pathlib import Path

from groundset.pipeline.export import MissingExtraError

PORT = 8501
APP = Path(__file__).parent / "app.py"


def launch(run_dir: Path) -> None:
    """Run the review app for a run directory, reachable from this computer only."""
    if importlib.util.find_spec("streamlit") is None:
        raise MissingExtraError(
            "The review app needs streamlit. Install it with: pip install 'groundset[review]'"
        )
    subprocess.run(
        [
            sys.executable, "-m", "streamlit", "run", str(APP),
            "--server.address", "localhost",
            "--server.port", str(PORT),
            "--server.headless", "true",
            "--browser.gatherUsageStats", "false",
            "--", str(run_dir),
        ],
        check=False,
    )  # fmt: skip
