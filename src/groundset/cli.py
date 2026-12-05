from pathlib import Path
from typing import Annotated

import typer

from groundset.config import ConfigError, load_config
from groundset.models.client import BackendError
from groundset.models.factory import build_client
from groundset.pipeline.runner import NoSourcesError, find_sources, new_run_dir, run

app = typer.Typer(
    name="groundset",
    help="Turn PDFs and Markdown into grounded QA benchmarks for RAG pipelines and prompts.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Grounded QA benchmark generator."""


@app.command("run")
def run_command(
    folder: Annotated[Path, typer.Argument(help="Folder of Markdown source documents.")],
    config: Annotated[Path, typer.Option(help="YAML config file.")] = Path("groundset.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Where run directories are created.")] = Path(
        "runs"
    ),
) -> None:
    """Generate factual samples from a folder of Markdown files and export them as JSONL."""
    try:
        sources = find_sources(folder)
        run_dir = new_run_dir(runs_dir)
        loaded = load_config(config)
        result = run(
            loaded,
            sources,
            build_client(loaded.generator),
            run_dir,
            judge_client=build_client(loaded.judge),
        )
    except (NoSourcesError, ConfigError, BackendError) as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(1) from err
    for warning in result.warnings:
        typer.echo(f"Warning: {warning}", err=True)
    typer.echo(f"Run {run_dir}: {result.accepted} accepted, rejected {result.rejected}")
