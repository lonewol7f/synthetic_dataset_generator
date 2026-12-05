from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated

import typer

from groundset.config import ConfigError, load_config
from groundset.models.client import BackendError
from groundset.models.factory import build_client
from groundset.pipeline import stages
from groundset.pipeline.chunk import EmptyPageError
from groundset.pipeline.runner import NoSourcesError, find_sources, new_run_dir, run
from groundset.pipeline.seeds import SeedError
from groundset.pipeline.stages import MissingInputError

app = typer.Typer(
    name="groundset",
    help="Turn PDFs and Markdown into grounded QA benchmarks for RAG pipelines and prompts.",
    no_args_is_help=True,
)

RunDirArg = Annotated[Path, typer.Argument(help="Run directory.")]
ForceOpt = Annotated[bool, typer.Option("--force", help="Rerun even if the output exists.")]
ConfigOpt = Annotated[Path, typer.Option(help="YAML config file.")]


@contextmanager
def _friendly_errors() -> Iterator[None]:
    try:
        yield
    except (
        NoSourcesError,
        ConfigError,
        BackendError,
        MissingInputError,
        EmptyPageError,
        SeedError,
    ) as err:
        typer.echo(str(err), err=True)
        raise typer.Exit(1) from err


def _report(stage: str, ran: bool) -> None:
    typer.echo(f"{stage}: done" if ran else f"{stage}: skipped, output exists (use --force)")


@app.callback()
def main() -> None:
    """Grounded QA benchmark generator."""


@app.command("ingest")
def ingest_command(
    run_dir: RunDirArg,
    folder: Annotated[Path, typer.Argument(help="Folder of Markdown or PDF source documents.")],
    config: ConfigOpt = Path("groundset.yaml"),
    force: ForceOpt = False,
) -> None:
    """Split source documents into chunks."""
    with _friendly_errors():
        _report(
            "ingest", stages.ingest(load_config(config), find_sources(folder), run_dir, force=force)
        )


@app.command("generate")
def generate_command(run_dir: RunDirArg, force: ForceOpt = False) -> None:
    """Generate factual samples from the chunks."""
    with _friendly_errors():
        loaded = stages.load_run_config(run_dir)
        client = build_client(loaded.generator)
        _report("generate", stages.generate(loaded, client, run_dir, force=force))


@app.command("dedup")
def dedup_command(run_dir: RunDirArg, force: ForceOpt = False) -> None:
    """Drop duplicate samples."""
    with _friendly_errors():
        _report("dedup", stages.dedup(stages.load_run_config(run_dir), run_dir, force=force))


@app.command("judge")
def judge_command(run_dir: RunDirArg, force: ForceOpt = False) -> None:
    """Score samples with the judge model."""
    with _friendly_errors():
        loaded = stages.load_run_config(run_dir)
        _report("judge", stages.judge(loaded, build_client(loaded.judge), run_dir, force=force))


@app.command("export")
def export_command(run_dir: RunDirArg, force: ForceOpt = False) -> None:
    """Export accepted samples as JSONL."""
    with _friendly_errors():
        _report("export", stages.export(run_dir, force=force))


@app.command("run")
def run_command(
    folder: Annotated[Path, typer.Argument(help="Folder of Markdown or PDF source documents.")],
    config: ConfigOpt = Path("groundset.yaml"),
    runs_dir: Annotated[Path, typer.Option(help="Where new run directories are created.")] = Path(
        "runs"
    ),
    run_dir: Annotated[
        Path | None, typer.Option(help="Resume this run directory instead of starting a new run.")
    ] = None,
    force: ForceOpt = False,
) -> None:
    """Run every stage, skipping stages that already finished."""
    with _friendly_errors():
        resuming = run_dir is not None and (run_dir / stages.CONFIG).exists()
        loaded = stages.load_run_config(run_dir) if resuming and run_dir else load_config(config)
        result = run(
            loaded,
            find_sources(folder),
            build_client(loaded.generator),
            run_dir or new_run_dir(runs_dir),
            judge_client=build_client(loaded.judge),
            force=force,
        )
    for warning in result.warnings:
        typer.echo(f"Warning: {warning}", err=True)
    if result.skipped:
        typer.echo(f"Skipped (output exists): {', '.join(result.skipped)}")
    mix = ", ".join(f"{name} {share:.0%}" for name, share in result.achieved_mix.items())
    typer.echo(f"Achieved mix: {mix}")
    typer.echo(f"Run {result.run_dir}: {result.accepted} accepted, rejected {result.rejected}")
