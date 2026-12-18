from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal, cast, get_args

import typer

from groundset.config import Config, ConfigError, ExportFormat, load_config
from groundset.models.budget import CallBudget, MaxCallsReached
from groundset.models.client import BackendError
from groundset.models.factory import build_client
from groundset.models.printable import printable
from groundset.pipeline import stages
from groundset.pipeline.chunk import EmptyPageError
from groundset.pipeline.estimate import Estimate, estimate
from groundset.pipeline.export import MissingExtraError
from groundset.pipeline.runner import NoSourcesError, find_sources, new_run_dir, run
from groundset.pipeline.seeds import SeedError
from groundset.pipeline.stages import JUDGED
from groundset.pipeline.store import MissingInputError, require
from groundset.review.launch import PORT, UntrustedRunDirError, launch
from groundset.scoring.inputs import AnswersFileError, BenchmarkFileError
from groundset.scoring.score import Tally, score
from groundset.terminal.confirm import ask_before_sending

app = typer.Typer(
    name="groundset",
    help="Turn PDFs and Markdown into grounded QA benchmarks for RAG pipelines and prompts.",
    no_args_is_help=True,
)

RunDirArg = Annotated[Path, typer.Argument(help="Run directory.")]
ForceOpt = Annotated[bool, typer.Option("--force", help="Rerun even if the output exists.")]
ConfigOpt = Annotated[Path, typer.Option(help="YAML config file.")]
YesOpt = Annotated[bool, typer.Option("--yes", help="Skip the cost and privacy confirmation.")]
TrustOpt = Annotated[
    bool,
    typer.Option(
        "--trust-config",
        help="With --yes, also skip it for a custom host or key variable you have checked.",
    ),
]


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
        MaxCallsReached,
        MissingExtraError,
        UntrustedRunDirError,
        AnswersFileError,
        BenchmarkFileError,
    ) as err:
        # Only these two are laid out over several lines; a newline elsewhere came from outside.
        multiline = isinstance(err, ConfigError | SeedError)
        typer.echo(printable(str(err), keep_newlines=multiline), err=True)
        raise typer.Exit(1) from err


def _gate(
    config: Config,
    run_dir: Path,
    used: set[Literal["generate", "judge"]],
    *,
    yes: bool,
    trust_config: bool,
) -> None:
    """Before any call to a gated model: show calls, tokens, host and key variable, then ask."""
    require(run_dir, stages.CHUNKS, "ingest")
    _ask(estimate(config, run_dir, used), yes=yes, trust_config=trust_config)


def _ask(plan: Estimate, *, yes: bool, trust_config: bool) -> None:
    """The one rule, wording and question for every command that sends text to a gated model."""
    if not plan.remote:
        return
    typer.echo(f"This run makes up to about {plan.calls} model calls and ~{plan.tokens} tokens")
    typer.echo("(a rough estimate; retries are not counted). Text from your documents is sent to:")
    ask_before_sending(plan.remote, yes=yes, trust_config=trust_config)


def _fraction(tally: Tally, widths: tuple[int, int]) -> str:
    """Correct right-aligned and total left-aligned around the slash, so slashes line up."""
    return f"{tally.correct:>{widths[0]}}/{tally.counted:<{widths[1]}}  {tally.share:>4.0%}"


def _export_formats(names: list[str] | None) -> list[ExportFormat] | None:
    allowed = get_args(ExportFormat)
    bad = [name for name in names or [] if name not in allowed]
    if bad:
        raise typer.BadParameter(f"Unknown format {bad[0]}. Choose from: {', '.join(allowed)}.")
    return cast(list[ExportFormat], names) if names else None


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
def generate_command(
    run_dir: RunDirArg,
    force: ForceOpt = False,
    yes: YesOpt = False,
    trust_config: TrustOpt = False,
) -> None:
    """Generate samples from the chunks."""
    with _friendly_errors():
        loaded = stages.load_run_config(run_dir)
        _gate(loaded, run_dir, {"generate"}, yes=yes, trust_config=trust_config)
        client = build_client(loaded.generator).with_budget(CallBudget(loaded.max_calls))
        _report("generate", stages.generate(loaded, client, run_dir, force=force))


@app.command("dedup")
def dedup_command(run_dir: RunDirArg, force: ForceOpt = False) -> None:
    """Drop duplicate samples."""
    with _friendly_errors():
        _report("dedup", stages.dedup(stages.load_run_config(run_dir), run_dir, force=force))


@app.command("judge")
def judge_command(
    run_dir: RunDirArg,
    force: ForceOpt = False,
    yes: YesOpt = False,
    trust_config: TrustOpt = False,
) -> None:
    """Score samples with the judge model."""
    with _friendly_errors():
        loaded = stages.load_run_config(run_dir)
        _gate(loaded, run_dir, {"judge"}, yes=yes, trust_config=trust_config)
        client = build_client(loaded.judge).with_budget(CallBudget(loaded.max_calls))
        _report("judge", stages.judge(loaded, client, run_dir, force=force))


@app.command("score")
def score_command(
    benchmark: Annotated[Path, typer.Argument(help="Benchmark JSONL export.")],
    answers: Annotated[
        Path,
        typer.Argument(
            help="JSONL of pipeline answers: id, question, answer and, optionally, retrieved "
            "(a list of passage strings)."
        ),
    ],
    config: ConfigOpt = Path("groundset.yaml"),
    out: Annotated[Path | None, typer.Option(help="Output folder, default ANSWERS.score.")] = None,
    force: ForceOpt = False,
    yes: YesOpt = False,
    trust_config: TrustOpt = False,
) -> None:
    """Mark a pipeline's answers against a benchmark with the judge model."""
    with _friendly_errors():
        client = build_client(load_config(config).judge)
        result = score(
            benchmark,
            answers,
            config,
            client,
            out=out,
            force=force,
            before_model_calls=lambda plan: _ask(plan, yes=yes, trust_config=trust_config),
        )
    typer.echo(f"Correct answers (judge: {printable(result.judge_model)})")
    overall = result.overall
    widths = (max(2, len(str(overall.correct))), max(2, len(str(overall.counted))))
    for name, tally in result.by_type.items():
        typer.echo(f"  {name:<13} {_fraction(tally, widths)}")
    counts = f"missing: {overall.missing}  no verdict: {overall.no_verdict}"
    typer.echo(f"  {'overall':<13} {_fraction(overall, widths)}   {counts}")
    if (found := result.retrieval) is not None:
        typer.echo(f"Source text retrieved: {found.retrieved}/{found.total} ({found.share:.0%})")
        typer.echo(
            f"  Wrong answers with the source text: {found.wrong_with_source}, "
            f"without it: {found.wrong_without_source}"
        )
    typer.echo(f"Failures: {printable(str(result.failures_path))}")


@app.command("review")
def review_command(run_dir: RunDirArg) -> None:
    """Review judged samples in a local browser app: accept, reject or edit each one."""
    with _friendly_errors():
        require(run_dir, JUDGED, "judge")
        require(run_dir, stages.CHUNKS, "ingest")
        banner = f"Review app: http://localhost:{PORT} (Ctrl+C to stop)"
        launch(run_dir, before_start=lambda: typer.echo(banner))


@app.command("export")
def export_command(
    run_dir: RunDirArg,
    formats: Annotated[
        list[str] | None,
        typer.Option(
            "--format",
            help=(
                "jsonl, csv, parquet or hf; repeat for several. "
                "In csv, parquet and hf, meta is one JSON string column."
            ),
        ),
    ] = None,
    force: ForceOpt = False,
) -> None:
    """Export accepted samples (JSONL is always written)."""
    with _friendly_errors():
        chosen = _export_formats(formats) or stages.load_run_config(run_dir).export_formats
        _report("export", stages.export(run_dir, chosen, force=force))


@app.command("run")
def run_command(
    folder: Annotated[Path, typer.Argument(help="Folder of Markdown or PDF source documents.")],
    config: Annotated[
        Path | None,
        typer.Option(
            help="YAML config file, default groundset.yaml. On an existing run directory it "
            "applies only with --force; otherwise the run keeps its saved settings."
        ),
    ] = None,
    runs_dir: Annotated[Path, typer.Option(help="Where new run directories are created.")] = Path(
        "runs"
    ),
    run_dir: Annotated[
        Path | None, typer.Option(help="Resume this run directory instead of starting a new run.")
    ] = None,
    force: ForceOpt = False,
    yes: YesOpt = False,
    trust_config: TrustOpt = False,
) -> None:
    """Run every stage, skipping stages that already finished."""
    with _friendly_errors():
        resuming = run_dir is not None and (run_dir / stages.CONFIG).exists()
        if resuming and run_dir and not (force and config is not None):
            loaded = stages.load_run_config(run_dir)
        else:
            loaded = load_config(config or Path("groundset.yaml"))
        sources = find_sources(folder)
        target = run_dir or new_run_dir(runs_dir)
        result = run(
            loaded,
            sources,
            build_client(loaded.generator),
            target,
            judge_client=build_client(loaded.judge),
            force=force,
            before_model_calls=lambda: _gate(
                loaded, target, {"generate", "judge"}, yes=yes, trust_config=trust_config
            ),
        )
    for warning in result.warnings:
        typer.echo(printable(f"Warning: {warning}"), err=True)
    if result.skipped:
        typer.echo(f"Skipped (output exists): {', '.join(result.skipped)}")
    mix = ", ".join(f"{name} {share:.0%}" for name, share in result.achieved_mix.items())
    typer.echo(f"Achieved mix: {mix}")
    typer.echo(f"Run {result.run_dir}: {result.accepted} accepted, rejected {result.rejected}")
