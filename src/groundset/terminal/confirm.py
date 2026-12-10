"""The question both command lines ask before document text is sent to a gated model."""

import typer

from groundset.pipeline.gate import GatedModel, may_skip_question

YES_NOT_ENOUGH = (
    "--yes does not cover a custom host or key variable. If you have checked\n"
    "them, add --trust-config."
)


def ask_before_sending(gated: list[GatedModel], *, yes: bool, trust_config: bool) -> None:
    """List where the text goes, then exit unless `--yes` covers it or the user agrees."""
    for model in gated:
        typer.echo(f"  {model.describe()}")
    if may_skip_question(gated, yes=yes, trust_config=trust_config):
        return
    if yes:
        typer.echo(YES_NOT_ENOUGH)
    try:
        confirmed = typer.confirm("Continue?")
    except typer.Abort:
        confirmed = False
    if not confirmed:
        typer.echo("No model calls were made.")
        raise typer.Exit(1)
