from pathlib import Path
from typing import Annotated

import typer

from groundset.config import ConfigError, load_config
from groundset.eval.cases import Case, EvalDataError, load_labels, load_squad_cases
from groundset.eval.evaluate import Agreement, EvalReport, evaluate
from groundset.models.budget import CallBudget, MaxCallsReached
from groundset.models.client import BackendError
from groundset.models.factory import build_client
from groundset.models.printable import printable
from groundset.pipeline.estimate import PROMPT_OVERHEAD_TOKENS, TOKENS_PER_WORD
from groundset.pipeline.gate import gated_models
from groundset.terminal.confirm import ask_before_sending

app = typer.Typer(add_completion=False, help="Check how often the judge agrees with the labels.")

BLIND = "labels-v1.jsonl"
REJECTS = "labels-rejects-v1.jsonl"
SQUAD = "squad-slice-v1.json"


def _agreement_line(name: str, a: Agreement) -> str:
    return (
        f"  {name:<14}{a.agree}/{a.total}"
        f"  accepted bad: {a.accepted_bad}  rejected good: {a.rejected_good}"
        f"  no verdict: {a.no_verdict}"
    )


def _tokens(case: Case) -> int:
    words = len(f"{case.chunk_text} {case.question} {case.answer}".split())
    return PROMPT_OVERHEAD_TOKENS + int(words * TOKENS_PER_WORD)


def _composition(cases: list[Case]) -> str:
    good = sum(case.label == "good" for case in cases)
    return f"{good} good, {len(cases) - good} bad"


def _show(title: str, report: EvalReport) -> None:
    typer.echo(f"\n{title}")
    for sample_type in sorted(report.by_type):
        typer.echo(_agreement_line(sample_type, report.by_type[sample_type]))
    typer.echo(_agreement_line("overall", report.overall))


@app.command()
def main(
    config: Annotated[Path, typer.Option(help="Config naming the judge model.")] = Path(
        "eval/config.yaml"
    ),
    data: Annotated[Path, typer.Option(help="Folder with the labels and the SQuAD slice.")] = Path(
        "eval"
    ),
    squad_limit: Annotated[int, typer.Option(help="How many SQuAD questions to use.")] = 100,
    yes: Annotated[
        bool, typer.Option("--yes", help="Skip the cost and privacy confirmation.")
    ] = False,
    trust_config: Annotated[
        bool,
        typer.Option(
            "--trust-config",
            help="With --yes, also skip it for a custom host or key variable you have checked.",
        ),
    ] = False,
) -> None:
    try:
        loaded = load_config(config)
        sets: list[tuple[str, list[Case]]] = [
            (f"Blind labels ({BLIND})", load_labels(data / BLIND)),
            (f"Judge rejections ({REJECTS}, not blind)", load_labels(data / REJECTS)),
            (
                f"SQuAD 2.0 (first {squad_limit} questions of {SQUAD})",
                load_squad_cases(data / SQUAD, squad_limit),
            ),
        ]
        total = sum(len(cases) for _, cases in sets)
        judge = loaded.judge
        gated = gated_models([("judge", judge)])
        if gated:
            tokens = sum(_tokens(case) for _, cases in sets for case in cases)
            typer.echo(f"This run makes about {total} judge calls and ~{tokens} tokens")
            typer.echo("(a rough estimate; retries are not counted). Sample text is sent to:")
            ask_before_sending(gated, yes=yes, trust_config=trust_config)
        client = build_client(judge).with_budget(CallBudget(loaded.max_calls))
        typer.echo(f"Judge: {printable(judge.model)}")
        for title, cases in sets:
            _show(f"{title}: {_composition(cases)}", evaluate(cases, loaded, client))
    except (ConfigError, EvalDataError, BackendError, MaxCallsReached) as err:
        # Only these two are laid out over several lines; a newline elsewhere came from outside.
        multiline = isinstance(err, ConfigError | EvalDataError)
        typer.echo(printable(str(err), keep_newlines=multiline), err=True)
        raise typer.Exit(1) from err
