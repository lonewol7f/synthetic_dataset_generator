import typer

app = typer.Typer(
    name="groundset",
    help="Turn PDFs and Markdown into grounded QA benchmarks for RAG pipelines and prompts.",
    no_args_is_help=True,
)


@app.callback()
def main() -> None:
    """Grounded QA benchmark generator."""
