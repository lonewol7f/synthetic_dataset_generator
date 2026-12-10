# Process

`uv sync --frozen --all-extras` installs the dependencies at the versions in `uv.lock`. Run `uv run pre-commit install` once after cloning to set up the git pre-commit hook. `uv run groundset --help` lists the CLI commands, and `uv run groundset review RUN_DIR` starts the review UI at `http://localhost:8501`, which stays local to this computer.

Generating and judging with local models needs Ollama running, with the models pulled (`ollama pull <model>`).

`make check` runs every check:

- Ruff lint and format check
- mypy
- pytest with 80% coverage
- `uv build`

`make eval` runs separately because it calls real models on the frozen cases in `eval/` (hand labels and a SQuAD 2.0 slice). It is slower, and with a paid API it needs the key in `.env` and costs a little each run.

`make install-check` builds the wheel and runs `groundset --help` from it through `uvx`. It stays outside `make check` because `uvx` needs the network.

The pre-commit hook runs the format, lint, type and unit test checks on every commit.

## Workflow

1. Work from a GitHub issue (`gh issue list`). For a non-trivial change, write the issue first.
2. Branch from `main`: `feat/…`, `fix/…`, `docs/…`.
3. Make the change with its tests.
4. Run `make check`.
5. Commit using Conventional Commits, such as `feat(dedup): add similarity threshold option`.
6. Update `docs/STATUS.md`, and `docs/LEARNINGS.md` if you learned something.
7. Hand over with what changed, how you checked it, and anything still open.

## Rules

- Add tests with each change, using the sample content in `tests/fixtures/`. Keep real data in `data/` for actual runs.
- Outside a plan, commit each change once you have checked it.
- Run `make check` before you hand work over.
- Let the pre-commit hook run on every commit, and fix what it reports.
- Get a green run by fixing the code. If a rule or threshold looks wrong, stop and ask.
- Report only metrics, benchmark results and labels that come from real runs or real people.
- Ask before adding a dependency, changing a CLI command or flag, or changing the sample schema or export format.
- Models: use a stub model in unit tests. Run `make eval` before and after any change to a prompt, judge rubric, threshold or model, and report both results. If an expected answer or label looks wrong, stop and ask.
- Data: validate every model output against the schema. Keep rejected rows with a reason.
- Judge unanswerable samples with their own rubric.
- Keep `.env`, API keys and private source documents local and gitignored.
- Keep `docs/STATUS.md` up to date.
- Keep commits local. I do the pushing.