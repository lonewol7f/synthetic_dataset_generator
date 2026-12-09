.PHONY: check lint typecheck test build eval install-check

check: lint typecheck test build

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy

test:
	uv run pytest

build:
	uv build

# Real models, slow; not part of `check`. Needs Ollama running with the judge model pulled.
eval:
	uv run python -m groundset.eval

# Builds the wheel and runs it through uvx. Needs network (uvx fetches the dependencies).
install-check: build
	uvx --from "$$(ls -t dist/*.whl | head -1)" groundset --help
