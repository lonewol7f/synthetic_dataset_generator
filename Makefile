.PHONY: check lint typecheck test build eval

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
