# groundset

A Python CLI and library that turns PDFs and Markdown into grounded QA benchmarks for testing RAG pipelines and prompts. It generates factual, reasoning, false-premise and unanswerable samples using local models (Ollama) or OpenAI-compatible APIs, drops duplicates with sentence embeddings, scores samples with an LLM judge, and exports to JSONL, CSV, Parquet or Hugging Face `datasets`. Seed examples set the style; they are never grounding text. A lightweight Streamlit UI lets you review samples before export. No fine-tuning.

Pipeline: ingest -> chunk -> generate -> validate -> dedup -> judge -> review -> export

Read `docs/LEARNINGS.md` at the start of every session.

## Docs

- `docs/CODE_STANDARDS.md`: how to write code
- `docs/PROCESS.md`: commands, workflow and rules
- `docs/STATUS.md`: what's done and what's next
- `docs/LEARNINGS.md`: lessons from past sessions
- `GLOSSARY.md`: domain terms; use them in code and docs
- `docs/adr/`: recorded decisions

## Agent skills

### Issue tracker

Issues live in GitHub Issues (via the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Domain docs

Single-context: one `GLOSSARY.md` + `docs/adr/` at the repo root. See `docs/agents/domain.md`.

## Code Organization

Organize source code by domain/feature rather than placing unrelated modules directly in the source root.
