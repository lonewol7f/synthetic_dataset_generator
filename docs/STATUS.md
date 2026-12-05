# Status

Newest first. Add a few lines at the top after each change: what was done, what's next, anything blocking.

## 2026-12-05

- **Done (#3, on branch `feat/groundset-v1`):** installable `groundset` package, `make check`, pre-commit hook, model client with Ollama and stub backends (retry once, then `InvalidOutput` with the raw text), YAML config loader. `groundset --help` runs.
- **Done (#4):** `groundset run <folder>`: Markdown to chunks to factual samples to JSONL, in `runs/<run_id>/`. Library entry point is `groundset.run`.
- **Open:** `run` adds `--config` and `--runs-dir`, and config adds `samples_per_chunk`; none are in the spec, so they need approval. Tokens are counted as whitespace words.
- **Next:** #5 (dedup).

- **Done:** wrote the process and learnings docs. Settled the v1 design in a grilling session: spec in issue #2, terms in `GLOSSARY.md`, ADR-0001 (benchmark first) and ADR-0002 (seed examples are not grounding). Renamed to `groundset`, since `synthgen` is taken on PyPI. No code yet.
- **Next:** spec #2 is split into tickets #3 to #16 (sub-issues of #2, with blocking links). Start with #3 (skeleton and model client), then #4 (tracer bullet). #15 (`make eval`) needs me to pick and label the fixtures.
- **Open:** pick the fixture documents and the SQuAD 2.0 slice; choose generator and judge models.