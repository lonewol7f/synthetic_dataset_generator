# Status

Newest first. Add a few lines at the top after each change: what was done, what's next, anything blocking.

## 2026-12-05

- **Done (#3, on branch `feat/groundset-v1`):** installable `groundset` package, `make check`, pre-commit hook, model client with Ollama and stub backends (retry once, then `InvalidOutput` with the raw text), YAML config loader. `groundset --help` runs.
- **Done (#4):** `groundset run <folder>`: Markdown to chunks to factual samples to JSONL, in `runs/<run_id>/`. Library entry point is `groundset.run`.
- **Approved:** `run` flags `--config` and `--runs-dir`, config keys `samples_per_chunk` (replaced by `target_samples` and `overgenerate` in #9), `dedup_threshold` and `embedding_model`, the `RejectedSample` fields `sample_id` and `duplicate_of`, and numpy as a declared dependency.
- **Open:** tokens are counted as whitespace words.
- **Done (#5):** dedup within a sample type with `fastembed` (`dedup_threshold` 0.90, `embedding_model` in config); duplicates go to rejected samples with `duplicate_of`. `make eval` does not exist yet (#15), so no before/after eval was run.
- **Done (#6):** judge for factual samples (rubric `judge_factual.v1`, per-criterion thresholds, same-model warning in `RunResult.warnings`). `run` takes a `judge_client`. The export does not carry scores yet (#12). No `make eval` exists to run before and after the new rubric.
- **Done (#7):** every stage is a run-directory function in `groundset.pipeline.stages`; a stage skips when its output exists and `--force` reruns it. CLI commands `ingest`, `generate`, `dedup`, `judge`, `export`; `run` gains `--run-dir` (resume) and `--force`. Stages after `ingest` read the config snapshot in the run directory, and `run --run-dir` resumes with that snapshot. A stage is skipped only when its output is newer than its input, so forcing one stage reruns the later ones. `--run-dir` is approved.
- **Done (#8):** text PDFs are source documents (`pypdf`, no OCR); a page with no text raises `EmptyPageError` naming the file and page. PDF fixtures come from `scripts/make_pdf_fixtures.py`. PDF text goes through the same chunker as Markdown, so a line that starts with `# ` is treated as a heading. Encrypted or corrupt PDFs are not handled yet.
- **Done (#9):** `type_mix` (proportions summing to 1), `target_samples` and `overgenerate` in config; reasoning samples with their own prompt (`reasoning.v1`) and rubric (`judge_reasoning.v1`); `RunResult.achieved_mix` and a warning when a type is more than 10 points below target. No automatic regeneration. Types are factual and reasoning until #13. No `make eval` exists yet (#15), so no before/after eval was run for the new prompt and rubric.
- **Next:** #10, #11, #12.

- **Done:** wrote the process and learnings docs. Settled the v1 design in a grilling session: spec in issue #2, terms in `GLOSSARY.md`, ADR-0001 (benchmark first) and ADR-0002 (seed examples are not grounding). Renamed to `groundset`, since `synthgen` is taken on PyPI. No code yet.
- **Next:** spec #2 is split into tickets #3 to #16 (sub-issues of #2, with blocking links). Start with #3 (skeleton and model client), then #4 (tracer bullet). #15 (`make eval`) needs me to pick and label the fixtures.
- **Open:** pick the fixture documents and the SQuAD 2.0 slice; choose generator and judge models.