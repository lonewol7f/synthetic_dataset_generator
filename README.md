# groundset

Turn PDFs and Markdown into a grounded QA benchmark for testing RAG pipelines and prompts, on an ordinary laptop. It generates samples of four types (factual, reasoning, false-premise and unanswerable), drops duplicates, has a separate judge model score each one, and exports JSONL, CSV, Parquet or a Hugging Face `datasets` folder. Every rejected sample is kept with its reason.

Pipeline: ingest, chunk, generate, validate, dedup, judge, review, export. No fine-tuning.

## Install

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). From a clone of this repository:

```bash
uv sync --frozen --no-dev
```

```bash
source .venv/bin/activate
```

This installs the exact dependency versions in `uv.lock`, checked against their hashes. groundset is not on PyPI yet.

Optional extras: `review` (the review app), `parquet` and `hf` (those export formats). Name every one you want in the same command, because `uv sync` removes the ones you leave out:

```bash
uv sync --frozen --no-dev --extra review --extra parquet
```

## Quick start with Ollama

Install [Ollama](https://ollama.com), pull a model, and write `groundset.yaml`:

```bash
ollama pull gemma4:e2b-it-qat
```

```yaml
generator: {provider: ollama, model: "gemma4:e2b-it-qat"}
judge: {provider: ollama, model: "gemma4:e2b-it-qat"}
target_samples: 20
type_mix: {factual: 0.4, reasoning: 0.2, false_premise: 0.2, unanswerable: 0.2}
```

Using the same model as generator and judge works, but the judge may favour its own output, and groundset warns about it. Then run every stage on a folder of `.md` and `.pdf` files:

```bash
groundset run ./docs --config groundset.yaml
```

The run lives in `runs/<run id>/`. The benchmark is `export/benchmark.jsonl`; rejected samples with their reasons are in `rejected.jsonl`. Run a single stage, or resume, with the stage commands on a run directory:

```bash
groundset ingest runs/RUN ./docs --config groundset.yaml
groundset generate runs/RUN
groundset dedup runs/RUN
groundset judge runs/RUN
groundset export runs/RUN --format csv
```

Stages that already finished are skipped. `--force` on a stage command reruns that stage and everything after it; on `run` it reruns every stage. `groundset run ./docs --run-dir runs/RUN` resumes a run. Text PDFs only: a page without extractable text stops the run and names the file and page, since there is no OCR.

## Config

| Key | Meaning |
|---|---|
| `generator`, `judge` | Model each: `provider` (`ollama` or `openai`), `model`, optional `host`, `api_key_env`. A `host` must start with `https://`; `http://` is allowed only for this computer (`localhost`, `127.0.0.0/8`, `::1`). Optional `temperature`: the judge defaults to 0 so verdicts repeat, the generator keeps the model default, and `temperature: null` gives the judge its model default (some hosted reasoning models require it). Ollama only: `think: false` turns off a thinking model's reasoning. |
| `type_mix` | Share of each sample type, summing to 1 (default all factual). |
| `target_samples`, `overgenerate` | How many samples to aim for, and the extra share generated to cover rejections (default 50 and 1.25). |
| `judge_thresholds` | Minimum score (1 to 5) per criterion; default 4. A sample fails on any single criterion. |
| `dedup_threshold` | Cosine similarity at or above which a sample's question counts as a duplicate (default 0.90), compared within one sample type. |
| `chunk_token_cap` | Maximum chunk size in words (default 400). |
| `seed_file` | JSONL of seed examples (`question`, `answer`, `sample_type`). They set the style, are never grounding text, and generated samples that duplicate one are dropped. |
| `export_formats` | `jsonl` (always written), `csv`, `parquet`, `hf`. |
| `max_calls` | Hard cap on model calls per command. |
| `embedding_model` | Local embedding model for dedup (runs on CPU). It is downloaded once into `~/.cache/groundset`, or `$XDG_CACHE_HOME/groundset`. |

## Providers and the cost gate

`provider: openai` works with any OpenAI-compatible host, such as OpenAI itself or a hosted open model. Set `host` and put the key in the environment variable named by `api_key_env` (default `OPENAI_API_KEY`); never put the key in the config.

Before the first call to a non-Ollama provider, or to any model on another computer (a `host` that is not `localhost`, `127.0.0.0/8` or `::1`), `run`, `generate` and `judge` print the estimated calls and tokens, the host that will receive your document text and the name of the variable that supplies the key, and ask to continue. The estimate is rough, and the gate lives in the command line only: calling `groundset.run` from Python sends text without asking.

`--yes` skips the question when every such model uses the default key variable and the default host or one on this computer. A custom host or `api_key_env` is asked about even with `--yes`, so check both in a config you did not write. Once you have, `--yes --trust-config` skips the question:

```bash
groundset run docs/ --yes --trust-config
```

Requests to a model on this computer never go through a proxy; others follow your proxy settings.

An Ollama server on another computer is never a default host, so it needs both flags too. `python -m groundset.eval` follows the same rules.

## Review

Needs the `review` extra (see Install).

```bash
groundset review runs/RUN
```

Opens a local app (`http://localhost:8501`, reachable only from this computer under a local host name; a run directory that has its own `.streamlit/` folder is refused) showing each judged sample with its chunk and the judge's scores. Accept, reject (with a reason) or edit; decisions are saved apart from the judge's output and applied at export, which also lists rejected samples and your reason in `rejected.jsonl`.

## Export

`groundset export` writes accepted samples as JSONL, CSV, Parquet (extra `parquet`) or a Hugging Face `datasets` folder (extra `hf`, saved locally, nothing is pushed). Each sample carries its source document, chunk id and `meta` with the generator and judge models, prompt and rubric versions, the judge's scores and rationales, and the review decision. In CSV, Parquet and the Hugging Face folder, `meta` is one JSON string column. In CSV only, a cell that starts with `=`, `+`, `-`, `@`, a tab or a carriage return gets a leading `'`, so a spreadsheet shows it as text instead of running it as a formula.

## Limits

English only: prompts and rubrics are English, and the default dedup embedding model is English, so other languages can get silently weak dedup. Other languages are not tested. Text PDFs only. The judge is a model, so its verdicts are not ground truth; `make eval` (from a clone, with Ollama running) measures how often it agrees with hand labels and a SQuAD 2.0 slice. See `docs/STATUS.md` for the latest numbers.

## Development

`uv sync --frozen --all-extras`, then `make check`. See `docs/PROCESS.md`.
