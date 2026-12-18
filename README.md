# groundset

[![check](https://github.com/lonewol7f/synthetic_dataset_generator/actions/workflows/check.yml/badge.svg)](https://github.com/lonewol7f/synthetic_dataset_generator/actions/workflows/check.yml)

**Turn your documents into a test set for your RAG pipeline, using local models on a laptop.**

You can't tell whether a retrieval pipeline is any good without questions that have known answers, and writing them by hand is slow. groundset reads PDFs and Markdown, writes question-answer pairs grounded in them, has a second model judge each one, lets you review the survivors, and exports a benchmark. Then `groundset score` marks your pipeline's answers against it.

It makes four kinds of question, because a pipeline that only gets easy lookups right will still fail its users:

| Sample type | What it tests |
|---|---|
| Factual | Can the pipeline find a fact stated in the text? |
| Reasoning | Can it combine facts, count, or apply a condition? |
| False premise | Does it correct a wrong assumption, or play along? |
| Unanswerable | Does it admit the text doesn't say, or make something up? |

```mermaid
flowchart LR
    A[PDF / Markdown] --> B[ingest and chunk]
    B --> C[generate<br/>generator model]
    C --> D[validate and dedup<br/>embeddings]
    D --> E[judge<br/>second model]
    E --> F[review<br/>you]
    F --> G[export<br/>JSONL, CSV, Parquet, HF]
    D -. rejected, with reason .-> R[rejected.jsonl]
    E -.-> R
    F -.-> R
```

## Example output

From a real run on [a made-up library handbook](examples/docs/library-handbook.md), with `gemma4:e2b-it-qat` writing and `qwen3:4b` judging. 20 samples were generated; the judge accepted 14.

| Type | Question | Gold answer |
|---|---|---|
| Factual | What is the daily fine for a late film? | A late film costs 1 dollar a day. |
| Reasoning | If a student drops a book at the return slot at 8:30 am on a Wednesday, based on the library's return policy, on what specific date will that drop be counted as returned? | Tuesday, because items dropped before 9 am count as returned the day before. *(shortened)* |
| False premise | Can adults borrow a maximum of 6 items at a single time? | No, the text states that adults may borrow up to 12 items at a time. |
| Unanswerable | What is the procedure a member must follow if they are late returning an item, but the item is less than 60 days overdue? | The text does not describe the procedure for items that are less than 60 days late. |

**What the judge caught.** The generator offered *"What is the maximum number of items that an adult may borrow at one time?"* as unanswerable. The judge rejected it, quoting the sentence that says adults may borrow up to 12.

**What it missed.** It accepted a reasoning answer saying that a member whose lost book turns up pays only the 5 dollar handling fee. The answer forgets the late fine. This is why there is a review step.

## Review before you export

A local app shows each accepted sample next to its source text and the judge's reasons. Accept, edit, or reject with a reason.

<img src="docs/images/review-app.png" alt="The review app showing a reasoning question, its answer, the source chunk and the judge's score for each criterion" width="600">

## How far can you trust the judge?

An LLM judge is only useful if you know how often it's wrong, so `make eval` measures it against labelled cases. Current results with `qwen3:4b`:

| Eval set | Judge agrees with the label |
|---|---|
| [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) slice, factual | 119 of 125 (95%) |
| SQuAD 2.0 slice, unanswerable | 83 of 100 (83%) |
| Samples labelled by hand (all four types) | 20 of 24 |

These figures measure the rubrics that judge generated samples. They do not cover scores from `groundset score`, which use other rubrics. No agreement figure exists for those yet.

The hand-labelled set is small, so read it as a smoke test. Full history is in [docs/STATUS.md](docs/STATUS.md); data sources are in [eval/SOURCES.md](eval/SOURCES.md).

### A bug the eval found

The unanswerable judge first agreed with only **43 of 100** labels. It accepted 57 of 63 answerable questions as unanswerable: if the gold answer said "the text doesn't say", the judge believed it.

The new rubric tells the judge to search the text for an answer *before* reading the gold answer, and the reply format makes it write its reasoning before its score. In the run that tested the change, agreement went to **83 of 100** and wrongly accepted questions fell from 57 to 5. The cost: it rejected 12 of 37 genuinely unanswerable questions, which for a benchmark is the cheaper mistake. The rubric was developed on SQuAD questions that the eval does not score.

## Engineering notes

- **Resumable.** Every stage writes to a run directory, so an interrupted run continues without repeating model calls.
- **Traceable.** Each sample records its source chunk, both models, prompt and rubric versions, scores and review decision.
- **Careful with your data.** The command line asks before sending your text to another computer. Document text is fenced off as data in prompts. See the [security review](docs/security/review-2026-12-10.md) and what was fixed.
- **Tested.** Over 200 tests, strict type checking, and a stub model so the suite needs no LLM.

## Install

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). From a clone of this repository:

```bash
uv sync --frozen --no-dev --extra review
```

```bash
source .venv/bin/activate
```

This installs the exact dependency versions in `uv.lock`, checked against their hashes. groundset is not on PyPI yet.

Optional extras: `review` (the review app), `parquet` and `hf` (those export formats). Name every one you want in the same command, because `uv sync` removes the ones you leave out.

## Quick start

Install [Ollama](https://ollama.com) and pull the two models:

```bash
ollama pull gemma4:e2b-it-qat
```

```bash
ollama pull qwen3:4b
```

Run the example from above (your questions will differ, since the generator is not deterministic):

```bash
groundset run examples/docs --config examples/groundset.yaml
```

To use your own documents, point it at a folder of `.md` and `.pdf` files. The config is a few lines ([examples/groundset.yaml](examples/groundset.yaml)):

```yaml
generator: {provider: ollama, model: "gemma4:e2b-it-qat"}
judge: {provider: ollama, model: "qwen3:4b", think: false}
target_samples: 16
type_mix: {factual: 0.25, reasoning: 0.25, false_premise: 0.25, unanswerable: 0.25}
```

The run lives in `runs/<run id>/`. The benchmark is `export/benchmark.jsonl`; rejected samples with their reasons are in `rejected.jsonl`. Run a single stage, or resume, with the stage commands on a run directory:

```bash
groundset ingest runs/RUN ./docs --config groundset.yaml
groundset generate runs/RUN
groundset dedup runs/RUN
groundset judge runs/RUN
groundset export runs/RUN --format csv
```

`ingest` is skipped once the chunks exist, so a changed document or seed file needs a new run or `--force` on `run`, and a changed config needs a new run or `--force` on `run` together with `--config` (the config you pass is then saved as the run's settings). Without `--force` a resumed run keeps the settings saved in its directory, also when you pass `--config`. Every later finished stage is skipped while the run directory files it reads have the same contents as when it ran; file dates do not matter, and an interrupted `generate` or `judge` continues only under the same rule. Changed review decisions change the next export. `--force` on a stage command does that stage again, and the later stages run again only if its output changed; `--force` on `run` does every stage again. `groundset run ./docs --run-dir runs/RUN` resumes a run. Text PDFs only: a page without extractable text stops the run and names the file and page, since there is no OCR.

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
| `max_calls` | Hard cap on model calls per command, `score` included. |
| `retrieval_overlap` | For `score` with `retrieved` passages: a passage counts as the source text when at least this share of the shorter text's five-word sequences also occur in the longer one. The two texts are the passage and the sample's chunk. Above 0 and at most 1 (default 0.5). |
| `embedding_model` | Local embedding model for dedup (runs on CPU). It is downloaded once into `~/.cache/groundset`, or `$XDG_CACHE_HOME/groundset`. |

## Providers and the cost gate

`provider: openai` works with any OpenAI-compatible host, such as OpenAI itself or a hosted open model. Set `host` and put the key in the environment variable named by `api_key_env` (default `OPENAI_API_KEY`); never put the key in the config.

Before the first call to a non-Ollama provider, or to any model on another computer (a `host` that is not `localhost`, `127.0.0.0/8` or `::1`), `run`, `generate`, `judge` and `score` print the estimated calls and tokens, the host that will receive your document text and the name of the variable that supplies the key, and ask to continue. `score` also sends your pipeline's answers. The estimate is rough, and the gate lives in the command line only: calling `groundset.run` from Python sends text without asking. Calling `groundset.score` from Python sends document text and your pipeline's answers without asking too.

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

## Score your pipeline

The benchmark is useful once you run your own pipeline on it. Ask your pipeline each question and write its answers to a JSONL file. This example reads the benchmark from the Quick start run. Swap your own pipeline in for `my_pipeline`:

```python
import json

with open("runs/RUN/export/benchmark.jsonl", encoding="utf-8") as benchmark:
    with open("answers.jsonl", "w", encoding="utf-8") as answers:
        for line in benchmark:
            sample = json.loads(line)
            answer, passages = my_pipeline(sample["question"])
            record = {
                "id": sample["id"],
                "question": sample["question"],
                "answer": answer,
                "retrieved": passages,
            }
            answers.write(json.dumps(record) + "\n")
```

Each line needs `id`, `question` and `answer`. Copy `question` unchanged: `groundset score` refuses an answer whose question differs from the benchmark's. `retrieved` is a list of the passages your pipeline found, as plain strings. It can be left out. If your pipeline retrieved nothing, use `[]`.

Then score the answers. The judge model in the config marks each pipeline answer against the gold answer and the source text. Use the Quick start config, or any other full groundset config, such as the run's own `runs/RUN/config.yaml`. `score` calls only the `judge`, but the file still needs a `generator`:

```bash
groundset score runs/RUN/export/benchmark.jsonl answers.jsonl --config examples/groundset.yaml
```

`--config` defaults to `groundset.yaml` in the current folder. The command checks both files before it calls a model, so a mistake costs nothing. It exits 0 whatever the score. A sample with no answer, or a blank one, counts as not correct and costs no call.

The printed result looks like this. The numbers are made up, to show the layout:

```
Correct answers (judge: qwen3:4b)
  factual        5/6    83%
  reasoning      4/6    67%
  false_premise  3/6    50%
  unanswerable   5/6    83%
  overall       17/24   71%   missing: 1  no verdict: 0
Source text retrieved: 15/18 (83%)
  Wrong answers with the source text: 3, without it: 2
Failures: answers.score/failures.md
```

`missing` counts samples with no answer. `no verdict` counts samples where the judge gave no valid reply twice; they are left out of the percentage. The two `Source text retrieved` lines appear only when at least one answers line has `retrieved`, and they leave out unanswerable samples. `retrieval_overlap` in the [config](#config) sets how much of the text must match.

The output goes in a folder beside the answers file, named after it (`answers.jsonl` gives `answers.score/`). Use `--out` to choose another folder.

- `verdicts.jsonl` has one answer verdict per sample: the sample id and type, the pipeline answer, the verdict, the judge's reason, the judge model and the rubric version.
- `failures.md` lists the samples that were not correct or had no answer, grouped by sample type, with the question, gold answer, pipeline answer, reason and source document.

An interrupted score continues where it stopped, and a finished one makes no model calls, as long as the benchmark file, the answers file and the judge settings (provider, model, host, think and temperature) have the same contents as when the verdicts were made. File dates do not matter. Any other change to the config keeps the verdicts, and raising `max_calls` continues a score that stopped at the limit. If a file or a judge setting has changed, or you pass `--force`, every sample is judged again.

A score is the judge's opinion, not a measurement. To check it, read about 20 verdicts in `verdicts.jsonl`, some of each sample type. Look up each verdict's `id` in `benchmark.jsonl` and compare the pipeline answer with its `question`, `answer` and `chunk_text`. Include verdicts marked `correct`, since `failures.md` does not list those. See whether you agree with the reasons. A match on the source text is not proof that the passage held the answer.

## Limits

English only: prompts and rubrics are English, and the default dedup embedding model is English, so other languages can get silently weak dedup. Other languages are not tested. Text PDFs only. The judge is a model, so its verdicts are not ground truth; `make eval` (from a clone, with Ollama running) measures how often it agrees with hand labels and a SQuAD 2.0 slice. See [the results above](#how-far-can-you-trust-the-judge).

## Development

`uv sync --frozen --all-extras`, then `make check`. See `docs/PROCESS.md`.

## License

[MIT](LICENSE)
