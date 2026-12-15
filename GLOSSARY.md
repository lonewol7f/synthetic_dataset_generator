# groundset

Turns source documents into grounded question-answer benchmarks for testing RAG pipelines and prompts.

## Inputs

**Source document**:
A PDF or Markdown file whose content samples are grounded in.
_Avoid_: Context, corpus file, input doc

**Chunk**:
A contiguous passage of one source document, the unit a sample is grounded in.
_Avoid_: Passage, segment, context window

**Seed example**:
A hand-written sample supplied by the user to show the wanted style and to mark questions that already exist. Never grounding text.
_Avoid_: Seed context, example input

## Samples

**Benchmark**:
The exported set of accepted samples, used to evaluate a RAG pipeline or prompt.
_Avoid_: Training set, instruction dataset

**Sample**:
One question, its gold answer and its sample type, grounded in exactly one chunk.
_Avoid_: Row, pair, record, item

**Sample type**:
The kind of question a sample tests: factual, reasoning, false premise or unanswerable.
_Avoid_: Edge case, category, difficulty

**Factual sample**:
A sample whose answer is stated directly in its chunk.

**Reasoning sample**:
A sample whose answer follows from its chunk only through several steps, arithmetic, or conditions and exceptions.
_Avoid_: Multi-hop (reserved for answers spanning several chunks)

**False-premise sample**:
A sample whose question assumes something its chunk contradicts; the gold answer corrects the premise.
_Avoid_: Adversarial, trick question

**Unanswerable sample**:
A sample whose question is on-topic for its chunk but cannot be answered from it; the gold answer says so.
_Avoid_: Negative sample, out-of-scope

**Rejected sample**:
A sample dropped by a pipeline stage, kept with the reason it was dropped.
_Avoid_: Filtered, discarded

**Duplicate**:
A sample whose question means the same as an earlier sample's or a seed example's question, within the same sample type.
_Avoid_: Near-duplicate, collision

**Review decision**:
A person's accept, reject or edit verdict on one sample, recorded apart from the sample itself.
_Avoid_: Label, annotation, approval

## Process

**Run**:
One pass of the pipeline over a set of source documents under one config, with all of its outputs kept together.
_Avoid_: Job, batch, session

## Models

**Generator model**:
The model that writes samples from chunks.

**Eval case**:
A sample with a known right verdict, good or bad, used to measure how often the judge agrees. It comes from a person's hand label or is built from a public dataset. Not a Review decision.
_Avoid_: Test case, ground truth

**Judge model**:
The model that scores samples against their chunk. Ideally a different model from the generator model. It also compares pipeline answers with gold answers.
_Avoid_: Evaluator, grader, critic

**Pipeline answer**:
What the user's RAG pipeline answered to one sample's question.
_Avoid_: Prediction, response, output

**Answer verdict**:
The judge model's correct or not correct for one pipeline answer, with its reason. Not a Review decision, and not an Eval label.
