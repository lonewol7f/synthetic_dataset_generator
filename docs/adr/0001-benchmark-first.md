# Benchmark first, no instruction-pair output

The tool produces grounded QA benchmarks for evaluating RAG pipelines and prompts, not instruction pairs for training. Every sample is grounded in one chunk and judged for faithfulness to it, and the sample schema, judge rubrics and export are built around that. An instruction-pair export can be added later as another view of the same samples, but generation and judging will not loosen grounding to serve it.
