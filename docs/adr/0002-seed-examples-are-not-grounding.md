# Seed examples are never grounding text

Seed examples set the style of generated samples (as few-shot exemplars) and seed the dedup index so existing questions are not regenerated. They are never used as source content: a sample generated from a seed would have no chunk for the judge to check faithfulness against, which would break the guarantee that every sample is grounded in a source document.
