# Eval data

`make eval` judges these frozen cases and reports how often the judge's verdict matches the label.

- `labels-v1.jsonl`: 24 samples labelled good or bad by hand, blind (the judge's scores were not shown). Two random samples per source document and sample type from one real run. The text of each chunk is kept with its label. Two reasoning samples were changed from good to bad on 2026-12-10, after the judge's rationales showed their answers were wrong, so those two labels are not blind. The reason is in each row's `note`.
- `labels-rejects-v1.jsonl`: the 7 samples the judge rejected in that run, labelled by hand afterwards. Not blind: the judge's verdict was known when labelling.
- `squad-slice-v1.json`: 150 questions from 15 articles of the SQuAD 2.0 dev set (100 answerable, 50 unanswerable, at most 10 per article). `make eval` uses the first 100 by default. Bad cases are built from it: an answerable question with another question's answer, and an answerable question given a declining answer.

## Sources

- SQuAD 2.0 dev set, https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json, CC BY-SA 4.0. File sha256 `80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8`. The slice was cut with a local script (not in the repo) that takes 150 questions, at most 10 per article, in file order; slice sha256 `2ea361e5c6de0f093a802baa9bf81dce1d60847bc019f304242dd0c9c7d897f2`.
- Label texts are excerpts of Wikipedia articles, CC BY-SA 4.0: Sigiriya, Tea production in Sri Lanka, Retrieval-augmented generation (https://en.wikipedia.org/wiki/<title>).
