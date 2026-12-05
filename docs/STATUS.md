# Status

Newest first. Add a few lines at the top after each change: what was done, what's next, anything blocking.

## 2026-12-05

- **Done:** wrote the process and learnings docs. Settled the v1 design in a grilling session: spec in issue #2, terms in `GLOSSARY.md`, ADR-0001 (benchmark first) and ADR-0002 (seed examples are not grounding). Renamed to `groundset`, since `synthgen` is taken on PyPI. No code yet.
- **Next:** spec #2 is split into tickets #3 to #16 (sub-issues of #2, with blocking links). Start with #3 (skeleton and model client), then #4 (tracer bullet). #15 (`make eval`) needs me to pick and label the fixtures.
- **Open:** pick the fixture documents and the SQuAD 2.0 slice; choose generator and judge models.