# E — Evaluation

Protect interpretable comparisons, independent evidence and reproducibility.

## Essential context

- Related decisions and branches are clustered within originating games.
- Inspected diagnostics are development evidence, not a sealed final test.
- Observed 70/100 and a population win probability of 70% are different claims.

## Tasks

- [E01 — Predeclare evaluation partitions and interpretable success criteria](tasks/E01.md)
- [E02 — Implement paired, reproducible game evaluation with proper uncertainty](tasks/E02.md)
- [E03 — Create decision diagnostics that measure the important mistakes](tasks/E03.md)
- [E04 — Qualify external baselines and benchmark adapters](tasks/E04.md)
- [E05 — Measure transfer across cards, decks, formats and opponents](tasks/E05.md)
- [E06 — Run a sealed final evaluation for a frozen chosen candidate](tasks/E06.md)
- [E07 — Profile throughput, storage and resumable experiments](tasks/E07.md)
- [E08 — Independently review the evidence before promoting a method](tasks/E08.md)

## Working rule

Take the current task packet from the coordinator. Read only the relevant contracts and evidence. Post a claim with an artifact, uncertainty and the next decision it changes. Route expert-time requests through H08. A credible negative result is useful; do not keep tuning merely to make a result positive.
