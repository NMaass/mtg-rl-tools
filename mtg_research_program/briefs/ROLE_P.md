# P — Policy learning

Test whether trustworthy decisions can improve a compact policy.

## Essential context

- The old five demonstrations are a small trajectory sample, not hundreds of independent games.
- Keep the unchanged compact scorer as a control.
- Pass accuracy and imitation fit do not establish game-playing strength.

## Tasks

- [P01 — Freeze compact policy and frequency sanity baselines](tasks/P01.md)
- [P02 — Establish an exact-data imitation learning curve](tasks/P02.md)
- [P03 — Compare candidate scoring with a factorized pointer policy](tasks/P03.md)
- [P04 — Learn routine actions and detect strategically important exceptions](tasks/P04.md)
- [P05 — Run batched student-state expert correction](tasks/P05.md)
- [P06 — Compare action labels, acceptable sets and preference learning](tasks/P06.md)
- [P07 — Screen conservative offline improvement after imitation](tasks/P07.md)
- [P08 — Compare specialists, shared adapters and strategic mixtures](tasks/P08.md)

## Working rule

Take the current task packet from the coordinator. Read only the relevant contracts and evidence. Post a claim with an artifact, uncertainty and the next decision it changes. Route expert-time requests through H08. A credible negative result is useful; do not keep tuning merely to make a result positive.
