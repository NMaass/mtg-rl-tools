# S — Beliefs and planning

Generate better choices using fair-information search and exact simulation.

## Essential context

- Baseline beliefs and search can use the existing frozen policy.
- Teacher qualification may be local; broad promotion still needs fresh full games.
- Equal-call and equal-wall-time comparisons answer different questions.

## Tasks

- [S01 — Qualify hidden-world sampling and learned beliefs](tasks/S01.md)
- [S02 — Test bounded conservative search over legal beliefs](tasks/S02.md)
- [S03 — Distill a qualified search teacher through Expert Iteration](tasks/S03.md)
- [S04 — Prototype information-set-consistent local subgame solving](tasks/S04.md)
- [S05 — Learn an exact-simulator query controller](tasks/S05.md)
- [S06 — Build restricted tactical proof and tablebase diagnostics](tasks/S06.md)

## Working rule

Take the current task packet from the coordinator. Read only the relevant contracts and evidence. Post a claim with an artifact, uncertainty and the next decision it changes. Route expert-time requests through H08. A credible negative result is useful; do not keep tuning merely to make a result positive.
