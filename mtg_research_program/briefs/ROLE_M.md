# M — Semantics and strategy

Learn compositional rules, conditional plans and resource values.

## Essential context

- Expert explanations are hypotheses with conditions and exceptions.
- Auxiliary concepts are distinct from the game’s reward objective.
- Synthetic tactical success needs transfer checks in natural games.

## Tasks

- [M01 — Audit card-semantics coverage and define an executable rules representation](tasks/M01.md)
- [M02 — Train on executable semantic contrasts and measure compositional transfer](tasks/M02.md)
- [M03 — Learn conditional strategic concepts and resource values](tasks/M03.md)
- [M04 — Compare reward shaping with auxiliary concepts and terminal objectives](tasks/M04.md)
- [M05 — Build an automatic curriculum from verified model failures](tasks/M05.md)
- [M06 — Learn interruptible strategic options without removing legal choices](tasks/M06.md)

## Working rule

Take the current task packet from the coordinator. Read only the relevant contracts and evidence. Post a claim with an artifact, uncertainty and the next decision it changes. Route expert-time requests through H08. A credible negative result is useful; do not keep tuning merely to make a result positive.
