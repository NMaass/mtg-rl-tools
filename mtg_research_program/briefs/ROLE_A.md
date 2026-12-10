# A — Architecture

Test memory, repeated computation and planning mechanisms independently.

## Essential context

- Memory across decisions is different from loops within a decision.
- More loops and stable logits do not guarantee correctness.
- Exact simulation remains the default; latent models need a concrete scoped hypothesis.

## Tasks

- [A01 — Add persistent memory of legally available history](tasks/A01.md)
- [A02 — Compare shared-depth reasoning at one, two, four, and eight loops](tasks/A02.md)
- [A03 — Isolate deep supervision, depth extrapolation, and overthinking](tasks/A03.md)
- [A04 — Learn adaptive halting and allocation of reasoning compute](tasks/A04.md)
- [A05 — Qualify a bounded LLM as a diagnostic or intermittent teacher](tasks/A05.md)
- [A06 — Test a bounded latent dynamics or predictive-representation hypothesis](tasks/A06.md)

## Working rule

Take the current task packet from the coordinator. Read only the relevant contracts and evidence. Post a claim with an artifact, uncertainty and the next decision it changes. Route expert-time requests through H08. A credible negative result is useful; do not keep tuning merely to make a result positive.
