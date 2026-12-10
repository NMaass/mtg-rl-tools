# L — RL and credit

Isolate reward propagation, critic quality, population effects and scaling.

## Essential context

- Mechanical decision count can distort apparent strategic horizon.
- More optimizer steps are not more independent experience.
- Privileged critic information must never enter the actor.

## Tasks

- [L01 — Audit long-horizon credit and the decision clock](tasks/L01.md)
- [L02 — Compare GAE with action-value credit and VRPO-style backups](tasks/L02.md)
- [L03 — Test training-only privileged critics with a clean actor boundary](tasks/L03.md)
- [L04 — Build an opponent population and separate exploitation from robustness](tasks/L04.md)
- [L05 — Measure experience, optimization and compute scaling separately](tasks/L05.md)

## Working rule

Take the current task packet from the coordinator. Read only the relevant contracts and evidence. Post a claim with an artifact, uncertainty and the next decision it changes. Route expert-time requests through H08. A credible negative result is useful; do not keep tuning merely to make a result positive.
