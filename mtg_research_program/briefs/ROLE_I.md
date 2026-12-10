# I — State and action interfaces

Make legal information and all supported strategic choices available to the actor.

## Essential context

- Audit each deployed input path, not only one exported representation.
- Legally remembered facts are distinct from hypothetical simulation results.
- Action grammar changes must preserve timing, payments and joint probability semantics.

## Tasks

- [I01 — Audit the actual deployed actor observation](tasks/I01.md)
- [I02 — Represent legally known history and distinguish real from imagined facts](tasks/I02.md)
- [I03 — Test hidden-information and encoding invariance](tasks/I03.md)
- [I04 — Expose a complete structured action grammar](tasks/I04.md)
- [I05 — Compress forced events without changing the game](tasks/I05.md)
- [I06 — Measure action frequency, information content and decision horizons](tasks/I06.md)

## Working rule

Take the current task packet from the coordinator. Read only the relevant contracts and evidence. Post a claim with an artifact, uncertainty and the next decision it changes. Route expert-time requests through H08. A credible negative result is useful; do not keep tuning merely to make a result positive.
