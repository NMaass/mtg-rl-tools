# Knowledge-board index

Messages retain their original evidence status. See individual JSON posts for exact fields and source links.

## SEED-001 — Later DraftZero work changes the baseline comparison

source_reported · Research synthesis · Tasks: D05, R01, E04

The later imitation report and current repository warrant inspection alongside the older experiment page. Artifact availability and benchmark qualifications must be checked separately.

**Limitations:** Public author reports; no local reproduction.

**Consequence:** Pin the relevant release and qualify the available assets.

- [Source](https://github.com/danieljbrooks/draft-zero)
- [Source](https://github.com/danieljbrooks/draft-zero/blob/main/docs/019-imitation-learning-report.md)

## SEED-002 — A matching turn endpoint need not identify the original decision

inference · Research synthesis · Tasks: R01, R02, R03

Several legal histories may explain one turn summary. Reconstruction-compatible choices and expert-endorsed choices are different label types.

**Limitations:** Fidelity and ambiguity still need measurement on exact traces.

**Consequence:** Run the erase-and-reconstruct calibration and fresh confirmation protocol.

- [Source](https://github.com/danieljbrooks/draft-zero/blob/v0.1.0/src/draftzero/gameplay/turnreplay.py)

## SEED-003 — A decision-oriented Arena parser is a concrete starting point

source_reported · Research synthesis · Tasks: D02, D04, R04

DraftZero includes a tagged raw-log parser; compare it with the readable game extractor on one voluntarily supplied capture.

**Limitations:** A parser implementation is not proof of complete current-client coverage.

**Consequence:** Preserve raw logs and report request/response and state gaps before scaling collection.

- [Source](https://github.com/danieljbrooks/draft-zero/blob/v0.1.0/src/draftzero/gameplay/arena.py)
- [Source](https://github.com/gmfricke/MTGArena_Game_Extractor)

## SEED-004 — Normalized public replay data is available for sampling

source_reported · Research synthesis · Tasks: D01, D05, R05

The TrevorJS corpus packages public 17Lands records into normalized Parquet tables. Its card and displayed sample are useful discovery evidence.

**Limitations:** The bulk corpus has not been downloaded; reformatting does not restore missing decisions.

**Consequence:** Inspect selected schema and provenance before choosing training targets.

- [Source](https://huggingface.co/datasets/TrevorJS/17lands-corpus)

## SEED-005 — Mage-bench logs are correction candidates rather than expert labels

source_reported · Research synthesis · Tasks: D06, H03, A05

Mage-bench documents model trajectories and the limitations of its gameplay and automatic analysis.

**Limitations:** Actor-view construction and independent strategic judgment are still required.

**Consequence:** Use qualified model mistakes in a blind review queue.

- [Source](https://mage-bench.com/docs/about/)
- [Source](https://github.com/GregorStocks/mage-bench/blob/master/doc/architecture.md)

## SEED-006 — Looped policy computation has direct research precedent

source_reported · Research synthesis · Tasks: A02, A03, A04

Looped Actor studies shared-depth policy computation; it is a relevant implementation and control reference.

**Limitations:** Its reported domains do not demonstrate MTG performance.

**Consequence:** Compare memory and repeated computation separately with matched practical budgets.

- [Source](https://arxiv.org/abs/2609.37432)
