# Pauper checkpoint shortlist

47 selected files from 1,648 local .pt artifacts. Download individual PyTorch files below or clone the repository for the full collection (about 2.6 GiB unpacked). The incumbent remains the reference. No candidate has established a win rate over 70%.

The routed residual had the highest standard development score and tied on a second matrix. Learned timing led on both matrices. Both results remain uncertain. The historical 119-win record used different settings and a checkpoint path whose contents changed.

Each row reports wins in 200 games against Basilisk 3. Replication shows candidate wins versus reference wins on a separate 200-game matrix where available. Replications can use different deal sets. A dash means no linked replication. Tied filenames appear in the manifest.

[Selected checkpoints](selected.tsv) · [Comparisons including controls](comparisons.tsv) · [All source files](inventory.tsv)

## Reference

| Approach | Wins | Rate | Replication | Source | Tied alternatives |
|---|---:|---:|---|---|---:|
| [Incumbent](reference/incumbent.pt) | 113 | 56.5% | — | P08/w4b_migrated_base_bank.pt | 0 |

## Development

| Approach | Wins | Rate | Replication | Source | Tied alternatives |
|---|---:|---:|---|---|---:|
| [Routed action residual](development/routed-action-residual.pt) | 120 | 60.0% | 106 vs 106 | P06/w5/routed.pt | 0 |
| [First disagreement routing](development/first-disagreement-routing.pt) | 118 | 59.0% | 103 vs 104 | M06/w149/context.pt | 0 |
| [Learned timing](development/learned-timing.pt) | 118 | 59.0% | 114 vs 110 | M05/w17/memory.pt | 0 |
| [Expert disagreement](development/expert-disagreement.pt) | 116 | 58.0% | — | A01/w26/snapshot.pt | 0 |
| [Matched reinforcement learning](development/matched-reinforcement-learning.pt) | 115 | 57.5% | 106 vs 107 | L02/w15/matched.pt | 0 |
| [Opening and mulligan](development/opening-and-mulligan.pt) | 115 | 57.5% | — | A06/w5/opening_kernel.pt | 0 |
| [Action calibration](development/action-calibration.pt) | 114 | 57.0% | — | M05/w16/calibrated.pt | 0 |
| [Checkpoint portfolio](development/checkpoint-portfolio.pt) | 114 | 57.0% | — | P08/w8/deck.pt | 0 |
| [Contrastive action scoring](development/contrastive-action-scoring.pt) | 114 | 57.0% | 105 vs 108 | M06/w65/full.pt | 1 |
| [Evolutionary league](development/evolutionary-league.pt) | 114 | 57.0% | — | P08/w12/league.pt | 0 |
| [Priority and response](development/priority-and-response.pt) | 114 | 57.0% | 105 vs 108 | M06/w133/wait.pt | 0 |
| [Specialist fine-tuning](development/specialist-fine-tuning.pt) | 114 | 57.0% | — | P08/w4pilot/selected.pt | 0 |
| [Cast and follow-up](development/cast-and-follow-up.pt) | 113 | 56.5% | — | M06/w73/nested.pt | 0 |
| [Combat](development/combat.pt) | 113 | 56.5% | — | M06/w43/outcome.pt | 2 |
| [Expert crossover](development/expert-crossover.pt) | 113 | 56.5% | — | P08/w24/cross.pt | 0 |
| [Linked action changes](development/linked-action-changes.pt) | 113 | 56.5% | — | M06/w110/joint.pt | 0 |
| [Native self-play transfer](development/native-self-play-transfer.pt) | 113 | 56.5% | — | P05/w29/transfer.pt | 0 |
| [Preference memory](development/preference-memory.pt) | 113 | 56.5% | — | P04/w5/memory.pt | 0 |
| [Representation migration](development/representation-migration.pt) | 113 | 56.5% | — | M01/w20/migrated.pt | 1 |
| [Land sequencing](development/land-sequencing.pt) | 112 | 56.0% | — | M06/w123/actual.pt | 0 |
| [Bottom card selection](development/bottom-card-selection.pt) | 111 | 55.5% | — | M06/w38/paired.pt | 0 |
| [Bounded preference updates](development/bounded-preference-updates.pt) | 111 | 55.5% | — | P07/w33/paired.pt | 0 |
| [Graph interventions](development/graph-interventions.pt) | 111 | 55.5% | — | H04/w7/graph.pt | 0 |
| [Hidden world sampling](development/hidden-world-sampling.pt) | 111 | 55.5% | — | M06/w86/six.pt | 0 |
| [Opening distillation](development/opening-distillation.pt) | 110 | 55.0% | — | H05/w11/filtered.pt | 0 |
| [Trajectory preference](development/trajectory-preference.pt) | 110 | 55.0% | — | P05/w28/sequence.pt | 0 |
| [Mana options](development/mana-options.pt) | 109 | 54.5% | — | M06/w45/defer.pt | 2 |
| [Successor values](development/successor-values.pt) | 109 | 54.5% | — | P06/w13/gain.pt | 0 |
| [Value forecast](development/value-forecast.pt) | 108 | 54.0% | — | M06/w116/dense.pt | 0 |
| [Legal menu ranking](development/legal-menu-ranking.pt) | 106 | 53.0% | — | P06/w30/board.pt | 0 |
| [Repeated switching](development/repeated-switching.pt) | 105 | 52.5% | — | M06/w157/marginal.pt | 0 |
| [Card exploration](development/card-exploration.pt) | 104 | 52.0% | — | M03/w21/learned.pt | 0 |
| [Early turn scheduling](development/early-turn-scheduling.pt) | 100 | 50.0% | — | M06/w180/schedule.pt | 0 |

## Students

All nine student checkpoints were scored on the same W190 deals at temperature 1. The best seed per approach is a selection estimate. The shuffled-action student is retained separately as a control.

| Approach | Wins | Rate | Replication | Source | Tied alternatives |
|---|---:|---:|---|---|---:|
| [Magic latent prediction](students/magic-latent-prediction.pt) | 74 | 37.0% | — | M06/w189/future_189.pt | 0 |
| [Magic token imitation](students/magic-token-imitation.pt) | 70 | 35.0% | — | M06/w189/policy_190.pt | 0 |

## Student control

| Approach | Wins | Rate | Replication | Source | Tied alternatives |
|---|---:|---:|---|---|---:|
| [Magic shuffled actions](student-control/magic-shuffled-actions.pt) | 77 | 38.5% | — | M06/w189/permuted_189.pt | 0 |

## Exploratory

Each family used its own training deals. Compare variants within a family only. These selections include diagnostic variants. The hand ordering model made no edits.

| Approach | Wins | Rate | Replication | Source | Tied alternatives |
|---|---:|---:|---|---|---:|
| [Target agreement](exploratory/target-agreement.pt) | 112 | 56.0% | — | M06/w145/agreement.pt | 0 |
| [Target timing](exploratory/target-timing.pt) | 112 | 56.0% | — | M06/w143/immediate.pt | 0 |
| [Control duration](exploratory/control-duration.pt) | 110 | 55.0% | — | M06/w154/next.pt | 0 |
| [Battlefield object prediction](exploratory/battlefield-object-prediction.pt) | 105 | 52.5% | — | M06/w168/fate.pt | 0 |
| [Target prediction](exploratory/target-prediction.pt) | 105 | 52.5% | — | M06/w140/outcome.pt | 0 |
| [Hand ordering](exploratory/hand-ordering.pt) | 104 | 52.0% | — | M06/w183/order.pt | 1 |
| [Opponent reply prediction](exploratory/opponent-reply-prediction.pt) | 104 | 52.0% | — | M06/w164/outcome.pt | 0 |
| [Alternative action transfer](exploratory/alternative-action-transfer.pt) | 103 | 51.5% | — | M06/w161/one_draw.pt | 0 |
| [Attack selection](exploratory/attack-selection.pt) | 103 | 51.5% | — | M06/w174/deck.pt | 1 |
| [Main phase routing](exploratory/main-phase-routing.pt) | 102 | 51.0% | — | M06/w177/local.pt | 0 |

## Selection and reproduction

The development section uses DEV_200 at temperature 0.08 with identical engine and opponent hashes, all 100 ordered matchups and both seats. The highest win count among eligible models in each family wins. Exact ties use the family order in the script, then the source and runner names. Designated controls with removed inputs or scrambled labels are listed in comparisons.tsv. The student control has its own snapshot.

## Using the files

Run `python3 verify.py` from this folder to verify all 47 files with the Python standard library. For one download, compare its SHA-256 digest with the `sha256` column of [selected.tsv](selected.tsv).

Each file contains model data for its listed runner. These are research checkpoints and require the corresponding architecture, game engine and card catalog for play. The training environment and experiment logs are outside this collection. The source and evidence paths in the manifests identify those local experiment records.

The incumbent and specialist fine-tuning snapshots use repository-relative provenance paths. Every tensor was compared to the original. The `source_sha256` column records the original artifact hash used for evaluation. The other 45 snapshots are byte-identical to their originals. The comparison and inventory tables refer to original hashes.

## Inventory

- 1,400 — Training examples
- 75 — Compared
- 50 — Individual specialist or training stage
- 48 — No qualifying full-matrix evaluation
- 47 — Selected
- 15 — Fold artifact
- 6 — Intermediate training round
- 4 — Test fixture
- 3 — Feature cache
