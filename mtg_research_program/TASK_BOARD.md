# MTG research task board

All tasks are planned unless their structured status is updated. A credible negative result can complete a research task. Performance-gain requirements are promotion gates. Stages indicate planning lanes; dependencies and qualified inputs determine readiness.

## C — Coordinator

Scope, interfaces, resource allocation, evidence decisions and concise handoffs.

### C01 — Freeze the research objective and the three evaluation scopes

**P0 · Stage 0 · Planned · Reviewer E**

**Question:** Which result would count as progress against the frozen opponent, and which would establish broader Magic skill?

**Dependencies:** None

**Inputs**

- Supplied findings and methods review
- Current engine, checkpoint and ten-deck manifests when available

**Method**

1. Separate native reproduction, the frozen compatibility-opponent target, and transfer to new opponents/decks.
2. Specify BO1 or BO3, sideboarding, decklist visibility, draw handling, deck-cell weighting and allowed decision time.
3. Record the known limitations of the frozen opponent, including any unsupported cards or inputs.
4. List unresolved inputs explicitly; preserve a versioned benchmark instead of silently updating decks.

**Deliverable:** outputs/C01/charter.md and benchmark_manifest.json

**Acceptance / promotion**

- The meaning of 70/100 is distinguished from a population win probability of at least 70%.
- Every suite has a named opponent, card pool, information boundary and primary outcome.
- Unprovided commits, checkpoints and budgets remain marked unresolved.

**Stop or pivot:** Do not launch a result-bearing comparison until the relevant suite is specified.

**Metrics:** Unresolved protocol fields; Supported deck/card coverage

**Expert time:** One consolidated scope check only if the supplied report cannot resolve a material choice; coordinator owns it.

**Downstream:** C02, D01, E01

**Sources**

- Supplied project findings and shared contracts.

---

### C02 — Publish shared contracts and small researcher context packets

**P0 · Stage 0 · Planned · Reviewer I**

**Question:** Can researchers work independently while using the same observations, actions, data provenance and evidence standards?

**Dependencies:** C01

**Inputs**

- C01 charter
- CONTRACTS.md and task packet templates

**Method**

1. Version the observation, action, trajectory, annotation and experiment contracts.
2. Give each researcher one question, immediate inputs, at most four relevant sources, acceptance criteria and a downstream consumer.
3. Keep raw-game lineage, real facts and hypothetical simulation information separate.
4. Require schema changes to include migration impact and independent review; preserve old records.

**Deliverable:** outputs/C02/contracts/ and issued task packets

**Acceptance / promotion**

- A packet names its exact input versions and excludes unrelated chat history.
- Each decision can be traced to source game, actor view, raw decisions, action, target and model/data versions.
- The board labels source reports, local reproductions, inferences and hypotheses distinctly.

**Stop or pivot:** Resolve incompatible schemas before combining datasets or comparing results.

**Metrics:** Packet size; Unresolved interface dependencies; Schema migration failures

**Expert time:** None beyond existing scope decisions.

**Downstream:** C03, C04, D02, R05, I01, I04, H01, E01, E07

**Sources**

- Supplied project findings and shared contracts.

---

### C03 — Dispatch bounded experiments and allocate the shared budgets

**P0 · Stage 0 · Planned · Reviewer E**

**Question:** Which next experiment will resolve the most important uncertainty with available compute and expert time?

**Dependencies:** C02, E01

**Inputs**

- Dependency graph
- E01 evaluation plan
- H08 effort ledger when available
- Measured throughput when available

**Method**

1. Keep at most three researcher assignments active initially and one primary learning comparison at a time.
2. Set a time, simulation-call, storage, compute-spend and expert-minute cap for every dispatched experiment.
3. Predeclare one primary comparison, smallest worthwhile effect and stop/promotion rules before results are viewed.
4. Use short screens followed by independent confirmation; do not automatically execute the entire backlog.

**Deliverable:** outputs/C03/dispatch_log.jsonl and budget_register.json

**Acceptance / promotion**

- No experiment has an unspecified resource cap when launched.
- Expert requests are deduplicated through one liaison.
- Every active task has qualified inputs or an explicit research-only scope.

**Stop or pivot:** Pause an experiment that exhausts its cap or cannot answer its stated question; post the reason before expansion.

**Metrics:** Open work count; Compute spend; Expert minutes; Decision-relevant findings per sprint

**Expert time:** Coordinates the existing total budget; never creates a separate annotation allocation.

**Downstream:** D08, L02, L05, E06

**Sources**

- Supplied project findings and shared contracts.

---

### C04 — Synthesize findings into an evidence-backed decision register

**P0 · Stage 1 · Planned · Reviewer E**

**Question:** Which findings change the next experiment or the current recommended system?

**Dependencies:** C02

**Inputs**

- Researcher messages and artifacts
- Independent review notes
- Current charter and decision register

**Method**

1. Read findings by claim and evidence rather than by volume of activity.
2. Record adopt, revise, defer or stop decisions with scope and falsifying evidence.
3. Route each accepted finding only to affected researchers and update their small packets.
4. Keep contradictions and negative results visible; never convert source-reported results into local reproductions.

**Deliverable:** outputs/C04/decision_register.md and next_dispatch.md

**Acceptance / promotion**

- Every adopted result has a source artifact, limitations and reviewer.
- Superseded messages remain linked and auditable.
- No final benchmark labels or hidden-state facts enter general training packets.

**Stop or pivot:** Withhold promotion when a claim lacks comparable controls or a reproducible artifact.

**Metrics:** Unresolved contradictions; Time from finding to decision; Duplicated experiments avoided

**Expert time:** A short consolidated decision brief only when strategic input is necessary.

**Downstream:** E08

**Sources**

- Supplied project findings and shared contracts.

---

## D — Data acquisition

Find and qualify obtainable data before collection or bulk ingestion.

### D01 — Inventory gameplay sources, access, schemas and reuse terms

**P0 · Stage 0 · Planned · Reviewer E**

**Question:** Which sources actually provide the observations and decisions needed for the chosen format?

**Dependencies:** C01

**Inputs**

- C01 scope and target card pool
- Primary source URLs and existing local artifact manifests

**Method**

1. Inspect one small sample or authoritative schema per source; record unavailable samples explicitly.
2. Separate human local logs, reconstructed human turns, aggregates, public spectator sequences, bot traces and videos.
3. Record source/version/date, format, card metadata version, actor visibility, action/priority coverage, license and access route.
4. Classify each source as obtainable now, reproducible from public inputs, private/unverified, or unsuitable for the proposed objective.

**Deliverable:** Versioned source register with sample hashes, schema notes, access status and appropriate learning objectives.

**Acceptance / promotion**

- Every recommended immediate source has an inspected sample or a clearly marked sample-access blocker.
- Private checkpoints, raw tracker archives and inferred retention are explicitly unverified until inspected.
- Licensing for code, records and card assets is recorded separately; absence of terms is not treated as permission.

**Stop or pivot:** Stop expanding the inventory once the register identifies a feasible gold-data path and one scalable weak-supervision path; keep inaccessible sources as leads.

**Metrics:** Verified sources by data tier; Required-field coverage; Sample acquisition effort; Unresolved access and metadata gaps

**Expert time:** 10 minutes to confirm relevant formats, clients and existing logs.

**Downstream:** D02, D05, D06, D07, D08, R01, R05

**Sources**

- [Primary source](https://www.17lands.com/public_datasets)
- [Primary source](https://huggingface.co/datasets/TrevorJS/17lands-corpus)
- [Primary source](https://github.com/danieljbrooks/draft-zero)
- [Primary source](https://github.com/GregorStocks/mage-bench)

---

### D02 — Validate capture on one or two ordinary online games

**P0 · Stage 1 · Planned · Reviewer I**

**Question:** Can the user's preferred client produce trustworthy expert decisions with little extra effort?

**Dependencies:** C02, D01

**Inputs**

- C02 observation/action contract
- D01 source register
- One or two voluntarily supplied ordinary games and client/version metadata

**Method**

1. Select Arena, MTGO or XMage according to the user's normal play and target format; compare feasibility without requiring games on all three.
2. Enable the client's supported logging and preserve originals after the session; capture decklist, format, result, card/build version and stop/auto-yield settings.
3. Inspect state updates, chosen actions, offered menus and sequence identifiers; distinguish explicit decisions from automatic client passes.
4. Produce a gap and redaction report, then manually align a small sample of important decisions with the user's recollection or optional recording.

**Deliverable:** Capture recipe, redacted pilot package and a client-specific coverage report.

**Acceptance / promotion**

- Every included expert action is traceable to a source event; missing menus or private-state fields are flagged.
- No silent event gaps or unexplained substitutions remain in records labeled gold.
- The user can preserve the next session's logs without researcher intervention.

**Stop or pivot:** If logs omit required information, qualify the usable decision subset or switch to a consented instrumented XMage game before requesting twenty games.

**Metrics:** Captured games and explicit decisions; State-chain gaps; Explicit versus automatic priority coverage; User minutes beyond ordinary play

**Expert time:** One or two normal games plus approximately 10 minutes of capture setup and spot checks.

**Downstream:** D03, D04

**Sources**

- [Primary source](https://mtgarena-support.wizards.com/hc/en-us/articles/360000726823-Creating-Log-Files-on-PC-Mac-Steam)
- [Primary source](https://github.com/gmfricke/MTGArena_Game_Extractor)
- [Primary source](https://github.com/cderickson/MTGO-Tracker)
- [Primary source](https://github.com/magefree/mage)

---

### D03 — Collect twenty ordinary expert games including losses

**P1 · Stage 2 · Planned · Reviewer H**

**Question:** What useful training and evaluation coverage does a modest, natural expert corpus provide?

**Dependencies:** D02, D04, R05, R04

**Inputs**

- Validated D02 capture recipe
- D04 parser qualification
- R05 split and provenance manifest
- User's ordinary play schedule
- A supported source-to-engine path for the requested target supervision; preserving other raw games remains useful but does not qualify exact student labels.

**Method**

1. Collect twenty consecutive eligible ordinary games in the agreed scope, retaining losses, concessions and capture failures in the ledger.
2. Record decklist, format, event/session, play/draw, client/card version, stop settings and outcome; keep actual opponent information distinct from later inference.
3. Run ingestion promptly after sessions and return concise capture feedback before more games accumulate.
4. Ask for at most a few timestamps or short uncertainty notes per game; allocate whole games to training or sealed evaluation using R05 before review.

**Deliverable:** Twenty-game collection ledger and qualified expert decision corpus with explicit exclusions and frozen split assignments.

**Acceptance / promotion**

- Selection rules and every attempted game are accounted for; losses are not removed.
- Gold labels satisfy D04, while ambiguous states retain provenance and are excluded only from objectives they cannot support.
- No test-game decisions or expert corrections enter training.
- Format/card shifts are visible in metadata and reported coverage.

**Stop or pivot:** Pause collection if recurring logging failures appear; twenty games is a pilot corpus, not a claim of sufficient data for a strong full-game policy.

**Metrics:** Games attempted/qualified by outcome; Decisions by action family and mechanic; Missing-priority coverage; Annotation minutes per usable decision

**Expert time:** Twenty ordinary games; target no more than 1–2 minutes of extra notes per game.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://mtgarena-support.wizards.com/hc/en-us/articles/360000726823-Creating-Log-Files-on-PC-Mac-Steam)
- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/main/docs/008-gameplay-data.md)

---

### D04 — Compare and qualify raw-log parsers

**P0 · Stage 1 · Planned · Reviewer I**

**Question:** Which existing parser preserves the evidence needed for learning and expert review?

**Dependencies:** D02

**Inputs**

- D02 original pilot logs and gap report
- Pinned DraftZero v0.1.0 arena.py
- Pinned MTGArena_Game_Extractor revision
- Selected client's card metadata

**Method**

1. Run the DraftZero decision parser and the readable transcript extractor on the same Arena sample; use the appropriate MTGO/XMage adapter if another client was selected.
2. Compare request/response joins, full/diff state reconstruction, logical action grouping, attachments, control, targets and private-information handling.
3. Audit event-chain gaps, automatic yields, incomplete affordability information and unsupported cards without silently filling unknown fields.
4. Select or combine components and write a bounded regression fixture covering discrepancies actually found.

**Deliverable:** Parser comparison matrix, selected ingestion implementation and qualified/unsupported decision categories.

**Acceptance / promotion**

- All sampled submitted choices are paired with the correct decision or explicitly unresolved.
- No stale state following a gap is labeled exact; unknown cards and substituted objects remain flagged.
- Observed legal menus are distinguished from generated or timing-only action lists.
- Identifying account fields are removed from derived review/training records.

**Stop or pivot:** If neither parser supports a mechanic faithfully, retain the raw evidence and restrict the gold subset rather than building an unbounded parser rewrite.

**Metrics:** Request/response alignment rate; Field disagreement by mechanic; Dropped/stale event count; Qualified decision yield

**Expert time:** 15–20 minutes on disputed pilot decisions only.

**Downstream:** D03, D07, R02, R04, I06, P02

**Sources**

- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/v0.1.0/src/draftzero/gameplay/arena.py)
- [Primary source](https://github.com/gmfricke/MTGArena_Game_Extractor)
- [Primary source](https://github.com/rconroy293/mtga-log-client)
- [Primary source](https://github.com/cderickson/MTGO-Tracker)

---

### D05 — Verify public artifacts and sample the normalized 17Lands corpus

**P0 · Stage 1 · Planned · Reviewer R**

**Question:** Which reported models, trajectories and tables can the team actually reproduce or obtain?

**Dependencies:** D01

**Inputs**

- D01 source register
- DraftZero experiment pages and release references
- TrevorJS and official 17Lands schemas

**Method**

1. Create a manifest distinguishing downloadable checkpoints, public scripts, public metrics, derived data and private/unverified assets.
2. Inspect small FDN and normalized Parquet samples to verify row units, keys, field types and joins before any bulk ingestion.
3. Record source version, checksums, card identifiers, licenses and whether transformation adds information or only changes layout.
4. Identify the minimum public inputs and pinned software needed to reproduce one small reconstruction batch.

**Deliverable:** Artifact/access manifest and a reproducible small public-data sample with schema notes.

**Acceptance / promotion**

- Every availability claim is backed by an inspected asset or marked unverified.
- Wide game rows and normalized turn rows are not confused; aggregate records are never advertised as exact priority traces.
- Private checkpoint and game-log paths remain explicit blockers, not assumed downloads.

**Stop or pivot:** If an artifact is private, document the public reconstruction route or a bounded access question; do not make access a prerequisite for unrelated baseline work.

**Metrics:** Public/reproducible/private artifact counts; Schema and join validity; Sample bytes and ingestion time; Card-ID mapping coverage

**Expert time:** None beyond the initial format choice.

**Downstream:** R01, E04

**Sources**

- [Primary source](https://huggingface.co/danbrooks/draftzero-fdn-exp1)
- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/main/docs/019-imitation-learning-report.md)
- [Primary source](https://huggingface.co/datasets/TrevorJS/17lands-corpus)
- [Primary source](https://www.17lands.com/public_datasets)

---

### D06 — Qualify bot-trace imports and public human event sequences

**P1 · Stage 2 · Planned · Reviewer E**

**Question:** Which existing traces can support correction, representation learning or evaluation without overstating their quality?

**Dependencies:** D01, R05, I01

**Inputs**

- D01 access register
- I01 actor-view contract
- R05 provenance schema
- Small mage-bench, Spellbench and public MTGO samples

**Method**

1. Inspect one bounded mage-bench/Spellbench export and record bot, engine, harness epoch, legal actions, chosen action and available snapshots.
2. Construct actor-view inputs from observer exports; retain LLM blunder judgments as unverified auxiliary labels.
3. Separately inspect Penny Dreadful public logs and a voluntary MTGO log for event ordering, targets, reveals, hand visibility and missing priority windows.
4. Publish separate quality tiers and learning uses; route bot mistakes to H03 and public human sequences to suitable partial-observation objectives.

**Deliverable:** Two distinct import feasibility reports: bot decision traces and human public/private-log sequences.

**Acceptance / promotion**

- Bot play and automated annotations are never labeled expert demonstrations.
- Observer-only hands and future information are removed from actor inputs.
- Public sequences with unnamed draws or missing menus retain those gaps instead of receiving invented exact states.
- Cross-engine/card/format mismatches and data reuse terms are documented before scaling.

**Stop or pivot:** If only match ledgers are available, use them for evaluation provenance; if human private state is absent, restrict learning to public-history targets.

**Metrics:** Usable decisions by source tier; Actor-view leakage failures; Missing-field coverage; Expert-correction candidates per import hour

**Expert time:** 10–15 minutes to judge whether sampled mistakes and formats are relevant.

**Downstream:** E04

**Sources**

- [Primary source](https://github.com/GregorStocks/mage-bench/blob/master/doc/architecture.md)
- [Primary source](https://github.com/jackmaiorino/spellbench)
- [Primary source](https://logs.pennydreadfulmagic.com/)
- [Primary source](https://github.com/cderickson/MTGO-Tracker)

---

### D07 — Draft a narrow maintainer or voluntary-donor data request

**P1 · Stage 2 · Planned · Reviewer C**

**Question:** Could a small consented raw-history sample close the remaining data gaps?

**Dependencies:** D01, D04, R05

**Inputs**

- Verified missing-field list
- D01 access and terms register
- D04 qualified schema
- R05 minimization and provenance requirements

**Method**

1. Specify a minimal sample request covering local observations, explicit decisions, event sequence and version metadata.
2. Prepare separate drafts for a tracker maintainer and voluntary expert donors, explaining the intended research and derived-data release scope.
3. Ask whether relevant raw records are retained and exportable rather than assuming a large private corpus exists.
4. Attach a proposed field-minimization plan, attribution terms and a small validation protocol; hand the drafts to the coordinator without sending.

**Deliverable:** Reviewable outreach drafts and a one-page requested-data specification; no messages sent.

**Acceptance / promotion**

- All availability and retention assumptions are phrased as questions.
- Requests seek a small sample before bulk access and specify permitted reuse.
- Drafts exclude identification or publication of linked anonymized players and contain no unnecessary account data.

**Stop or pivot:** If access is declined or unclear, continue public weak supervision and voluntary local capture; do not scrape unsupported endpoints as a substitute.

**Metrics:** Required fields covered by request; Recipient-specific unresolved questions; Minimum validation sample size; Consent and attribution fields specified

**Expert time:** 10 minutes to review the donor burden and request wording.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://www.17lands.com/faq)
- [Primary source](https://www.17lands.com/public_datasets)
- [Primary source](https://github.com/rconroy293/mtga-log-client)

---

### D08 — Test expert-video extraction on three clips

**P2 · Stage 3 · Planned · Reviewer H**

**Question:** Does video provide valuable decisions or explanations at a competitive expert-time cost?

**Dependencies:** C03, D01, H02, I01

**Inputs**

- Three relevant user-curated clips with source URLs and timestamps
- C03 effort budget
- H02 annotation protocol
- I01 actor-view contract

**Method**

1. Choose one clear digital-client decision, one complex expert decision and one broadcast example; record format, card version and reuse constraints.
2. Extract only the selected decision window and identify board, hand, action, timing and spoken rationale with uncertainty tags.
3. Separate the acting player's information from commentator knowledge, spectator hands and subsequent outcomes.
4. Have the expert verify the examples and compare effort and coverage with H02 log-based reviews.

**Deliverable:** Three annotated decision clips and a continue/stop recommendation with effort accounting.

**Acceptance / promotion**

- Each action/state field is observed, inferred or unknown; no hidden broadcast information leaks into actor inputs.
- Expert reputation is recorded as context, not proof that every action is optimal.
- At least one specific learning use is demonstrated before proposing a larger video corpus.

**Stop or pivot:** Stop broad video collection if extraction cost exceeds log-based review without adding otherwise missing mechanics or explanations; retain useful clips as teaching examples.

**Metrics:** Minutes per verified decision; State/action ambiguity rate; Unique mechanics or reasoning concepts; Expert confidence and disagreement

**Expert time:** 15 minutes of curation plus 15–20 minutes of verification, capped by C03.

**Downstream:** Coordinator synthesis

**Sources**

- Supplied project findings and shared contracts.

---

## R — Reconstruction and provenance

Preserve uncertainty while translating incomplete records into useful supervision.

### R01 — Audit the tagged DraftZero reconstruction method

**P0 · Stage 1 · Planned · Reviewer I**

**Question:** Which reconstructed labels are observed, uniquely implied, or artifacts of the reconstruction policy?

**Dependencies:** D01, D05

**Inputs**

- Pinned v0.1.0 reconstruction code and configuration
- D05 public sample and artifact manifest
- Relevant experiment reports

**Method**

1. Trace state construction, candidate ordering, target inference, endpoint checks and acceptance filtering at the pinned revision.
2. Audit labels called exact, especially passes, duplicate card instances, targets, blockers and inferred mana/tap state.
3. Separate legitimate hindsight for offline labeling from future or opponent information entering actor inputs.
4. Document what later revisions change and identify likely selection bias by turn, mechanic, format and card metadata.

**Deliverable:** Reconstruction audit mapping each claim to code, checked fields, counterexamples and permitted learning objectives.

**Acceptance / promotion**

- Endpoint agreement is not reported as proof of original action-sequence recovery.
- Observed, uniquely inferred, ambiguous and guessed labels have separate definitions.
- Known omissions and first-valid-candidate bias are accompanied by concrete test cases for R02.
- Mirrored-record handling respects the source's non-public linkage constraints.

**Stop or pivot:** If the exact revision or artifacts cannot be obtained, audit the available implementation and clearly limit claims instead of inferring behavior from a headline result.

**Metrics:** Audited fields and decision types; Unverified claims; Counterexample categories; Actor-input leakage paths

**Expert time:** 15 minutes to assess strategic consequences of representative ambiguities.

**Downstream:** R02

**Sources**

- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/v0.1.0/src/draftzero/gameplay/turnreplay.py)
- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/main/docs/008-gameplay-data.md)
- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/main/docs/019-imitation-learning-report.md)
- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/main/docs/018-experiment4-run-log.md)

---

### R02 — Erase exact details and measure reconstruction fidelity

**P0 · Stage 2 · Planned · Reviewer E**

**Question:** How often does reconstruction recover the true decision rather than merely a compatible endpoint?

**Dependencies:** R01, D04

**Inputs**

- D04 qualified exact-log turns
- R01 audit and pinned reconstructor
- Documented 17Lands export projection

**Method**

1. Partition exact source games into reconstruction development/calibration and distinct confirmation before degrading any fields; use later fresh games if the initial corpus is too small, and do not fragment it into many nominal tests.
2. Select a pilot target of 100 eligible half-turns stratified by action family, turn and mechanic; retain the exact originals as truth withheld from the reconstructor; inspected comparisons are development evidence.
3. Project each trace into the information actually present in the public export, including its omissions and cleanup timing.
4. Reconstruct using only the degraded data and compare sequences, targets, state fields, legal menus and ambiguity sets with the originals.
5. Report both all-attempted and accepted-only results, along with failures, missing priority coverage and differences between the pilot and target format.

**Deliverable:** Paired exact/degraded benchmark and reconstruction fidelity report with calibrated confidence tiers.

**Acceptance / promotion**

- No exact detail is available to the reconstructor beyond the declared projection.
- Endpoint agreement, exact sequence accuracy and strategically equivalent action accuracy are reported separately.
- Results include rejection/selection bias by mechanic and turn, with uncertainty clustered by game.
- If fewer than 100 usable turns exist, report the actual denominator and a collection gap rather than fabricate coverage.
- Confidence tiers and repairs developed on this pilot are confirmed on separate game-grouped exact traces before a general fidelity claim.

**Stop or pivot:** If exact recovery is poor, restrict hard-label imitation to identifiable cases and send ambiguous cases to R03; do not scale the same noisy labeling pipeline blindly.

**Metrics:** Endpoint versus action/target accuracy; Tap/counter/attachment/zone fidelity; Acceptance rate by mechanic and turn; Ambiguity calibration; Effective independent games

**Expert time:** 20–30 minutes on ambiguous equivalence judgments, with examples selected by the researcher.

**Downstream:** R03

**Sources**

- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/v0.1.0/src/draftzero/gameplay/turnreplay.py)
- [Primary source](https://www.17lands.com/public_datasets)

---

### R03 — Learn from multiple compatible histories and partial labels

**P2 · Stage 3 · Planned · Reviewer P**

**Question:** Can explicit reconstruction uncertainty improve imitation over choosing one convenient history?

**Dependencies:** R02, P02

**Inputs**

- R02 ambiguity and gold-fidelity benchmark
- P02 behavior-cloning baseline
- Bounded candidate-generation budget from C03
- Distinct exact-log confirmation games or a later fresh collection; R02-inspected calibration cases are development data.

**Method**

1. Represent missing evidence as compatible histories, partial orders and target/timing sets. Keep reconstruction-compatible sets distinct from expert-endorsed acceptable-action sets.
2. Compare first-valid-path imitation with set-valued loss, confidence weighting and a bounded marginal likelihood over compatible trajectories.
3. Specify a conditional likelihood or include relevant chance/observation factors; deduplicate equivalent paths and quantify proposal/candidate-coverage bias rather than rewarding enumeration multiplicity.
4. Keep actor inputs restricted to information available at the decision; use future evidence only to constrain offline labels.
5. Calibrate on reconstruction-development games, then evaluate on distinct exact-log confirmation games and decision families, measuring both accuracy and reconstruction compute cost.

**Deliverable:** Small uncertainty-aware imitation prototype and ablation report against P02.

**Acceptance / promotion**

- Uncertainty survives data conversion and the number of candidates does not masquerade as additional independent demonstrations.
- Any improvement appears on exact held-out labels or downstream play, not only the reconstructed training objective.
- Candidate-order sensitivity, duplicate-path effects, proposal bias and confidence calibration are reported; hidden information unavailable to the actor cannot make an otherwise compatible history a valid input.
- An optional teacher cannot promote guessed actions to gold without independent evidence.

**Stop or pivot:** If marginalization is too expensive or fails to improve exact-log performance, retain simpler set labels or discard only unsupported supervision fields.

**Metrics:** Exact-log action/target accuracy; Macro metrics for rare decision types; Calibration by provenance tier; Candidates and milliseconds per usable label; Downstream paired-game effect when affordable

**Expert time:** 15 minutes to define strategically equivalent alternatives for a small disputed subset.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/v0.1.0/src/draftzero/gameplay/turnreplay.py)
- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/main/docs/019-imitation-learning-report.md)

---

### R04 — Qualify source-to-engine state adapters and replay

**P0 · Stage 2 · Planned · Reviewer I**

**Question:** Does a translated source decision mean the same thing in the training engine?

**Dependencies:** D04, I01, I02, I04

**Inputs**

- D04 qualified source decisions
- I01 observation contract
- I02 history contract
- I04 legal-action contract
- Pinned engine and card database

**Method**

1. Map card and object identities, zones, controller/owner, counters, attachments, combat, stack and relevant history into the engine.
2. Compare source legal menus and selected actions with engine choices, including timing, cost payment, modes, X and targets.
3. Replay supported decisions and compare next observations while marking unavailable private information and omitted events.
4. Publish a support matrix and a quarantine path for unsupported cards, replacement effects, source gaps and engine disagreements.

**Deliverable:** Versioned adapter qualification suite and supported decision/mechanic matrix.

**Acceptance / promotion**

- No silent basic-land or generic-token substitution is allowed in gold training/evaluation records.
- Successful state construction is distinguished from legal-menu parity and correct transition replay.
- History-dependent effects and priority ownership are preserved or flagged unsupported.
- All detected mismatches have a source, parser, adapter, rules-engine or unknown category.

**Stop or pivot:** Restrict the qualified card/mechanic subset when faithful translation is unavailable; retain unsupported originals for future work instead of weakening the correctness gate.

**Metrics:** State-field round-trip agreement; Legal-menu precision/recall; Chosen-action realizability; Next-observation agreement; Support coverage by card/version/mechanic

**Expert time:** 15–20 minutes for rules or strategic ambiguities that automated comparisons cannot resolve.

**Downstream:** D03, H04, P02

**Sources**

- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/v0.1.0/src/draftzero/gameplay/statespec.py)
- [Primary source](https://github.com/magefree/mage)
- [Primary source](https://github.com/jackmaiorino/spellbench)

---

### R05 — Define field provenance, duplicate lineage and grouped splits

**P0 · Stage 1 · Planned · Reviewer E**

**Question:** Can the team trace every label and keep evaluation independent across derived datasets?

**Dependencies:** C02, D01, E01

**Inputs**

- C02 contracts
- D01 source register
- E01 evaluation contract
- Available consented or published grouping identifiers

**Method**

1. Define field-level provenance: observed, uniquely inferred, ambiguous, guessed, unknown; record evidence location and transformation version.
2. Attach source, game/session/draft grouping, card/format/client versions, parser gaps, priority coverage and reconstruction acceptance flags.
3. Create immutable training/validation/test manifests grouped by game and draft, and by player/time/deck where legitimately available and required by E01.
4. Prevent duplicate or derived copies from crossing splits using permitted lineage; keep any allowed internal mirrored linkage private and do not identify anonymized players.

**Deliverable:** Versioned provenance schema, permitted duplicate-lineage register and frozen grouped-split manifests.

**Acceptance / promotion**

- Every derived decision retains source and transformation identifiers plus uncertainty flags.
- Duplicate/derived records and permitted known mirrored counterparts cannot leak across splits.
- If player or deck independence cannot be established, the limitation is stated explicitly rather than inferred through deanonymization.
- Gold evaluation records and subsequent expert corrections are traceably excluded from training.

**Stop or pivot:** When reliable grouping metadata is absent, use conservative source/session grouping and narrow the generalization claim; do not invent identifiers or publish record-linkage tables.

**Metrics:** Provenance completeness; Cross-split lineage collisions; Known versus unverified grouping coverage; Source/format/card drift by split; Training contamination incidents

**Expert time:** None; coordinator supplies scope and evaluation policy.

**Downstream:** D03, D06, D07, P02, P07, S01, S03, S06, A06, M01, M02, M03, M05, M06, E05

**Sources**

- [Primary source](https://www.17lands.com/public_datasets)
- [Primary source](https://github.com/danieljbrooks/draft-zero/blob/main/docs/008-gameplay-data.md)
- [Primary source](https://huggingface.co/datasets/TrevorJS/17lands-corpus)

---

## I — State and action interfaces

Make legal information and all supported strategic choices available to the actor.

### I01 — Audit the actual deployed actor observation

**P0 · Stage 0 · Planned · Reviewer E**

**Question:** Does every deployed actor receive the public distinctions needed to choose correctly?

**Dependencies:** C02

**Inputs**

- Engine checkout and actual actor entry points
- Original energy/export witness
- Natural-game states

**Method**

1. Trace native, exported and training inputs separately; do not infer tensor parity from a single adapter.
2. Inventory zones, identities, control, counters, damage, attachments, energy, storm, land drops, delayed effects and ordered stack.
3. Construct natural-state witnesses differing in one relevant public fact.
4. Mark unsupported mechanics and unknown values explicitly instead of silently zeroing them.

**Deliverable:** outputs/I01/observation_coverage.csv and witness_fixtures/

**Acceptance / promotion**

- Relevant public changes survive the actual input path.
- Unsupported fields are visible in coverage reports and dataset masks.
- Representation repairs are evaluated separately from learner changes.

**Stop or pivot:** Repair a missing decisive field before interpreting learning failure as an architecture limit.

**Metrics:** Public-field coverage; Witness pass rate; Unsupported-mechanic frequency

**Expert time:** At most a few disputed examples through H08; no general annotation session.

**Downstream:** D06, D08, R04, I02, I03, I04, H01, S01, S06, A01, A05, M01

**Sources**

- Supplied project findings and shared contracts.

---

### I02 — Represent legally known history and distinguish real from imagined facts

**P0 · Stage 0 · Planned · Reviewer R**

**Question:** Can the actor retain revealed information without acquiring information it was never allowed to see?

**Dependencies:** I01

**Inputs**

- I01 observation schema
- Event histories and reveal annotations
- Rules-engine knowledge semantics

**Method**

1. Track remembered reveals, known library cards, scry information, mulligans and meaningful action history.
2. Expire knowledge when a shuffle, hidden move or identity ambiguity makes it invalid.
3. Separate real observed history, uncertain beliefs and hypothetical branch results.
4. Provide explicit reset, branch-copy and game-boundary behavior for later recurrent models.

**Deliverable:** outputs/I02/knowledge_state_contract.md and history fixtures

**Acceptance / promotion**

- Same board with different legally remembered reveals produces different legal histories.
- Simulated discoveries never become real-game facts.
- Unknown identity and lost tracking remain represented as uncertainty.

**Stop or pivot:** Reduce history features to those whose provenance can be verified; never fill gaps with future records.

**Metrics:** Knowledge retention accuracy; Stale-knowledge errors; Hypothetical-to-real contamination

**Expert time:** Review a small disputed knowledge case only if needed.

**Downstream:** R04, I03, I05, H01, S01, S05, A01, A05

**Sources**

- Supplied project findings and shared contracts.

---

### I03 — Test hidden-information and encoding invariance

**P0 · Stage 0 · Planned · Reviewer E**

**Question:** Can hidden cards or arbitrary encoding choices influence a supposedly fair policy?

**Dependencies:** I01, I02, I04

**Inputs**

- Actor input and action contracts
- Equivalent information-state fixtures
- Tool/search interface stubs

**Method**

1. Hold observable history fixed while changing genuine hidden hands and library order.
2. Permute arbitrary object IDs and legal-menu order, remapping actions for comparison.
3. Keep meaningful ordering in the stack, library knowledge and history.
4. Audit legality masks, error responses and simulator refusals for indirect hidden-state leakage.

**Deliverable:** outputs/I03/invariance_suite/ and audit_report.md

**Acceptance / promotion**

- Equivalent observations yield equivalent action distributions within declared numerical tolerance.
- Visible distinctions remain distinguishable after canonicalization.
- Failures identify whether the engine, adapter, memory or policy leaks information.

**Stop or pivot:** Block fair-information performance claims while any consequential leakage remains.

**Metrics:** Distribution divergence after legal remapping; Leak witnesses; Menu-order sensitivity

**Expert time:** None.

**Downstream:** P01, L03, S01, S02, S04, S05, S06, A01, A05, A06

**Sources**

- Supplied project findings and shared contracts.

---

### I04 — Expose a complete structured action grammar

**P0 · Stage 0 · Planned · Reviewer E**

**Question:** Can the policy express desired casts, responses and combat choices without accidental mechanical barriers?

**Dependencies:** C02, I01

**Inputs**

- Engine legal decisions
- Reported manual-mana enabling cases
- Natural-game action traces

**Method**

1. Define action types with entity pointers, modes, targets, X values, optional costs, payment choices and combat assignments.
2. Expose legal casting intentions even when the old interface requires preparatory mana activation.
3. Preserve strategically different payments and response windows; merge only engine-proven equivalent encodings.
4. Record a reversible mapping between each structured action and raw engine decisions.

**Deliverable:** outputs/I04/action_grammar.json and compiler_roundtrips/

**Acceptance / promotion**

- Every supported strategic choice is expressible and executes as intended.
- Equivalent spellings do not accidentally multiply an action's probability mass.
- All model-selected components contribute to the joint policy probability.

**Stop or pivot:** Keep the uncompressed legal fallback for any action family whose equivalence cannot be established.

**Metrics:** Action coverage; Roundtrip failures; Decision count per strategic action; Distinct payment coverage

**Expert time:** Small payment/timing ambiguity review through H08 only.

**Downstream:** R04, I03, I05, I06, H01, P03, S02, S06, A05, M01, M06, E02

**Sources**

- [Primary source](https://arxiv.org/abs/1506.03134)

---

### I05 — Compress forced events without changing the game

**P0 · Stage 1 · Planned · Reviewer L**

**Question:** How much policy work can be removed by eliminating events with no strategic choice?

**Dependencies:** I02, I04

**Inputs**

- Raw and structured action mapping
- Decision logs
- Reward and decision-clock definitions

**Method**

1. Separate forced transitions, explicit voluntary passes, client auto-yields and missing events.
2. Remove forced choices from policy loss while preserving their events in history and replay.
3. Expand compressed traces and compare states, observation times, rewards and available response opportunities.
4. Measure how clock changes affect discounting, GAE, sample weights and exploration before learning comparisons.

**Deliverable:** outputs/I05/compression_contract.md and equivalence report

**Acceptance / promotion**

- Expanded replay matches the original supported trace.
- No meaningful interaction window is suppressed.
- Learned macros remain a separate strategic experiment under M06.

**Stop or pivot:** Retain raw decisions where forcedness or timing is ambiguous.

**Metrics:** Policy calls saved; Trace equivalence; Meaningful windows lost; Decision durations

**Expert time:** Only a disputed priority-window case if necessary.

**Downstream:** I06, L01, M06

**Sources**

- [Primary source](https://web.eecs.umich.edu/~baveja/Options.html)

---

### I06 — Measure action frequency, information content and decision horizons

**P0 · Stage 1 · Planned · Reviewer H**

**Question:** Is pass dominance real in the relevant policy interface, and where does useful decision complexity remain?

**Dependencies:** I04, I05, D04

**Inputs**

- Qualified natural and model traces
- Event provenance
- Action-family taxonomy

**Method**

1. Count raw messages, logical decisions, nonforced choices and expert-observed choices separately.
2. Stratify pass, play-land, combat and interaction frequencies by phase, deck, player and source.
3. Measure meaningful decisions between setup and payoff and the rate of rare consequential opportunities.
4. Compare unconditional type frequency with history-conditioned predictive compression; hold out whole games.

**Deliverable:** outputs/I06/action_census.md and grouped tables

**Acceptance / promotion**

- Every denominator and auto-yield/reconstruction rule is explicit.
- Reported frequency is not treated as evidence of optimality or strategic importance.
- The original five-game pass count is not generalized to all Magic.

**Stop or pivot:** If apparent compression comes mainly from invented or forced passes, use it only for storage/engine efficiency.

**Metrics:** Bits per nonforced decision; Pass/act base rates; Rare-action coverage; Meaningful horizon distribution

**Expert time:** None.

**Downstream:** P04

**Sources**

- Supplied project findings and shared contracts.

---

## H — Expert collaboration

Convert Nick’s limited attention into reusable, uncertainty-aware teaching.

### H01 — Build a blind expert review interface

**P0 · Stage 1 · Planned · Reviewer I**

**Question:** Can an expert make a well-informed decision from exactly the information available to the acting player, without being anchored by the model's recommendation or the eventual outcome?

**Dependencies:** C02, I01, I02, I04

**Inputs**

- Versioned actor observation and remembered-history contracts
- Structured legal actions with targets, modes, costs, ordering, and stable references
- Representative training-only states covering mulligans, combat, stack exchanges, and resource sequencing

**Method**

1. Display the board, own hand, stack, phase, priority, resources, own deck context, and legally remembered information; provide a compact chronological history when necessary.
2. Hide model recommendations, future actions and outcomes, and opponent-only information until the expert submits an independent initial judgment.
3. Support preferred actions, additional acceptable actions, confidence, abstention, and a missing-information report; resolve every selected action to its structured descriptor rather than a transient menu index.
4. Export a versioned review record with source-game and root identifiers, observation and menu versions, timestamps, and separate fields for initial judgment and any later discussion.

**Deliverable:** outputs/H01/ review-interface specification or prototype, example exports, and an information-boundary checklist

**Acceptance / promotion**

- The reviewer can reconstruct every displayed fact from actor-visible evidence and the permitted memory contract.
- All submitted choices map to legal action descriptors, including strategically distinct targets and payments.
- The user can explicitly decline an unanswerable case without producing a training label.
- Future outcomes and model rankings cannot influence the stored initial blind judgment.

**Stop or pivot:** Route missing public state, missing history, or incomplete action menus back to the corresponding I task before enlarging the annotation queue; do not count interface failures as expert disagreement.

**Metrics:** Fraction of cases unanswerable because of missing context; Action-reference resolution rate; Time to inspect and submit a judgment; Information-boundary violations found by review

**Expert time:** A small usability check only; substantive pilot judgments are budgeted in H02 rather than counted again here.

**Downstream:** H02

**Sources**

- [Primary source](https://proceedings.mlr.press/v139/warrington21a.html)

---

### H02 — Calibrate the rubric on 20 to 30 pilot cases

**P0 · Stage 1 · Planned · Reviewer E**

**Question:** Which review format and level of detail produce useful, reproducible strategic feedback at a tolerable expert cost?

**Dependencies:** H01

**Inputs**

- H01 review interface and export contract
- 20 to 30 training-only cases spanning routine, close, unusual, and consequential decisions
- Initial rubric for acceptable actions, ordinal preference, confidence, and missing context

**Method**

1. Conduct a bounded pilot, preserving the expert's independent answer before any discussion of the model or result.
2. Measure actual review time and distinguish useful corrections, acceptable ties, insufficient information, and uncertain expertise.
3. Revise the rubric so mandatory fields remain short; reserve explanations and conditional continuations for cases where they add information.
4. Publish measured time distributions, recurring information gaps, and a proposed per-session budget before asking the user for a larger batch.
5. Count every pilot judgment and its time inside the cumulative 200-judgment budget; training-pool pilot reviews count toward the proposed 120 training-review attempts, including unusable attempts in effort accounting.

**Deliverable:** outputs/H02/ pilot report, revised annotation rubric, and calibrated expert-session budget

**Acceptance / promotion**

- The rubric allows multiple acceptable actions and abstention without requiring invented numerical win probabilities.
- Each pilot case has an actual time record and a reason for any unusable judgment.
- Known interface omissions are resolved or explicitly excluded from the next queue.
- The pilot produces a realistic budget based on measured effort rather than an assumed number of labels per hour.

**Stop or pivot:** Pause expansion if missing context or annotation burden dominates the pilot; simplify the interface or task before collecting more labels.

**Metrics:** Median and upper-tail expert minutes per case; Useful-correction and acceptable-tie yield; Abstention rate by reason; Coverage by decision family

**Expert time:** Proposed initial session of 45 to 90 minutes, shortened or split if the measured cases are more demanding; the case count is a pilot target, not a quota.

**Downstream:** D08, H03, H04, H05, H06, H07, H08, P02, A05, E03

**Sources**

- [Primary source](https://proceedings.mlr.press/v164/hoque22a.html)
- [Primary source](https://proceedings.mlr.press/r10/judah12a.html)

---

### H03 — Operate an iterative mixed queue within a 200-judgment budget

**P1 · Stage 2 · Planned · Reviewer E**

**Question:** Can a mixture of student-state correction, coverage sampling, and random sampling produce more useful improvement per expert hour than passive or arbitrary review?

**Dependencies:** H02, P01, E01, H07, H08

**Inputs**

- Current learner checkpoint and training-only rollout pool
- H02 rubric and calibrated session limits
- E01 partitions and H07 diagnostic handling policy
- H08 shared expert-time ledger

**Method**

1. Treat 120 training-review attempts (including the H02 pilot), 40 frozen development-diagnostic judgments, 20 blind repeats and 20 continuation follow-ups as an initial total of 200 judgments, not independent roots or equally expensive examples. Unusable pilot reviews still consume effort and budget.
2. Select training cases from a versioned mixture of policy disagreement, estimated consequence, decision-family coverage, and random sampling; retain consequential passes and confidently wrong possibilities in the eligible pool.
3. Collect feedback in small batches; after a learner update, generate fresh training states from that learner and aggregate the labels with provenance to form a batched DAgger-style loop.
4. Compare the active selection policy with a random or passive selection control at equal measured expert time, and report which sampling components actually yield useful corrections.
5. Keep diagnostic and repeat items correctly partitioned and adjust the proposed allocation only through a recorded coordinator decision.

**Deliverable:** outputs/H03/ versioned query manifests, labeled batches, sampling-policy comparison, and an expert-time allocation report

**Acceptance / promotion**

- No confirmation-evaluation game or sibling branch enters the training queue.
- Each round identifies the learner that generated its states; a one-time frozen-model batch is described as active imitation rather than a completed DAgger loop.
- Unique games, roots, judgments, labeled actions, and expert minutes are counted separately.
- The coordinator has a reproducible record of selection probabilities or rules and all changes to the sampling mixture.

**Stop or pivot:** Revise query selection if it mostly returns trivial duplicates, unanswerable cases, or already terminal positions; pause expansion if the learner cannot use the initial corrections on fresh games.

**Metrics:** Useful corrections per expert hour; Unique game and root coverage; Selection yield by sampling component; Held-out full-game improvement per expert hour; Regression rate by deck and decision family

**Expert time:** Bounded recurring sessions calibrated by H02; this task coordinates the shared 200-judgment proposal, including the portions executed through H04, H05, and H07, rather than adding separate quotas.

**Downstream:** P05, M05

**Sources**

- [Primary source](https://proceedings.mlr.press/v15/ross11a.html)
- [Primary source](https://proceedings.mlr.press/v164/hoque22a.html)
- [Primary source](https://proceedings.mlr.press/v306/lauffer26a.html)

---

### H04 — Collect bounded expert takeovers and conditional continuations

**P1 · Stage 2 · Planned · Reviewer E**

**Question:** When a single corrected action is insufficient, can a short expert continuation teach the recovery or sequencing required to make the action valuable?

**Dependencies:** H02, R04, H08

**Inputs**

- Qualified restorable training states and exact action execution
- Actor-visible history at each takeover root
- Training cases whose benefit depends on follow-up decisions
- Shared expert-time budget and controller-provenance schema

**Method**

1. Select training roots where the expert identifies a meaningful follow-up dependency, instead of asking for full games against a weak opponent by default.
2. Restore the acting player's legitimate information and let the expert control the relevant decisions while the opponent follows the declared continuation policy.
3. End or reconsider the takeover at a meaningful opponent response, new information, plan-completion event, or human-time cap; use two to three turns only as a rough planning example.
4. Record every controller change, action, observation, conditional intention, and stop reason; distinguish the intended plan from what the opponent actually allowed.
5. Return the continuation to the training pipeline with its source-game partition and report intervention-assisted outcomes separately from autonomous-policy evaluation.

**Deliverable:** outputs/H04/ replayable takeover trajectories with controller boundaries, conditional plans, and effort records

**Acceptance / promotion**

- Restored states and all selected actions pass the engine's qualification checks.
- The expert receives no opponent-only or future information unavailable to the actor.
- All continuation actions remain grouped with their originating game and root.
- No human-assisted win is reported as an autonomous model benchmark win.

**Stop or pivot:** Route invalid restoration or missing history back to R04 or I02; use an ordinary action judgment when the extra continuation supplies no new supervision.

**Metrics:** Expert minutes per continuation; Actions and meaningful decisions per continuation; Fraction of takeovers that supply a new sequencing or recovery lesson; Student retention of the demonstrated continuation on fresh roots

**Expert time:** Initially draw from H03's proposed 20 continuation-follow-up judgments; actual minutes and action counts determine further allocation through H08.

**Downstream:** M06

**Sources**

- [Primary source](https://proceedings.mlr.press/v306/lauffer26a.html)
- [Primary source](https://proceedings.mlr.press/v139/warrington21a.html)

---

### H05 — Preserve acceptable ties, confidence, and repeat reliability

**P1 · Stage 1 · Planned · Reviewer E**

**Question:** Can the dataset represent expert uncertainty and equivalent actions without turning arbitrary tie-breaking or inconsistent context into false training targets?

**Dependencies:** H02

**Inputs**

- H02 rubric and pilot labels
- Stable semantic action descriptors
- Training and diagnostic partition identifiers
- A small blind-repeat allocation from the shared review budget

**Method**

1. Represent a preferred action plus an acceptable-action set, ordinal comparisons, confidence, and explicit insufficient-information reasons.
2. Insert blind repeat cases with order and timing chosen to reduce simple recall where practical; preserve their original partitions and record that they are repeat judgments.
3. Review disagreements to distinguish near ties, missing context, changed interpretation, and genuine labeling mistakes; retain original judgments alongside any adjudication.
4. Publish an ingestion rule for uncertain and tied labels so downstream trainers do not automatically impose a hard single-action target or treat repeats as independent examples.

**Deliverable:** outputs/H05/ label-reliability report, adjudication records, and training-ingestion rules for ties and uncertainty

**Acceptance / promotion**

- No numerical win probability is required from the expert.
- Blind repeats are identifiable in provenance and do not inflate independent sample counts.
- Multiple acceptable actions can be consumed by the training and diagnostic metrics.
- Adjudication preserves the original evidence and does not silently overwrite uncertainty.

**Stop or pivot:** If disagreements primarily reflect incomplete context, repair the interface; if they reflect valid ties, revise the metric rather than forcing a single answer.

**Metrics:** Agreement on preferred and acceptable-action sets; Repeat disagreement by cause; Confidence calibration against reliable later evidence where available; Frequency of ties and abstentions

**Expert time:** Use H03's proposed 20 blind-repeat judgments and brief adjudication only where it changes label interpretation; all minutes remain in the shared H08 ledger.

**Downstream:** P06, S03, A05, M02, M03, M05, M06, E03

**Sources**

- [Primary source](https://proceedings.mlr.press/v162/beliaev22a.html)
- [Primary source](https://arxiv.org/abs/1706.03741)

---

### H06 — Elicit conditional strategic hypotheses and reversal conditions

**P2 · Stage 2 · Planned · Reviewer E**

**Question:** Which expert concepts and conditional plans supply testable supervision about strategic context without replacing the game's objective with a brittle hand-crafted scalar?

**Dependencies:** H02

**Inputs**

- A small set of training cases and user-identified strategic questions
- Current semantic feature vocabulary and known observation gaps
- H02 explanation format and confidence rubric

**Method**

1. Ask the expert for concise statements of the form 'I prefer A because X; if Y changes, B becomes preferable,' grounded in an actual training position.
2. Record the relevant information, alternatives, plan horizon, plausible opponent responses, confidence, and conditions that would invalidate the advice.
3. Convert each explanation into a source-linked hypothesis and a proposed legal contrast or auxiliary target for the simulator and representation researchers.
4. Keep terminal game outcome as the main objective; require a separate registered experiment before any explanation becomes reward shaping or a fixed action rule.

**Deliverable:** outputs/H06/ conditional strategy-hypothesis register with source roots, reversal conditions, and downstream experiment requests

**Acceptance / promotion**

- Every hypothesis distinguishes observed game facts from expert belief and proposed explanation.
- Advice includes its scope or exceptions rather than claiming universal validity.
- A numerical hand-crafted cost is not presented as a learned causal model or established win probability.
- Downstream researchers can identify a falsifiable contrast or explain why the hypothesis is not yet testable.

**Stop or pivot:** Use explanations only as qualitative findings when their variables are unobserved, their contrasts are not mechanically valid, or their empirical benefit cannot be isolated.

**Metrics:** Testable hypotheses per expert hour; Fraction with explicit reversal conditions; Fraction blocked by observation or semantic gaps; Held-out transfer benefit of accepted auxiliary targets

**Expert time:** Proposed short interview of about 30 minutes, with later sessions requested only when an experiment needs a specific unresolved distinction.

**Downstream:** M03

**Sources**

- [Primary source](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf)
- [Primary source](https://arxiv.org/abs/1706.03741)

---

### H07 — Freeze development diagnostics and protect untouched confirmation

**P0 · Stage 1 · Planned · Reviewer E**

**Question:** Can expert diagnostics guide development while preserving genuinely independent evidence for later strategic and complete-game generalization claims?

**Dependencies:** E01, H02

**Inputs**

- E01 evaluation contract and partitioning rules
- Source-game and root provenance for candidate diagnostic cases
- H02 rubric and declared decision-family coverage
- Access and promotion policy for confirmation artifacts

**Method**

1. Allocate the proposed 40 diagnostic judgments to a frozen DEVELOPMENT diagnostic set, grouped by originating game before any branching, reconstruction, or augmentation.
2. Record that researchers may inspect this set to diagnose errors, so it must not be described as an untouched final test after it influences design choices.
3. Reserve separate later confirmation roots and fresh complete-game deals; define who may access them and when a candidate is frozen before evaluation.
4. Keep sibling branches, nearby positions, perspective variants, and expert continuations within the source partition, and document every intentional retirement of a confirmation item into development.
5. Publish diagnostic metrics alongside full-game results without allowing the hand-reviewed cases to become the sole success criterion.

**Deliverable:** outputs/H07/ diagnostic manifest, contamination rules, and an untouched-confirmation handling policy

**Acceptance / promotion**

- The 40-case set is explicitly labeled development diagnostics, with its limits disclosed.
- Training, development diagnostics, and untouched confirmation have separate provenance and access handling.
- Any confirmation artifact inspected for design or tuning is retired from untouched status rather than reused under the same claim.
- Complete-game evaluation remains required for a playing-strength claim.

**Stop or pivot:** If provenance cannot establish independence, downgrade the affected result to exploratory and create a new confirmation partition; resampling the contaminated set is insufficient.

**Metrics:** Independent source games and roots per partition; Cross-partition duplicate or sibling detections; Confirmation items retired after inspection; Diagnostic performance by family alongside fresh-game performance

**Expert time:** The proposed 40 development-diagnostic judgments are part of H03's shared 200-judgment allocation; any later confirmation annotation requires a separate recorded budget.

**Downstream:** H03

**Sources**

- [Primary source](https://agarwl.github.io/rliable/)

---

### H08 — Track expert time, query yield, and downstream value

**P0 · Stage 1 · Planned · Reviewer C**

**Question:** Which human contributions actually improve the research outcome per unit of expert effort, and how can the coordinator prevent overlapping requests and fatigue?

**Dependencies:** H02

**Inputs**

- H02 measured session costs
- All expert-query requests and task identifiers
- Game, root, judgment, action, and training-result provenance
- Coordinator budget and task-priority decisions

**Method**

1. Route researcher requests through one expert liaison and a single consolidated queue; require each request to state what decision the answer will unlock.
2. Log requested and actual minutes, collection effort, review effort, continuation effort, unique games and roots, judgments, and actual labeled actions as separate quantities. Count pilot work and later adjudication once; interviews have a separately visible time charge within the shared human budget.
3. Connect each accepted data batch to the downstream experiment that used it, including negative results, uncertainty, regressions, and fresh-game outcomes.
4. At each review round, recommend continue, revise, defer, or stop for each contribution channel using yield, burden, and measured benefit rather than label volume.
5. Enforce the shared budget so repeat judgments, diagnostic reviews, and continuation follow-ups are not accidentally requested again by separate researchers.

**Deliverable:** outputs/H08/ expert-effort ledger, consolidated request queue, and round-by-round allocation memos

**Acceptance / promotion**

- The user receives one coordinated queue and can shorten or defer sessions without invalidating recorded work.
- Each judgment is counted once in the shared budget even when several researchers consume it.
- Reported efficiency distinguishes unique experience, annotation count, and human minutes.
- Allocation recommendations include unusable data and negative learning results rather than only successful batches.

**Stop or pivot:** Suspend a contribution channel when its yield is dominated by missing context, duplicate work, poor source quality, or unsupported downstream benefit; investigate the bottleneck before requesting more expert labor.

**Metrics:** Useful supervision per expert hour; Fresh-game improvement per expert hour with uncertainty; Unusable-query and duplicate-request rates; Median and upper-tail session burden; Expert time by collection, review, repeat, diagnostic, interview, and takeover activity

**Expert time:** Administrative work belongs to researchers; the user only supplies lightweight session feedback when it changes the scheduling or review format.

**Downstream:** H03, H04, P05

**Sources**

- [Primary source](https://proceedings.mlr.press/v164/hoque22a.html)
- [Primary source](https://proceedings.mlr.press/r10/judah12a.html)

---

## P — Policy learning

Test whether trustworthy decisions can improve a compact policy.

### P01 — Freeze compact policy and frequency sanity baselines

**P0 · Stage 1 · Planned · Reviewer E**

**Question:** What can a simple policy accomplish with the qualified information and action interfaces?

**Dependencies:** I03, E02

**Inputs**

- Frozen compact checkpoint
- Qualified actor/action schemas
- E02 runner and data partitions

**Method**

1. Preserve the unchanged compact candidate scorer as the primary control.
2. Add legal random, action-type-frequency and pass-dominant diagnostic baselines.
3. Measure action-family errors and complete games under identical information and time limits.
4. Record any repair needed for the old checkpoint separately from architecture changes.

**Deliverable:** outputs/P01/baseline_manifest.json and results packet

**Acceptance / promotion**

- A high imitation score from frequent passing is visibly separated from playing strength.
- Checkpoint, interface, seed and inference budgets are reproducible.
- Sanity baselines cannot access privileged information.

**Stop or pivot:** Resolve baseline drift before judging a new method.

**Metrics:** Win rate by matchup; Acceptable-action mass; Pass/act confusion; Inference time

**Expert time:** Uses existing labels only.

**Downstream:** H03, P02, L01, S01, S02, S03, A01, A06

**Sources**

- Supplied project findings and shared contracts.

---

### P02 — Establish an exact-data imitation learning curve

**P0 · Stage 1 · Planned · Reviewer E**

**Question:** Does more trustworthy and varied human experience improve the existing compact policy?

**Dependencies:** P01, D04, R04, R05, H02

**Inputs**

- Qualified human demonstrations
- Source/split manifests
- P01 baseline
- H02 label schema
- Begin with qualified exact pilot records; D03 grows the learning curve as ordinary games arrive. Do not require twenty games merely to validate ingestion.

**Method**

1. Start with an exact-observed-data arm; keep reconstructed, expert-corrected and bot data source-tagged.
2. Compare increasing unique-game budgets rather than only additional epochs over the same games.
3. Retain losses and disrupted plans, and report coverage by deck and decision family.
4. Use multiple training seeds for promising settings and evaluate fresh full games.

**Deliverable:** outputs/P02/learning_curve.md and training manifests

**Acceptance / promotion**

- All branches from a source game stay in one partition.
- Targets are observed or explicitly qualified; absent actions are not invented negative labels.
- Progress is assessed beyond training loss and beyond a single combo deck.

**Stop or pivot:** If the model only memorizes, diagnose data diversity, missing history or label quality before increasing optimization.

**Metrics:** Unique games; Loss by family; Fresh-game strength; Seed variation; Expert minutes

**Expert time:** No new collection beyond D03/H02 without H08 allocation.

**Downstream:** R03, P03, P04, P05, P06, P07, P08, L02, L04, L05, A02, A03, M02, M03, M04, M06

**Sources**

- [Primary source](https://proceedings.mlr.press/v15/ross11a.html)

---

### P03 — Compare candidate scoring with a factorized pointer policy

**P1 · Stage 2 · Planned · Reviewer I**

**Question:** Does a compact action grammar improve efficiency and generalization over scoring every legal candidate?

**Dependencies:** P02, I04

**Inputs**

- I04 grammar and equivalence classes
- P02 data
- Matched architecture/compute budgets

**Method**

1. Implement pass/act, type, source, mode, target and payment choices with conditional legality.
2. Compare with flat candidate scoring using the same entity/history encoder.
3. Control action-length bias, equivalent encodings, joint log probabilities and entropy scales.
4. Test variable target counts, combat subsets and previously unseen combinations.

**Deliverable:** outputs/P03/decoder_comparison.md and qualified decoder

**Acceptance / promotion**

- Attack-all receives no accidental advantage solely because its encoding is shorter.
- Legality and strategic action coverage match the control.
- Any gain survives equal practical inference budgets.

**Stop or pivot:** Use the simpler scorer when grammar errors or serial decoding erase the benefit.

**Metrics:** Joint action accuracy; Argument accuracy; Latency; Stored parameters; Full-game strength

**Expert time:** Existing correction set; request only new uncovered action families.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/abs/1506.03134)

---

### P04 — Learn routine actions and detect strategically important exceptions

**P1 · Stage 2 · Planned · Reviewer H**

**Question:** Can a learned pass/act gate or residual policy reduce compute without missing critical opportunities?

**Dependencies:** P02, I06, E03

**Inputs**

- Natural action census
- P01/P02 policies
- Random and difficult diagnostic samples

**Method**

1. Compare a learned pass/act head, a residual over a frozen learned base and the ungated policy.
2. Keep every legal strategic option reachable; log any candidate suppressed by a gate.
3. Evaluate rare-action reweighting with explicit sampling probabilities or declared objective changes.
4. Measure calibrated opportunity-to-act recall and decision quality at equal wall time.

**Deliverable:** outputs/P04/exception_policy_report.md

**Acceptance / promotion**

- Overall pass accuracy cannot hide missed interaction or lethal opportunities.
- The random diagnostic stream remains representative.
- Handwritten pass/land/attack defaults are not presented as learned strategic competence.

**Stop or pivot:** Disable the gate if small compute savings cause consequential false passes or systematic overacting.

**Metrics:** Missed-action severity; Pass/act calibration; Bits per decision; Calls saved; Wins per second

**Expert time:** Use H03-selected and random cases; no separate queue.

**Downstream:** Coordinator synthesis

**Sources**

- Supplied project findings and shared contracts.

---

### P05 — Run batched student-state expert correction

**P0 · Stage 2 · Planned · Reviewer E**

**Question:** Do expert labels on states the learner reaches outperform more static demonstrations at equal expert time?

**Dependencies:** P02, H03, H08, E03

**Inputs**

- H03 mixed correction queue
- Current learner trajectories
- Expert effort ledger
- Frozen development diagnostics

**Method**

1. Compare static demonstrations, batched current-learner corrections, and corrections plus bounded continuations.
2. Refresh the learner-state pool after each meaningful update and aggregate earlier qualified labels.
3. Retain ordinary games and older experience to measure regression as well as correction.
4. Report outcomes per expert hour and independent originating root, including query costs.

**Deliverable:** outputs/P05/active_imitation_comparison.md

**Acceptance / promotion**

- A frozen-model labeling run is called active imitation, not evidence of an iterative DAgger loop.
- Human intervention wins are never counted as autonomous policy wins.
- Improvement survives fresh game roots and a subsequent training seed.

**Stop or pivot:** Repair the review interface if requests mostly reveal missing information; stop scaling labels without measurable learning yield.

**Metrics:** Fresh-game gain per expert hour; Useful correction yield; Coverage; Regression rate

**Expert time:** Draws only from the H03/H08 shared budget.

**Downstream:** M05

**Sources**

- [Primary source](https://proceedings.mlr.press/v15/ross11a.html)
- [Primary source](https://proceedings.mlr.press/v164/hoque22a.html)
- [Primary source](https://proceedings.mlr.press/v306/lauffer26a.html)

---

### P06 — Compare action labels, acceptable sets and preference learning

**P1 · Stage 2 · Planned · Reviewer H**

**Question:** Which supervision format preserves expert uncertainty while improving decisions efficiently?

**Dependencies:** P02, H05

**Inputs**

- Blind expert actions, acceptable sets and ordinal preferences
- Confidence and missing-information flags
- Source-game partitions

**Method**

1. Compare hard-choice imitation with probability mass on acceptable actions and a direct preference-ranking loss.
2. Treat ties, uncertain choices and unreviewed candidates explicitly.
3. Keep confidence as metadata before deciding whether it is a trustworthy training weight.
4. Match labeled roots and expert time; isolate each loss before combining them.

**Deliverable:** outputs/P06/annotation_loss_ablation.md

**Acceptance / promotion**

- Unchosen actions are not automatically labeled wrong.
- A ranking loss is distinguished from a globally learned reward model.
- Near-tie disagreement is not counted as a severe blunder.

**Stop or pivot:** Keep the simpler action loss if richer labels cost more time without increasing useful signal.

**Metrics:** Acceptable-set mass; Preference consistency; Calibration; Gain per expert minute

**Expert time:** Uses H05 judgments and their existing time allocation.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/abs/1706.03741)

---

### P07 — Screen conservative offline improvement after imitation

**P2 · Stage 3 · Planned · Reviewer L**

**Question:** Can offline return information improve the policy without amplifying unsupported action values?

**Dependencies:** P02, R05, L02

**Inputs**

- Qualified trajectory dataset with behavior/source metadata
- BC control
- Action-value diagnostics

**Method**

1. Select one advantage-weighted or conservative offline method after a targeted primary-source review.
2. Keep BC as the primary control and hold data, actor capacity and update budget fixed.
3. Audit action coverage and extrapolation; do not claim reliable off-policy evaluation without support.
4. Confirm promising changes in exact-simulator full games before deployment.

**Deliverable:** outputs/P07/offline_screen.md

**Acceptance / promotion**

- Algorithm choice and its assumptions are documented before the run.
- No invented behavior probabilities are used.
- A gain in estimated offline value alone is insufficient for promotion.

**Stop or pivot:** Defer when coverage is too narrow or critics cannot rank actions on qualified roots.

**Metrics:** Coverage; Q calibration; Policy drift; Fresh-game strength

**Expert time:** None beyond existing data.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/abs/2110.06169)
- [Primary source](https://arxiv.org/abs/2006.09359)

---

### P08 — Compare specialists, shared adapters and strategic mixtures

**P1 · Stage 3 · Planned · Reviewer E**

**Question:** How small can useful specialization become while retaining shared card knowledge and avoiding regressions?

**Dependencies:** P02, L04, E05

**Inputs**

- Qualified multi-deck data
- Frozen full-deck specialists
- Transfer and opponent suites

**Method**

1. Compare one shared policy, independent specialists and a shared encoder with small deck adapters.
2. Add a learned soft mixture only after the simpler adapter comparison.
3. Route from own known deck and legal evidence about the opponent; do not use hidden matchup labels.
4. Match total stored capacity, training data and compute, and test retention on every untouched deck.

**Deliverable:** outputs/P08/specialization_frontier.md

**Acceptance / promotion**

- Reported model size includes all stored adapters and routing components.
- Benefits extend beyond one taught deck or are clearly labeled narrow.
- New-deck and uncertain-opponent behavior are measured.

**Stop or pivot:** Use independent specialists when shared updates cause regression without a compensating efficiency gain.

**Metrics:** Win rate per deck; Transfer; Total bytes; Inference latency; Retention

**Expert time:** Coverage-gap labels through H03 only.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://huggingface.co/chrismaghuhn/argentum-p1)
- [Primary source](https://github.com/WillWroble/MageZero)

---

## L — RL and credit

Isolate reward propagation, critic quality, population effects and scaling.

### L01 — Audit long-horizon credit and the decision clock

**P0 · Stage 1 · Planned · Reviewer E**

**Question:** Is reward propagation limited by meaningful strategic horizon or inflated mechanical decision counts?

**Dependencies:** I05, P01

**Inputs**

- GAE/discount implementation
- Compression duration mapping
- Paused Dev37 configuration and results when supplied

**Method**

1. Reproduce the exact gamma/lambda semantics, terminal handling and truncation rules.
2. Compare credit decay by raw decision, logical action, meaningful event and turn.
3. Complete the interpretation of the paused lambda screen without treating an unfinished arm as a result.
4. If testing clock changes, preserve actual duration and separate that change from representation compression.

**Deliverable:** outputs/L01/credit_audit.md and one isolated screen proposal

**Acceptance / promotion**

- Lambda one is not described as automatically solving planning.
- Bootstrap, terminal and timeout returns are distinguished.
- Any numerical decay example states its assumptions.

**Stop or pivot:** Repair return/clock errors before expanding RL training.

**Metrics:** Effective credit horizon; Return consistency; Advantage variance; Value calibration

**Expert time:** None.

**Downstream:** L02, M04, M06

**Sources**

- [Primary source](https://arxiv.org/html/2605.19235v1)
- [Primary source](https://web.eecs.umich.edu/~baveja/Options.html)

---

### L02 — Compare GAE with action-value credit and VRPO-style backups

**P1 · Stage 2 · Planned · Reviewer E**

**Question:** Does a better action-value estimator improve learning efficiency with the same actor and game budget?

**Dependencies:** L01, P02, C03

**Inputs**

- Qualified GAE baseline
- Fixed actor/data/compute budget
- Action-ranking diagnostic roots

**Method**

1. Verify the learner on a smaller imperfect-information benchmark before interpreting Magic results.
2. Compare ordinary GAE with one Q-based or VRPO-style estimator using identical actor and rollout budgets.
3. Measure calibration, action ranking and continuation-policy sensitivity.
4. Use matched training seeds and report data collection separately from update compute.

**Deliverable:** outputs/L02/critic_comparison.md and reproducible configs

**Acceptance / promotion**

- The implementation passes its small-game checks.
- No hidden state enters the actor through the critic interface.
- Any improvement appears in fresh complete games, not only lower critic loss.

**Stop or pivot:** If ranking remains no better than simple controls, improve targets or continuation coverage before scaling.

**Metrics:** Learning speed; Q ranking; Advantage variance; Game strength; Total simulations

**Expert time:** None beyond existing diagnostics.

**Downstream:** P07, L03, M03

**Sources**

- [Primary source](https://arxiv.org/html/2605.19235v1)
- [Primary source](https://github.com/nathanlct/IIG-RL-Benchmark)
- [Primary source](https://arxiv.org/abs/2502.08938)

---

### L03 — Test training-only privileged critics with a clean actor boundary

**P1 · Stage 3 · Planned · Reviewer I**

**Question:** Can a history-aware critic use extra training information without biasing or leaking into the deployed policy?

**Dependencies:** L02, A01, I03

**Inputs**

- Actor legal-history state
- Simulator privileged state
- Asymmetric-critic theory review

**Method**

1. Compare history-only, history plus hidden hands, and history plus fuller simulator state.
2. Use a formulation appropriate to partial observability; audit conditioning and gradient paths.
3. Repeat actor hidden-state invariance after training and at export.
4. Measure critic usefulness and playing strength separately.

**Deliverable:** outputs/L03/asymmetric_critic_audit.md

**Acceptance / promotion**

- Privileged tensors cannot enter actor inference or recurrent memory.
- The baseline/gradient argument is stated and reviewed rather than assumed.
- More privileged information earns adoption only through measured benefit.

**Stop or pivot:** Drop privileged features when they introduce bias, leakage or no practical learning gain.

**Metrics:** Gradient/critic diagnostics; Actor invariance; Calibration; Sample efficiency

**Expert time:** None.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/abs/2105.11674)
- [Primary source](https://proceedings.mlr.press/v306/ebi26a.html)

---

### L04 — Build an opponent population and separate exploitation from robustness

**P1 · Stage 2 · Planned · Reviewer E**

**Question:** Are improvements specific to the frozen compatibility opponent or useful across opponents?

**Dependencies:** P02, E01, E02

**Inputs**

- Frozen target
- Qualified policy checkpoints
- External-opponent candidates

**Method**

1. Maintain a narrow target exploiter and a separate population-trained policy.
2. Include older selves, distinct fair-information opponents and held-out styles.
3. Track a cross-play matrix and avoid training against all final opponents.
4. Use population games to diversify continuations without letting weak opponents dominate the curriculum.

**Deliverable:** outputs/L04/opponent_population.json and crossplay report

**Acceptance / promotion**

- Target wins and robustness wins are reported separately.
- Every opponent's information/action interface is qualified.
- Population selection is versioned and independent final opponents remain untouched.

**Stop or pivot:** Label a narrow exploit honestly instead of changing the target after observing success.

**Metrics:** Cross-play matrix; Worst-group performance; Target gain; Style coverage

**Expert time:** Only interpretation of a few strategic failure clusters.

**Downstream:** P08

**Sources**

- [Primary source](https://arxiv.org/abs/2502.08938)
- [Primary source](https://arxiv.org/abs/2303.04096)

---

### L05 — Measure experience, optimization and compute scaling separately

**P1 · Stage 2 · Planned · Reviewer E**

**Question:** Which scarce resource actually limits the next useful improvement?

**Dependencies:** P02, E07, C03

**Inputs**

- Training and data manifests
- Throughput/storage profile
- One or two qualified recipes

**Method**

1. Vary unique games independently from optimization passes where practical.
2. Report decisions, simulations, teacher cost, total parameters and wall time.
3. Measure multiple training seeds for promising settings.
4. Use the smallest worthwhile effect and measured throughput to choose the next scale step.

**Deliverable:** outputs/L05/scaling_frontier.md

**Acceptance / promotion**

- Repeated epochs are not presented as new strategic experience.
- Claims about algorithm families are limited to measured coverage and budgets.
- The next run has a specific bottleneck hypothesis.

**Stop or pivot:** Stop additional optimization when held-out performance saturates and new data is the plausible bottleneck.

**Metrics:** Gain per game; Gain per compute hour; Seed variation; Teacher-cost frontier

**Expert time:** None unless H08 authorizes a data expansion.

**Downstream:** Coordinator synthesis

**Sources**

- Supplied project findings and shared contracts.

---

## S — Beliefs and planning

Generate better choices using fair-information search and exact simulation.

### S01 — Qualify hidden-world sampling and learned beliefs

**P1 · Stage 2 · Planned · Reviewer I**

**Question:** Can a legal observation-history model produce coherent hidden-world samples that help decisions more than a simple valid sampler?

**Dependencies:** I01, I02, I03, R05, P01

**Inputs**

- Versioned actor-visible history and knowledge contract from I01/I02
- Hidden-invariance tests from I03
- Train/validation provenance manifest from R05
- Frozen P02 policy and A01 memory interface
- Declared open- or closed-decklist evaluation setting
- Use explicit qualified history and the frozen policy first; A01/P02 are optional later variants, not entry prerequisites.

**Method**

1. Build a constrained baseline sampler preserving card counts, zones, revealed cards, known ordering, and decklist assumptions; keep unknown archetype uncertainty explicit.
2. Train a belief model only on the training split and compare it with the baseline on held-out histories; evaluate joint samples rather than independent card guesses alone.
3. Test that altered actual hidden states cannot change the sampler when the actor-visible history and sampling seed are unchanged.
4. Keep sampled-world revelations tagged as hypothetical; each continuation actor receives only its own simulated information.
5. Publish a bounded sampling API and calibration report for S02/S04/S05, including cases where the posterior is misspecified.

**Deliverable:** Versioned belief-sampling interface, valid baseline sampler, optional learned sampler, and held-out calibration/invariance report.

**Acceptance / promotion**

- All samples satisfy the declared card/zone/knowledge constraints or fail explicitly.
- Actual hidden-state substitutions leave actor-facing inputs and sampling behavior invariant under common seeds.
- Held-out calibration and downstream usefulness are reported separately; better likelihood alone does not qualify better gameplay.

**Stop or pivot:** Retain the valid baseline sampler if learned beliefs do not improve held-out calibration or later decision quality; repair information or conservation failures before enabling search.

**Metrics:** Constraint violation rate; Held-out log loss/calibration; Archetype calibration when applicable; Sample diversity and runtime; Downstream paired game improvement

**Expert time:** Use existing H06 knowledge first; optional 15–20 minutes to review implausible archetype assumptions, allocated by the coordinator.

**Downstream:** S02, S04, S05

**Sources**

- [Primary source](https://arxiv.org/pdf/2511.07312)
- [Primary source](https://github.com/AtaraxosAI/doudizhu)
- [Primary source](https://arxiv.org/abs/2007.13544)

---

### S02 — Test bounded conservative search over legal beliefs

**P1 · Stage 3 · Planned · Reviewer E**

**Question:** Does bounded search improve the frozen compact actor under a useful latency and simulation budget?

**Dependencies:** S01, I03, I04, P01, E01, E02, E07

**Inputs**

- Qualified S01 sampler and I03 information-boundary tests
- I04 action contract and exact simulator snapshot/restore interface
- Frozen P02 actor/value baseline
- E01 evaluation contract, E02 runner, and E07 performance profile

**Method**

1. Compare no search with prespecified search budgets using the same base policy, matched deal schedules, and logged simulator costs.
2. Aggregate values across valid sampled worlds and use a conservative update anchored to the base policy; preserve uncertainty for close comparisons.
3. Ensure continuation policies observe only their own simulated information and cannot choose incompatible future actions by peeking at sampled worlds.
4. Log candidate coverage, search-policy disagreement, refusal/fallback counts, continuation policies, and actual wall time.
5. Qualify local decision benefit independently within a declared subset before a bounded exploratory teaching pilot; require fresh full-game confirmation before broad teacher claims or scaling.

**Deliverable:** Reproducible bounded-search experiment with qualified information handling, decision traces, latency/strength curves, and a teacher-readiness verdict.

**Acceptance / promotion**

- The information boundary passes I03 for the complete planning path, including masks and error outputs.
- A declared useful scope shows verified local decision benefit or repeatable full-game improvement at a stated cost; local qualification is not a general playing-strength claim.
- All failures and fallbacks remain in outcome accounting; search is not qualified from selected attractive lines.

**Stop or pivot:** Do not distill an unqualified search teacher. If search does not help, diagnose candidate coverage, continuation quality, belief quality, and regularization before expanding the budget.

**Metrics:** Paired win-rate difference and interval; Wall time and simulator calls per decision/game; Teacher disagreement and beneficial-disagreement rate; Fallback/refusal rate; Per-deck and rare-error outcomes

**Expert time:** Optional 20 minutes reviewing a blinded sample of consequential search disagreements; reuse the H03/H05 review queue.

**Downstream:** S03, S04, S05

**Sources**

- [Primary source](https://arxiv.org/pdf/2511.07312)
- [Primary source](https://github.com/AtaraxosAI/doudizhu)
- [Primary source](https://jackmaiorino.github.io/spellbench/b/pauper-ladder-v3/)

---

### S03 — Distill a qualified search teacher through Expert Iteration

**P1 · Stage 3 · Planned · Reviewer E**

**Question:** Can the compact student retain a qualified search teacher's improvement on states the student actually visits?

**Dependencies:** S02, P01, R05, H05, E02

**Inputs**

- S02 teacher-readiness report and frozen teacher configuration
- P05 student-state collection protocol
- R05 game-level split/provenance manifest
- H05 acceptable-action and uncertainty schema
- E02 paired evaluation runner

**Method**

1. Collect student states using the current frozen learner and a versioned training-only selection protocol; reuse P05 procedures when available without waiting for the human comparison to finish.
2. Store actor-visible context, full legal candidates, teacher distributions or confidence-weighted comparisons, and simulator/teacher cost.
3. Train a student with retention data while keeping source games, branches, and near-duplicate histories in one split.
4. Compare the starting actor, live teacher, and distilled student on fresh complete games and report how much teacher advantage survives.
5. Iterate only after a frozen-generation evaluation; measure whether later teachers provide useful new information rather than merely copying the prior.

**Deliverable:** A versioned teacher dataset, distilled checkpoint, provenance manifest, and generation-by-generation improvement ledger.

**Acceptance / promotion**

- The teacher has independently verified benefit in the exact declared teaching scope; local-only qualification permits a bounded exploratory dataset, not a general-expert claim.
- Promotion or scale-up requires useful benefit in fresh full games at lower inference cost without unacceptable deck regressions; a negative pilot can still complete the research task.
- All training labels originate outside the evaluation split, and uncertain/tied choices remain represented.

**Stop or pivot:** If the teacher is stronger but the student fails, investigate learnability, coverage, interface mismatch, and capacity. If the teacher is not stronger, return to S02 rather than multiplying labels.

**Metrics:** Teacher-to-student advantage retention; Full-game win-rate differences; Inference cost reduction; Acceptable-action probability mass; Useful disagreement rate; Unique source games and annotation/simulation cost

**Expert time:** No routine new labeling; at most 15 minutes adjudicating systematic teacher/student conflicts through H03/H05.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/abs/1705.08439)
- [Primary source](https://proceedings.mlr.press/v15/ross11a.html)

---

### S04 — Prototype information-set-consistent local subgame solving

**P2 · Stage 4 · Planned · Reviewer I**

**Question:** Can a bounded combat or stack subgame improve decisions beyond ordinary sampled-world search without exploiting hidden-state knowledge or a weak boundary value?

**Dependencies:** S01, S02, I03, E03

**Inputs**

- S01 belief model/sampler and S02 search baseline
- Qualified L02 action-value interface
- I03 information-set invariance contract
- E03 diagnostic roots drawn only from development data
- Explicit finite subgame boundary and resource budget
- A frozen boundary evaluator suffices for the first scoped test; L02 is an optional improved critic.

**Method**

1. Choose one narrow subgame family and define its legal information sets, response choices, chance events, and continuation boundary.
2. Implement a bounded information-set-consistent solver with a declared approximation and compare it against S02 at matched simulator calls.
3. Probe strategy fusion by constructing indistinguishable hidden worlds and checking that contingent choices use only information actually revealed.
4. Vary the boundary critic and horizon to detect exploitation of leaf-evaluation errors.
5. Evaluate fresh full games using the solver only in its declared domain, accounting for refusals and out-of-domain behavior.

**Deliverable:** A scoped local solver, approximation statement, information-set tests, and a comparison against ordinary search.

**Acceptance / promotion**

- The solved domain and unsupported cases are explicit; no full-Magic equilibrium claim is made.
- Actions remain consistent across indistinguishable histories.
- Any strength gain survives fresh roots and reasonable boundary-value perturbations at matched cost.

**Stop or pivot:** Stop expansion if information sets or boundary values cannot be qualified within budget; use the work as a diagnostic solver rather than a deployed teacher.

**Metrics:** Subgame size and solve budget; Information-set consistency failures; Sensitivity to boundary critic/horizon; Matched-cost action and game improvement; Coverage and refusal rate

**Expert time:** Optional 20 minutes selecting a strategically meaningful subgame family and checking boundary assumptions.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/abs/2007.13544)
- [Primary source](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/)

---

### S05 — Learn an exact-simulator query controller

**P2 · Stage 4 · Planned · Reviewer I**

**Question:** Can a small agent learn which branches to simulate and when to commit more efficiently than fixed search?

**Dependencies:** S01, S02, I02, I03, E07

**Inputs**

- Qualified S01 sampled-world interface
- S02 fixed-search baseline and cost accounting
- A01 separation of factual memory and hypothetical working state
- I03 tool-output information-boundary tests
- E07 simulator and model runtime profile

**Method**

1. Define a bounded structured tool grammar for proposing, expanding, resetting, comparing, and committing actions; return compact branch summaries with provenance.
2. Use exact simulator transitions over legal belief particles; prevent sampled revelations, refusal details, or masks from leaking actual hidden state.
3. Train a query controller with explicit query/cost accounting and reset semantics that preserve real-game memory.
4. Run an equal-simulator-call comparison to test allocation quality and a separate equal-wall-time comparison to test practical value; include belief, controller, inference, failed-call and batching costs. Withheld/shuffled-result arms are diagnostics.
5. Inspect whether queries change final decisions beneficially and whether the controller can transfer to fresh matchups.

**Deliverable:** A versioned simulator-tool protocol, learned controller prototype, query transcripts, and matched-cost information-use evaluation.

**Acceptance / promotion**

- The complete tool path passes I03, including hypothetical-memory contamination checks.
- The controller improves strength or efficiency against fixed search at a declared budget.
- A diagnostic confirms that returned simulation information is actually used; plausible-looking queries alone do not qualify planning.

**Stop or pivot:** If the controller ignores results or merely imitates a fixed search schedule, retain fixed search and simplify the summaries or training objective before adding tool types.

**Metrics:** Wins per wall-time budget; Simulator calls including failures; Useful-query rate; Decision change after results; Results-withheld degradation; Hypothetical-memory contamination rate

**Expert time:** No routine expert play; optional 15 minutes reviewing whether query summaries omit strategically important information.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://papers.neurips.cc/paper_files/paper/2023/hash/4761fab863f0900d90cf601fce6d5155-Abstract-Conference.html)
- [Primary source](https://stephen-c.com/projects/thinker/)

---

### S06 — Build restricted tactical proof and tablebase diagnostics

**P2 · Stage 3 · Planned · Reviewer I**

**Question:** Can explicitly bounded tactical domains supply trustworthy diagnostics or training targets without being mistaken for general strategic competence?

**Dependencies:** I01, I03, I04, R05, E03

**Inputs**

- Qualified observation/action contracts from I01/I03/I04
- R05 split manifest
- Development-only E03 roots
- Declared finite card/mechanic/horizon scope and information assumptions

**Method**

1. Select a finite tactical family such as deterministic payment legality or a bounded fully specified combat; state exactly what is proved and what remains heuristic.
2. Enumerate legal alternatives with the exact engine and independently verify certificates or solved labels on a held-out subset.
3. Keep perfect-information puzzle results separate from fair-information gameplay; do not expose hidden solutions to the deployed actor.
4. Generate training instances and diagnostic instances from disjoint roots/templates and preserve reconstruction provenance.
5. Measure transfer to ordinary complete games before using tactical success to justify broader training.

**Deliverable:** A scoped solved corpus or verifier with certificates, coverage limits, separate split manifests, and a natural-game transfer report.

**Acceptance / promotion**

- Every claimed proof is valid only within an explicit finite scope and information setting.
- Certificates replay through the exact engine and independent checks agree.
- Solved diagnostics do not contaminate the final benchmark or become evidence of general Magic mastery.

**Stop or pivot:** If exact enumeration is infeasible, relabel outputs as approximate search evidence; do not retain proof/tablebase terminology.

**Metrics:** Verified certificate rate; Domain coverage; Enumeration/runtime cost; Held-out tactical accuracy; Natural-game transfer; Information-setting violations

**Expert time:** Optional 20 minutes defining useful tactical scope and reviewing misleading edge cases.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/abs/2007.13544)
- [Primary source](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/)

---

## A — Architecture

Test memory, repeated computation and planning mechanisms independently.

### A01 — Add persistent memory of legally available history

**P1 · Stage 2 · Planned · Reviewer I**

**Question:** Does persistent legal-history memory improve decisions that the current snapshot cannot distinguish?

**Dependencies:** I01, I02, I03, P01, E03

**Inputs**

- I01 observation schema and I02 remembered-information contract
- I03 invariance fixtures
- P01 candidate-scoring baseline
- E03 development diagnostics involving prior reveals, ordering, and opponent actions

**Method**

1. Implement a compact recurrent or bounded-history encoder using only real actor-visible events; separate factual memory from hypothetical planning state.
2. Compare snapshot-only and history-aware actors with the same action head and controlled capacity/training budget.
3. Test same-board/different-known-history examples and same-history/different-hidden-world examples.
4. Verify game resets, branch resets, seat changes, and replay restoration so memory cannot carry information across unrelated games.
5. Evaluate fresh complete games and document which failures were repaired by history rather than additional within-decision computation.

**Deliverable:** A versioned legal-memory interface, memory-capable baseline, reset/invariance tests, and controlled outcome report.

**Acceptance / promotion**

- Previously known information remains available without introducing hidden-state leakage.
- Real memory cannot be updated by hypothetical simulator revelations.
- History-aware gains are measured against a controlled snapshot baseline and include whole-game results.

**Stop or pivot:** If memory does not help, audit event coverage and label dependence before adding depth; if required history is absent from capture, return to I02/D02.

**Metrics:** Known-information retention accuracy; Reset/restoration parity; Hidden-invariance failures; History-dependent decision accuracy; Paired full-game outcomes; Memory and inference cost

**Expert time:** Reuse H07 history diagnostics; optional 10 minutes validating a small set of memory-dependent decisions.

**Downstream:** L03, A02

**Sources**

- [Primary source](https://arxiv.org/abs/2105.11674)
- [Primary source](https://proceedings.mlr.press/v306/ebi26a.html)

---

### A02 — Compare shared-depth reasoning at one, two, four, and eight loops

**P1 · Stage 3 · Planned · Reviewer E**

**Question:** Does repeated computation within a decision improve the structured policy beyond persistent memory and ordinary depth?

**Dependencies:** A01, P02, E03, E07

**Inputs**

- Frozen A01 state/history encoder and P02 training targets
- E03 held-out decision metrics
- E07 actual runtime/memory measurements
- Fixed train/validation manifests and promotion endpoint

**Method**

1. Hold the information and action interfaces fixed and compare one-pass, two/four/eight shared-core applications, and untied-depth controls.
2. Report equal-parameter, equal-training-budget, and equal-inference-compute comparisons separately rather than claiming one control matches all three.
3. Train within measured resource limits and record per-iteration candidate distributions, latency, and parameter counts.
4. Evaluate fresh complete games and rare consequential errors across multiple training seeds.
5. Check whether later loops improve, plateau, or reverse decisions; distinguish repeated computation from added history.

**Deliverable:** A controlled recurrent-depth experiment matrix, checkpoints, per-loop traces, and strength/cost curves.

**Acceptance / promotion**

- All arms share the same legal information, targets, and evaluation contract.
- At least one recurrent setting offers a repeatable strength or efficiency advantage under an explicitly matched comparison.
- Parameter count, training compute, inference latency, and seed variability are all reported.

**Stop or pivot:** If repeated depth only sharpens incorrect preferences or fails matched controls, retain the simple actor and investigate data/targets before increasing loop count.

**Metrics:** Paired win-rate difference; Acceptable-action probability by loop; Critical-error rate; Training compute; Inference wall time/FLOPs; Parameter count; Seed variability

**Expert time:** No new expert dataset; use existing H05 labels and H07 diagnostics.

**Downstream:** A03, A04

**Sources**

- [Primary source](https://arxiv.org/abs/2609.37432)
- [Primary source](https://github.com/camail-official/LoopedActor)
- [Primary source](https://research.google/pubs/universal-transformers/)

---

### A03 — Isolate deep supervision, depth extrapolation, and overthinking

**P2 · Stage 4 · Planned · Reviewer E**

**Question:** Are recurrent-depth gains due to useful iterative reasoning, intermediate supervision, or a training confound, and do extra loops generalize?

**Dependencies:** A02, P02, E03, E05

**Inputs**

- A02 qualified recurrent and untied controls
- P02/H05 labels with acceptable alternatives
- E03 diagnostics and E05 transfer splits
- Prespecified training-depth and evaluation-depth ranges

**Method**

1. Compare final-only supervision and intermediate/deep supervision with identical inputs, data, and controlled budgets.
2. Evaluate at trained and modestly larger loop depths while recording decision revisions and confidence.
3. Test withheld mechanics/combinations and longer dependency chains without changing the held-out split after inspecting failures.
4. Measure whether recurrence converges, oscillates, or overthinks; do not equate stable logits with correctness.
5. Report which mechanism accounts for improvement and retain the simplest supported training recipe.

**Deliverable:** A supervision/depth ablation report with per-loop correctness, transfer behavior, and failure taxonomy.

**Acceptance / promotion**

- Supervision and recurrence effects are separated by matched controls.
- Depth extrapolation claims use genuinely held-out structures and fresh games.
- Any degradation from additional loops is disclosed and bounded in the deployment configuration.

**Stop or pivot:** If larger depth harms transfer or only improves training fit, cap depth and revise supervision rather than presenting recurrence as an unlimited reasoning resource.

**Metrics:** Correctness/acceptable-action mass by iteration; Overthinking and reversal rate; Transfer performance; Full-game outcomes; Compute-normalized improvement

**Expert time:** Optional 10 minutes reviewing representative decision reversals already selected by E03.

**Downstream:** A04

**Sources**

- [Primary source](https://arxiv.org/html/2510.04871v1)
- [Primary source](https://arxiv.org/abs/2604.07822)

---

### A04 — Learn adaptive halting and allocation of reasoning compute

**P2 · Stage 4 · Planned · Reviewer E**

**Question:** Can the actor retain useful recurrent reasoning while spending less compute on routine decisions?

**Dependencies:** A02, A03, E03, E07

**Inputs**

- A02/A03 evidence that some additional loops help
- E07 latency/throughput profiles
- E03 consequential-error measurements
- Frozen strength-retention and compute-saving thresholds

**Method**

1. Start from a qualified fixed-loop actor and compare fixed depth, policy-stability halting, and learned benefit/cost halting.
2. Train halting only on training positions using later-loop improvement or qualified decision targets; retain uncertain and confidently wrong examples.
3. Measure actual batch/runtime behavior, including overhead and tail latency, rather than only average loop count.
4. Evaluate all-decision and rare-critical-choice performance with a random audit sample.
5. Check that halting cannot suppress valid actions or silently switch to a handwritten strategic default.

**Deliverable:** A bounded adaptive-compute actor and a strength-versus-latency report with critical-error accounting.

**Acceptance / promotion**

- The adaptive actor meets the prespecified strength-retention criterion and reduces actual measured cost.
- Critical missed-action errors do not disappear inside aggregate accuracy.
- The stopping rule is treated as a compute decision, not a certificate that the chosen move is correct.

**Stop or pivot:** Use fixed depth if learned halting adds overhead, stops confidently on bad moves, or loses the benefit established in A02.

**Metrics:** Mean and tail decision latency; Loops per decision; Strength retention; Critical false-halt rate; Actual throughput; Compute savings by action category

**Expert time:** Reuse expert labels; at most 10 minutes reviewing false-halting examples.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/abs/1603.08983)
- [Primary source](https://github.com/camail-official/LoopedActor)
- [Primary source](https://arxiv.org/abs/2604.07822)

---

### A05 — Qualify a bounded LLM as a diagnostic or intermittent teacher

**P2 · Stage 3 · Planned · Reviewer E**

**Question:** Does an unchanged LLM provide sufficiently useful decisions on the exact legal interface to justify any teaching or analysis cost?

**Dependencies:** H02, H05, I01, I02, I03, I04, E01, E07

**Inputs**

- H02/H05 expert labels, ties, confidence, and disclosure rules
- Qualified observation/history/action contracts
- E01 matched evaluation protocol
- E07 latency and cost logging
- A named frozen model/version and explicit token/tool budget

**Method**

1. Evaluate an unchanged model on a bounded, blinded sample and fresh complete games before fine-tuning or expanding its role.
2. Constrain outputs to legal structured actions while logging all retries, refusals, invalid attempts, and any fallback separately.
3. Compare its decisions with expert acceptable-action sets and the compact baseline under the same legal information.
4. Test selective use on ambiguous student states or short plans, then verify legality and downstream benefit with the engine/evaluator.
5. Treat natural-language explanations as claims to inspect, not proof of strategic correctness or automatic training labels.

**Deliverable:** A model/version-specific qualification report identifying useful teacher/diagnostic roles, failure modes, and costs.

**Acceptance / promotion**

- Teacher status requires measured decision or game benefit; fluency and benchmark reputation do not suffice.
- No heuristic rescue or retry cost is hidden from reporting.
- The deployed model receives no hindsight or privileged hidden state.

**Stop or pivot:** If the LLM is weaker or too costly, retain it only for non-labeling analysis/programming tasks; do not scale demonstrations or fine-tune from its unqualified decisions.

**Metrics:** Expert-acceptable action rate; Severity-weighted disagreement; Paired game outcomes; Invalid/retry/fallback rate; Cost and latency per useful label; Outcome leakage incidents

**Expert time:** Reuse H02/H05 data; optional 15 minutes adjudicating a small blinded disagreement sample.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://glimmerindex.com/bench/mtg)
- [Primary source](https://github.com/wingedsheep/argentum-engine)

---

### A06 — Test a bounded latent dynamics or predictive-representation hypothesis

**P2 · Stage 4 · Planned · Reviewer E**

**Question:** Can a narrow latent predictive model improve a measured simulator bottleneck, temporal abstraction, representation learning or credit assignment beyond a matched simple control?

**Dependencies:** E07, R05, E03, I03, P01

**Inputs**

- E07 profile demonstrating exact-simulator cost is a material bottleneck
- Qualified S02 or S05 planner and error budget
- R05 exact training transitions with legal observation provenance
- E03 action-discrimination metrics and frozen exact-simulation control

**Method**

1. Register one explicit entry hypothesis: reduce a measured useful-planner bottleneck, learn a reusable predictive representation from partial trajectories, or improve temporal abstraction/credit. Keep exact transitions as the default.
2. Train a narrow latent model for the declared supported domain and retain the exact simulator as the reference and fallback.
3. Measure multi-step error, action ranking, uncertainty, and sensitivity to model exploitation on held-out trajectories.
4. Compare the proposed latent component with a matched no-latent control; for planning studies report equal-wall-time and equal-call or simulation-equivalent comparisons separately. For representation studies match data and optimization.
5. Probe whether the planner selects unrealistic high-value imagined states; qualify any fallback behavior and its cost.

**Deliverable:** A bottleneck justification, scoped latent-model prototype, model-error audit, and matched-cost comparison with exact simulation.

**Acceptance / promotion**

- The entry hypothesis and simplest relevant control are stated; this card does not run merely because world models are fashionable.
- Prediction, action discrimination and fresh-game consequences are evaluated separately; exact-simulator checks constrain claims about imagined dynamics.
- Failures remain bounded to an explicit scope and model exploitation is investigated.

**Stop or pivot:** Defer when no concrete bottleneck or learning hypothesis exists; abandon a replacement transition model when exploitation or cumulative errors erase its benefit. A well-supported negative result completes the study.

**Metrics:** Exact-simulator fraction of runtime; Multi-step transition/representation error; Action-ranking error; Model-exploitation frequency; Full-game strength per second; Fallback frequency and cost

**Expert time:** None initially; optional 10 minutes reviewing strategically misleading imagined transitions.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://papers.neurips.cc/paper_files/paper/2023/hash/4761fab863f0900d90cf601fce6d5155-Abstract-Conference.html)
- [Primary source](https://stephen-c.com/projects/thinker/)

---

## M — Semantics and strategy

Learn compositional rules, conditional plans and resource values.

### M01 — Audit card-semantics coverage and define an executable rules representation

**P0 · Stage 1 · Planned · Reviewer I**

**Question:** Which card distinctions are represented faithfully, which remain opaque, and what minimal rules representation can support action selection and transfer?

**Dependencies:** I01, I04, R05

**Inputs**

- I01 entity/observation contract
- I04 action semantics and supported card/mechanic inventory
- R05 source/provenance manifest
- Existing semantic extractor output and known opaque cases from the supplied findings

**Method**

1. Inventory every supported card's costs, modes, target restrictions, timing, triggers, conditions, and state-dependent effects.
2. Map extracted semantics to exact engine behavior and classify each field as exact, partial, opaque, or unsupported.
3. Define a versioned structured rules representation with explicit unknowns; preserve object references and numeric relationships instead of flattening everything into counts.
4. Generate execution-grounded checks for relevant distinctions and report collisions where different effects receive the same representation.
5. Publish a compact interface usable by P03 and M02 without requiring their implementation or outcomes.

**Deliverable:** A card/mechanic coverage matrix, versioned semantic representation, opaque-case backlog, and execution-grounded conformance report.

**Acceptance / promotion**

- Opaque behavior is explicit and never silently encoded as absent.
- The representation preserves supported costs, targeting, and timing distinctions required by I04.
- P03 can consume the interface without a circular dependency on a factorized decoder.

**Stop or pivot:** Restrict claims and training scope if important effects remain opaque; do not interpret a larger vocabulary as evidence of semantic completeness.

**Metrics:** Exact/partial/opaque coverage by mechanic; Representation collision count; Execution conformance rate; Unsupported action coverage; Encoding cost

**Expert time:** Optional 20–30 minutes prioritizing opaque mechanics that matter strategically; reuse existing H06 explanations.

**Downstream:** M02, M03

**Sources**

- [Primary source](https://arxiv.org/abs/2407.05879)
- [Primary source](https://github.com/mtg-kernel/mtg-kernel)

---

### M02 — Train on executable semantic contrasts and measure compositional transfer

**P1 · Stage 3 · Planned · Reviewer E**

**Question:** Do execution-grounded contrasts teach transferable card interactions beyond identity memorization?

**Dependencies:** M01, P02, R05, E05, H05

**Inputs**

- M01 qualified semantic representation
- Frozen P02 baseline
- R05 group/split manifest
- E05 withheld card/mechanic/combination protocol
- H05 acceptable-action conventions for ambiguous outcomes

**Method**

1. Generate legal contrasts changing one supported effect, cost, target restriction, mode, timing rule, or condition; mark synthetic variants explicitly.
2. Use exact execution to label immediate mechanical distinctions and qualified outcomes/preferences for strategic distinctions.
3. Split by original game, card family, contrast template, and withheld effect combination as required by E05.
4. Compare identity-only, correct semantics, unchanged parent, and carefully interpreted shuffled-semantics controls under matched budgets.
5. Evaluate natural complete games as well as synthetic/withheld diagnostics so compositional training does not become a puzzle-only result.

**Deliverable:** A versioned contrast corpus with observed/inferred labels, transfer splits, and controlled semantic-ablation report.

**Acceptance / promotion**

- Mechanical truth and strategic preference labels are distinguished.
- Transfer claims use genuinely withheld structures and natural-game evaluation.
- Correct semantics must beat a meaningful baseline; beating only shuffled inputs is insufficient.

**Stop or pivot:** If gains occur only on synthetic templates or disappear against identity-only controls, revise the contrast distribution or stop claiming strategic transfer.

**Metrics:** Held-out mechanic/combination accuracy; Natural-game win-rate difference; Few-example adaptation rate; Semantic collision/error rate; Synthetic-to-natural transfer gap

**Expert time:** Optional 20 minutes validating strategic contrast labels; mechanical labels should come from the engine.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/abs/2407.05879)
- [Primary source](https://arxiv.org/html/2605.06066v1)

---

### M03 — Learn conditional strategic concepts and resource values

**P2 · Stage 3 · Planned · Reviewer E**

**Question:** Can contextual concepts such as role, interaction reserve, and resource opportunity cost improve action values without becoming rigid strategic rules?

**Dependencies:** H06, H05, M01, P02, L02, R05

**Inputs**

- H06 expert concept interviews with exceptions and conditions
- H05 confidence/tie schema
- M01 semantics and P02 policy baseline
- Qualified L02 action-value targets
- R05 clean provenance/splits

**Method**

1. Translate expert statements into conditional, falsifiable annotations with required observations, exceptions, and uncertainty; avoid universal bonuses such as always save removal.
2. Estimate resource values through feasible action comparisons and qualified continuations, keeping identities, timing, and belief context.
3. Train concept or resource-value heads as auxiliary predictions and compare no-head and capacity-matched controls.
4. Intervene on a concept input or relevant public fact to test whether the policy uses it where it should, without interpreting intervention alone as causal proof.
5. Evaluate gradient interference, action ranking, held-out role changes, and complete games.

**Deliverable:** A contextual concept schema, annotated examples and exceptions, auxiliary-head experiment, and evidence of use or non-use.

**Acceptance / promotion**

- Concept labels distinguish expert belief from engine fact and preserve uncertainty.
- A model cannot be promoted solely for predicting appealing concepts or producing explanations.
- Any claimed benefit survives capacity controls and fresh-game evaluation.

**Stop or pivot:** If concepts are ignored, contradictory, or harm policy learning, retain them as diagnostics; do not convert them into fixed rewards to force the desired appearance.

**Metrics:** Concept calibration; Conditional resource-value ranking; Policy sensitivity to relevant interventions; Gradient interference; Held-out role-change errors; Full-game outcomes

**Expert time:** Use H06 interview output; optional 20–30 minutes articulating exceptions and reviewing conditional comparisons.

**Downstream:** M04

**Sources**

- [Primary source](https://arxiv.org/html/2605.06066v1)
- [Primary source](https://proceedings.mlr.press/v306/ebi26a.html)

---

### M04 — Compare reward shaping with auxiliary concepts and terminal objectives

**P2 · Stage 4 · Planned · Reviewer E**

**Question:** Does a proposed expert-informed reward provide useful credit without changing the desired strategy or encouraging proxy exploitation?

**Dependencies:** M03, L01, P02, E01, E03

**Inputs**

- M03 conditional concept definitions and failure cases
- L01 decision-clock/discount contract
- P02 terminal-objective baseline
- E01 evaluation and E03 diagnostic contracts
- An explicit proposed reward formula and intended interpretation

**Method**

1. Keep terminal-only learning and concept-as-auxiliary learning as controls; register reward shaping as a separate experimental intervention.
2. State assumptions needed for any policy-invariance claim and verify that partial observability, duration, and memory handling satisfy them before using such language.
3. Probe incentives with reachable counterexamples where the proxy conflicts with winning, including sacrificing material, spending removal, or accepting damage.
4. Compare matched learning curves, complete-game outcomes, and behavioral changes while logging each reward component.
5. Document whether apparent progress reflects better terminal outcomes or merely increased proxy reward.

**Deliverable:** A reward-specification review, proxy-exploitation tests, and terminal-versus-auxiliary-versus-shaped comparison.

**Acceptance / promotion**

- The desired terminal objective remains explicit and separate from explanatory concepts.
- Proxy gains cannot promote a policy without independent full-game improvement.
- No theoretical preservation claim is made without the required state, discount, and duration assumptions.

**Stop or pivot:** Reject or revise a shaping term when it rewards demonstrably losing behavior; prefer auxiliary supervision if useful knowledge does not require changing rewards.

**Metrics:** Terminal win-rate and learning speed; Proxy/terminal divergence; Reward-component totals; Counterexample failure rate; Behavioral regressions; Sensitivity to shaping scale

**Expert time:** Optional 20 minutes proposing counterexamples to each reward term; do not ask the expert to hand-tune a universal cost function.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://arxiv.org/html/2605.06066v1)
- [Primary source](https://arxiv.org/abs/2105.11674)

---

### M05 — Build an automatic curriculum from verified model failures

**P1 · Stage 3 · Planned · Reviewer E**

**Question:** Can automatically targeted practice improve general play more efficiently than uniform data collection?

**Dependencies:** P05, H03, H05, R05, E03, E05

**Inputs**

- P05 student trajectory collection
- H03 active-review queue and H05 label uncertainty
- R05 grouped split/provenance contract
- E03 failure taxonomy and E05 transfer evaluation
- A fixed random-sampling reference allocation

**Method**

1. Select training roots using qualified teacher disagreement, consequential errors, uncertainty, and a retained random sample; log every selection probability.
2. Generate legal reachable variants through deck/deal/history changes while preserving information constraints and excluding evaluation roots.
3. Mix targeted examples with ordinary complete games so training does not collapse onto isolated puzzles or one deck.
4. Compare targeted and uniform collection at equal expert, simulation, and optimization budgets.
5. Refresh the curriculum only from training/development evidence and report whether solved failures recur in new contexts.

**Deliverable:** A versioned curriculum generator, selection ledger, targeted/uniform comparison, and transfer report.

**Acceptance / promotion**

- Curriculum inputs and variants remain outside the sealed test and respect game-level grouping.
- Selection bias is explicit and evaluation includes an unbiased random sample.
- Benefits extend beyond repeated templates and appear in fresh complete games or faster learning.

**Stop or pivot:** Reduce targeting if it overfits a failure catalogue, neglects routine play, or consumes more expert time per useful improvement than uniform collection.

**Metrics:** Improvement per expert minute; Improvement per simulation/optimization budget; Failure recurrence on new contexts; Coverage by deck/action family; Natural-game outcomes; Targeted-versus-random sampling proportions

**Expert time:** Use the H03 queue; optional 15 minutes per review cycle within the coordinator's shared expert-time cap.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://proceedings.mlr.press/v162/parker-holder22a.html)
- [Primary source](https://proceedings.mlr.press/v15/ross11a.html)

---

### M06 — Learn interruptible strategic options without removing legal choices

**P2 · Stage 4 · Planned · Reviewer I**

**Question:** Can learned compound actions improve exploration and credit while preserving strategic timing and opponent responses?

**Dependencies:** I04, I05, L01, P02, H04, H05, R05

**Inputs**

- I04 action contract and I05 exact forced-event compression
- L01 duration/reward/discount accounting
- P02 baseline and H04 takeover trajectories
- H05 acceptable-plan/choice annotations
- R05 provenance and disjoint split manifests

**Method**

1. Mine candidate sequences from qualified trajectories and define learned initiation, continuation, and termination policies rather than handwritten strategic defaults.
2. Preserve meaningful response windows, optional costs, target choices, and public-information changes; expose primitive actions as a fallback choice.
3. Keep factual memory separate from a plan's hypothetical assumptions and reconsider on interruption or new information.
4. Compare primitives, exact forced compression, and learned options with explicit controls for changed decision clock and action-length bias.
5. Evaluate partial attacks, mana-source preservation, disrupted combos, and recovery in fresh complete games.

**Deliverable:** A scoped learned-option library with interruption semantics, duration accounting, replay traces, and a primitive-policy comparison.

**Acceptance / promotion**

- Options do not silently suppress any supported strategic alternative or opponent opportunity.
- Exact forced compression and learned strategic options have separate correctness/strength claims.
- The joint probability of model-selected components and elapsed duration are accounted for correctly in learning.
- Any gain survives fresh games and critical timing/argument diagnostics.

**Stop or pivot:** Reject an option that wins by bypassing response windows or hard-coded strategic repair; simplify or retain primitive control when interruption behavior is unreliable.

**Metrics:** Decision-count and latency reduction; Option interruption correctness; Critical timing/argument errors; Full-game win-rate difference; Primitive fallback usage; Credit sensitivity to duration; Joint-action probability consistency

**Expert time:** Reuse H04/H05 trajectories; optional 20 minutes validating meaningful interruption conditions and plan exceptions.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://web.eecs.umich.edu/~baveja/Options.html)
- [Primary source](https://ics.uci.edu/~dechter/courses/ics-295/winter-2018/papers/Sutton-Precup-Singh-AIJ99.pdf)

---

## E — Evaluation

Protect interpretable comparisons, independent evidence and reproducibility.

### E01 — Predeclare evaluation partitions and interpretable success criteria

**P0 · Stage 0 · Planned · Reviewer C**

**Question:** What evidence is needed to distinguish a real improvement from noise or benchmark reuse?

**Dependencies:** C01, C02

**Inputs**

- C01 suites
- Source-game grouping contract
- Compute and smallest-worthwhile-effect assumptions

**Method**

1. Separate training, development diagnostics, confirmation and sealed final game schedules.
2. Keep originating games, branches, reconstructions and permitted duplicate lineage in one partition.
3. Predeclare primary outcomes, subgroup checks, stopping rules and failure handling.
4. Choose confirmation size from effect size and pairing structure; use the original 200-game result only as a development screen.

**Deliverable:** outputs/E01/evaluation_protocol.md and partition manifests

**Acceptance / promotion**

- Repeatedly inspected diagnostic states are not called a sealed final test.
- Observed 70 wins and an inferential claim about 70% population strength are distinct.
- Aborted/crashed games and exclusions cannot silently improve the score.

**Stop or pivot:** Redesign the comparison if its planned precision cannot resolve the effect worth pursuing.

**Metrics:** Planned precision; Independent clusters; Contamination incidents

**Expert time:** No labels requested until H07 is scoped.

**Downstream:** C03, R05, H03, H07, L04, S02, A05, M04, E02, E03, E05

**Sources**

- [Primary source](https://agarwl.github.io/rliable/)

---

### E02 — Implement paired, reproducible game evaluation with proper uncertainty

**P0 · Stage 1 · Planned · Reviewer L**

**Question:** Can the runner estimate policy differences without confusing shared deals or training seeds with independent samples?

**Dependencies:** E01, I04, E07

**Inputs**

- Frozen suite and model identities
- Multiple independent deal/seat clusters per matchup
- Qualified engine runner

**Method**

1. Use paired candidate/control schedules with repeated independent deals per matchup.
2. Store all paired outcomes and predeclared failure categories.
3. Estimate uncertainty respecting deal/seat clusters, matchup weighting and training-seed variation.
4. Use common randomness only when chance events remain semantically aligned after branching.

**Deliverable:** outputs/E02/runner_manifest.json and statistics report

**Acceptance / promotion**

- One pair per matchup is not treated as enough to estimate within-matchup deal variation.
- The paired difference can be recomputed from stored outcomes.
- Natural endings, engine failures, timeouts and human intervention are distinguishable.

**Stop or pivot:** Fix reproducibility or cluster accounting before ranking close models.

**Metrics:** Paired effect interval; Independent deals; Reproduction rate; Failure rate

**Expert time:** None.

**Downstream:** P01, L04, S02, S03, E04, E06, E08

**Sources**

- [Primary source](https://agarwl.github.io/rliable/)

---

### E03 — Create decision diagnostics that measure the important mistakes

**P0 · Stage 1 · Planned · Reviewer H**

**Question:** Which strategic errors improve or regress even when aggregate imitation accuracy looks stable?

**Dependencies:** H02, H05, E01

**Inputs**

- Blind expert judgments
- Action-family taxonomy
- Random and selected roots with source lineage

**Method**

1. Measure pass/act errors, missed interaction, attack/block quality and target/payment mistakes separately.
2. Score acceptable-action mass, ties and severity instead of exact agreement alone.
3. Report random-distribution diagnostics separately from intentionally difficult review cases.
4. Use diagnostic results to explain full-game changes without treating expert opinion as exact win probability.

**Deliverable:** outputs/E03/decision_scorecard.md

**Acceptance / promotion**

- Missing information and uncertain labels are excluded or handled explicitly.
- A critical missed response cannot disappear inside many easy passes.
- Teacher/search disagreement is assessed for benefit, not celebrated by itself.

**Stop or pivot:** Revise the diagnostic if it rewards human-looking play while missing observed gameplay regressions.

**Metrics:** Severity-weighted errors; Family macro scores; Acceptable-set mass; Calibration

**Expert time:** Existing H05/H07 allocation only.

**Downstream:** P04, P05, S04, S06, A01, A02, A03, A04, A06, M04, M05, E08

**Sources**

- Supplied project findings and shared contracts.

---

### E04 — Qualify external baselines and benchmark adapters

**P1 · Stage 2 · Planned · Reviewer I**

**Question:** Which public MTG results can be compared fairly with this project's all-decision policy?

**Dependencies:** E02, D05, D06

**Inputs**

- Spellbench/Basilisk, Argentum, MageZero, DraftZero and mage-bench interfaces
- Current target interface
- Available releases

**Method**

1. Build a matrix of rules engines, supported cards, strategic subdecisions, visibility and search budgets.
2. Separate native reproduction from ported compatibility opponents.
3. Audit auto-tapping, auto-passing and heuristic target/combat helpers.
4. Run only supported fair comparisons and keep unavailable/private artifacts marked as such.

**Deliverable:** outputs/E04/external_comparison_matrix.md

**Acceptance / promotion**

- No cross-format rating is presented as a direct strength ordering.
- Heuristic assistance and information advantages are disclosed.
- Source-reported results are not described as reproduced.

**Stop or pivot:** Use a public project as an architecture reference when a fair gameplay adapter is unavailable.

**Metrics:** Interface coverage; Native parity; Assisted subdecisions; Reproducible baselines

**Expert time:** Only review strategic comparability if the matrix reveals a material ambiguity.

**Downstream:** Coordinator synthesis

**Sources**

- [Primary source](https://jackmaiorino.github.io/spellbench/models.html)
- [Primary source](https://huggingface.co/chrismaghuhn/argentum-p1)
- [Primary source](https://github.com/danieljbrooks/draft-zero)
- [Primary source](https://mage-bench.com/docs/about/)

---

### E05 — Measure transfer across cards, decks, formats and opponents

**P1 · Stage 2 · Planned · Reviewer M**

**Question:** Which parts of learned play generalize beyond the examples and matchup labels used in training?

**Dependencies:** E01, R05

**Inputs**

- Coverage manifests
- Card/deck family definitions
- Opponent and format manifests

**Method**

1. Define held-out deck variants, card combinations and opponents before architecture selection.
2. Separate Limited-to-Pauper transfer from in-format learning.
3. Keep BO3 sideboarding and between-game adaptation as a separately scoped suite if selected.
4. Report worst-covered groups and untouched-deck regressions alongside averages.

**Deliverable:** outputs/E05/transfer_manifest.json and scorecard specification

**Acceptance / promotion**

- The source format's success is not assumed to transfer to the target format.
- A model sees no hidden opponent-deck label unless the suite permits open lists.
- Card semantics claims use held-out combinations or families, not only familiar identities.

**Stop or pivot:** State the method's useful scope narrowly when transfer fails; investigate data/representation gaps.

**Metrics:** Held-out family strength; Worst-group errors; Regression; Format gap

**Expert time:** Strategic grouping advice through the coordinator, not another labeling campaign.

**Downstream:** P08, A03, M02, M05, E06

**Sources**

- [Primary source](https://arxiv.org/abs/2407.05879)

---

### E06 — Run a sealed final evaluation for a frozen chosen candidate

**P1 · Stage 4 · Planned · Reviewer C**

**Question:** What strength can be claimed for the chosen system on untouched games under the declared protocol?

**Dependencies:** E02, E05, E08, C03

**Inputs**

- Frozen candidate and all adapters
- Sealed game schedule
- Independent confirmation packet

**Method**

1. Freeze all selection, routing, search and timeout settings before revealing final games.
2. Run the predeclared suite and retain every attempt and failure category.
3. Report counts, matchup weighting, uncertainty, cost and opponent limitations together.
4. Create a new final schedule for later changes instead of tuning on this one.

**Deliverable:** outputs/E06/final_evaluation_report.md

**Acceptance / promotion**

- The final result is autonomous and actor-information clean.
- 70/100 is described as an observed target result unless stronger inference is justified.
- A complete reproducibility packet accompanies the conclusion.

**Stop or pivot:** Invalidate and replace contaminated final schedules; preserve the record of why.

**Metrics:** Final game score; Effect interval; Latency/cost; Coverage and failures

**Expert time:** No final answers solicited during candidate selection.

**Downstream:** Coordinator synthesis

**Sources**

- Supplied project findings and shared contracts.

---

### E07 — Profile throughput, storage and resumable experiments

**P0 · Stage 0 · Planned · Reviewer I**

**Question:** Can planned experiments finish reproducibly within measured machine and storage limits?

**Dependencies:** C02

**Inputs**

- Available execution environment
- Checkpoint format
- Simulation runner and expected log schema

**Method**

1. Measure engine, encoder, policy and search costs separately on representative states.
2. Record wall time, simulation steps, CPU/GPU use, memory, disk growth and failed calls.
3. Verify checkpoint restart includes optimizer, RNG and data-order state when required.
4. Set bounded log retention and preserve sufficient traces to explain failures.

**Deliverable:** outputs/E07/resource_profile.md and resumability checklist

**Acceptance / promotion**

- Projected run cost is based on measured throughput.
- Interrupted runs are distinguishable from naturally completed games.
- No high-volume download or training run starts without a storage estimate.

**Stop or pivot:** Reduce the experiment or improve the measured bottleneck before exhausting resources.

**Metrics:** States/second; Games/hour; Peak memory; Disk/game; Restart parity

**Expert time:** None.

**Downstream:** L05, S02, S05, A02, A04, A05, A06, E02

**Sources**

- Supplied project findings and shared contracts.

---

### E08 — Independently review the evidence before promoting a method

**P0 · Stage 3 · Planned · Reviewer C**

**Question:** Does the proposed improvement survive an independent review of implementation, comparisons and uncertainty?

**Dependencies:** E02, E03, C04

**Inputs**

- One candidate's full experiment packet
- Hashes, configs, failures and paired outcomes
- Relevant task acceptance criteria

**Method**

1. Choose a reviewer who did not implement the method.
2. Recompute primary statistics and inspect representative successes, failures and missing cases.
3. Check data lineage, information boundaries, compute parity and selection history.
4. Recommend adopt, revise, defer or stop and specify the narrow supported claim.

**Deliverable:** outputs/E08/independent_review.md

**Acceptance / promotion**

- The reviewer can trace each headline claim to an artifact.
- No fabricated precision, hidden exclusions or unreported heuristic changes remain.
- Only a qualified candidate proceeds to E06.

**Stop or pivot:** Request one targeted correction or confirmation rather than open-ended extra testing.

**Metrics:** Reproduced claims; Unresolved material issues; Scope of supported conclusion

**Expert time:** A small disputed strategic case only if it changes promotion.

**Downstream:** E06

**Sources**

- Supplied project findings and shared contracts.

---
