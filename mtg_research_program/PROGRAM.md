# MTG AI research program: expert teaching, structured policies and trustworthy data

December 10, 2026 · Draft for coordinated research · No training or matches launched for this plan

## Recommended direction

Make the next milestone a repeatable learning loop: the compact policy reaches a difficult position, an expert or qualified planner supplies a better decision, the policy learns it, and that improvement survives fresh complete games. Keep the exact rules engine. Use structured observations, legal history and structured actions. Add architectural complexity only after a simpler learner demonstrates that it can absorb useful corrections.

Your highest-value contribution is a combination of ordinary competitive games and short, targeted reviews of the learner's own positions. You should not need to spend hours suffering through weak-bot games. Begin with a capture pilot and a small blind review batch; expand each channel when the team can show that it produces usable information.

The accompanying board contains 70 task cards across ten researcher roles and a coordinator. It is an exhaustive backlog with an explicit activation order. Each card has a question, inputs, method, deliverable, acceptance criteria, stop condition, metrics, sources and expert-time request. The HTML is a searchable offline view. The kit includes one context packet per task, a file-based message board, templates and a coordinator guide.

## 1. How to use your expertise

### Ordinary games: collect them, but qualify the capture first

Preserve logs from one or two ordinary games immediately. A researcher should verify which observations, explicit decisions and action arguments can actually be recovered before asking you to collect a large batch. This qualifies one supported capture path; it does not prove every mechanic is parsed correctly.

After that, collect approximately 20 consecutive eligible games during normal play. Include losses, concessions, disrupted plans and recording failures in the collection ledger. Use decks you know well. A few bookmarks for important or uncertain moments are useful; narrating every priority pass is unnecessary. Save original logs promptly even when the parser is incomplete. The admission gate controls whether a record becomes exact action supervision, not whether you may preserve it.

Twenty games provide a small, valuable calibration corpus. They can expose parser errors, supply realistic histories, demonstrate recovery and test reconstruction fidelity. They are not a plausible substitute for broad training experience. Arena, MTGO and XMage have different capture and engine-translation properties. The team should select the route that fits your normal play and the target format. Wizards documents Arena's Detailed Logs setting and log preservation; DraftZero and MTGArena_Game_Extractor are relevant parser starting points. [1–3]

### Blind decision review: the main deliberate expert investment

Start with 20–30 cases in short sessions. Show your own hand, the public board, stack, phase, priority, relevant resources, own-deck context and legally remembered history. Hide the model's preferred move, future outcome and opponent-only information until your first judgment is recorded.

Mandatory fields should be short: preferred legal action, additional acceptable actions, confidence, and whether information is missing. Optional fields should capture the strongest alternative, the near-term plan, what opponent response matters, and the observation that would change your choice. Do not require precise numerical win probabilities.

Use a mixture of disagreement, potentially consequential choices, coverage gaps and random ordinary decisions. A pure uncertainty queue misses confident mistakes. A pure consequence queue can overselect already decided positions. A random stream is needed to measure how representative the corrections are.

Proposed initial allocation for a cumulative 200-judgment budget:

| Purpose | Judgments | What the team learns |
|---|---:|---|
| Training reviews/corrections from current learner states | 120 | Better actions in positions the learner actually reaches |
| Frozen development diagnostics | 40 | Which error families improve or regress |
| Blind repeats | 20 | Ties, ambiguity and consistency of the review process |
| Bounded continuation follow-ups | 20 | How the benefit of a choice depends on subsequent play |

The pilot counts inside this cumulative budget: its training-pool judgments use part of the 120 training reviews. Unusable reviews still consume time and a judgment. This is a queue budget, not 200 independent examples. Continuations may contain many actions; repeats provide reliability information. Record originating games, roots, judgments, labeled actions and expert minutes separately. The 40 diagnostic cases are development data once researchers use them to guide design. Separate untouched roots and complete-game schedules are required for confirmation.

Refresh training states after learner updates and retain earlier corrections. This is a batched DAgger-style approach when the queue follows the current learner; labeling one frozen model is simply active imitation. DAgger and ThriftyDAgger are useful precedents, with no automatic guarantee that their results transfer to Magic. [4–5]

### Short takeovers: teach the follow-through

Some good choices look bad when the continuation policy cannot execute the plan. At selected training roots, take over until a meaningful response, information change, plan milestone or short time cap. Two or three turns can be a rough example, not a mandatory duration. Record the entire conditional continuation and every controller change.

A human-assisted win belongs in the training record. It must never be counted as an autonomous-model benchmark win. This approach teaches the missing follow-through without requiring ten full games against a frustrating opponent.

### Videos: run a small extraction pilot

Choose three relevant clips: a clear digital-client decision, a difficult expert decision and a tournament broadcast. Measure verified usable decisions per extraction hour. Separate visible facts from inferred ones and the acting player's knowledge from commentator or spectator knowledge. A professional's decision is a valuable candidate label, not an infallible answer.

Videos may be especially useful for plans, matchup roles and explaining unusual exceptions. Scale a video corpus only after the pilot identifies a learning objective it can actually support. Exact state/action logs should be the first path when available.

### Strategic knowledge: supply conditions and exceptions

The most useful explanation often has this form: “I prefer A because X. If Y changes, B becomes preferable.” For example, holding removal may preserve the only answer to a future threat, while a faster race can reverse that preference. Record the relevant evidence, uncertainty, alternative and reversal condition.

Turn these into hypotheses, contrast pairs and auxiliary predictions. A handcrafted scalar that rewards life, cards, mana and board size can reward the wrong plan. Preserve winning as the primary objective. Potential-based reward shaping is a possible separate experiment, but its preservation arguments require explicit assumptions about state, discounting and transition duration. [6]

## 2. The compression idea is promising when its target is precise

There are three different opportunities:

1. Representation compression: describe the game with reusable entities, attributes, relations and events instead of verbose prose.
2. Decision compression: remove genuinely forced choices and express compound legal intentions without mechanical indirection.
3. Compute compression: give routine positions a cheap learned response and spend more computation on important exceptions.

A large number of passes does not by itself establish intelligent compression. A policy can predict the frequent action and miss the few responses that determine the game. The original report's five demonstrations contained 418 passes among 709 nonforced labels; that small selected sample cannot establish the distribution for all Magic or every client interface. Client auto-yields and reconstructed passes further change the denominator.

The research target should be conditional prediction: when is passing correct given the legal history, and when is it a costly mistake? Measure missed opportunities to act, false interventions, acceptable-action probability, target/payment errors and complete-game outcomes. Use action-family diagnostics so thousands of easy events cannot hide a missed lethal or counterspell window.

### A compact grammar, with dynamic arguments

Magic offers reusable decision types, but the instantiated action space changes with objects, modes, targets, costs, mana payments, attacker subsets and blocker assignments. Use structured entity representations and pointers to current objects. Do not assign a unique token to every whole board state.

A possible action factorization is:

**Pass or act → decision type → source → mode → target(s) → cost/payment choices → commit.**

Each component conditions on the earlier choices and the legal menu. Compare this with the existing candidate scorer. Pointer Networks provide a general precedent for selecting from variable-sized inputs; the Magic decoder and its controls remain a proposed adaptation. [7]

Important controls include full action coverage, exact execution, joint probability accounting, and equivalence between different encodings of the same play. “Attack all” must not receive an accidental advantage because it is one token while choosing attackers individually takes several. Strategically different mana payments must remain distinct.

Removing forced events from policy loss is different from learning an option such as passing until a relevant event. The former needs replay-equivalence checks. The latter is a policy with initiation, continuation and termination choices. Both affect the decision clock and therefore discounting, credit assignment and sample weighting. Preserve the original event trace and all meaningful response opportunities. [8]

## 3. Architecture: borrow the useful mechanisms independently

Your skepticism of expensive language models is a reasonable reason to prioritize specialized models. Mage-bench's stated purpose is comparing LLM play, and its own documentation warns that frontier play and automatic blunder analysis remain imperfect. Its trajectories are useful candidate mistakes and harness examples; they are not expert ground truth. [9–10]

A compact action grammar does not make transformers unsuitable. It means the model can operate directly on game structure. Start from the existing compact policy and test whether memory, iterative computation or search adds value. A proposed small-model architecture combines an entity encoder, legal-history memory, a structured action head, an optional repeated reasoning block and an optional exact-simulator query controller.

Keep four mechanisms separate:

| Mechanism | Question it answers | Initial comparison |
|---|---|---|
| Persistent memory | What did I legally learn earlier? | Snapshot versus history, same reasoning depth |
| Repeated reasoning within a decision | Would more internal computation improve this choice? | 1/2/4/8 shared loops, one-pass and untied-depth controls |
| Long-horizon credit | Can eventual success train earlier setup choices? | Qualified GAE versus an action-value estimator |
| Simulator tool use | Which hypothetical branch is worth checking? | Fixed search versus learned queries at matched calls and time |

Looped Actor is particularly relevant because it investigates shared-depth policy computation directly. Tiny Recursive Models and Universal Transformers offer additional mechanisms to examine. Their published domains do not establish that repeated depth will improve Magic. Test deep versus final-only supervision, trained versus extra loop depths, convergence and overthinking. Equal parameters, equal training compute and equal inference latency are different controls. [11–13]

The tool-using version could request a branch expansion, reset a hypothetical branch, compare candidate summaries or commit an action. Use the exact simulator under valid hidden-world samples. Compare it with ordinary search once at equal simulator-call allowances and separately at equal wall time, including controller and belief overhead. Include a results-withheld diagnostic to test whether returned information actually matters. Thinker is a useful learned-planning precedent. [14]

The factual game memory must never absorb imagined revelations. A sampled opponent hand is a hypothesis, not a remembered fact. Each simulated player gets only its own information. Legality masks and error messages must not leak the actual hidden state. Plans must remain consistent across worlds that the real actor cannot distinguish.

Keep exact transitions as the default. A learned world model needs a concrete hypothesis: a measured simulator bottleneck, useful temporal abstraction, a reusable predictive representation from partial data, or better credit assignment. A small controlled study can test these alternatives. Replacing exact rules adds another failure source, so learned dynamics must be checked against exact execution and a simpler control.

## 4. Dataset update and the reconstruction opportunity

The older DraftZero experiment page is incomplete as a picture of current work. Its later imitation report describes 12.1 million reconstructed decisions from 161,206 human games and a modest advantage over its heuristic search baseline. The reproducibility appendix places key weights and artifacts in a private repository while supplying build instructions. Its newer project also flags rebaselining issues. Treat these as author-reported results and a concrete pipeline to audit, not a verified public download of exact expert decisions. [15–16]

The central reconstruction problem is identifiability. Several legal histories can produce the same end-of-turn board and life totals. Recovering one compatible history is different from recovering the original human choice. The tagged implementation and audit discuss ordering, target and state inference; the resulting uncertainty must survive into the training records. [17–18]

The normalized TrevorJS/17lands-corpus is another substantial lead. Its card lists roughly 23 million replay-game records and 443 million turn-side records in Parquet. This reorganizes the public exports; it does not restore missing timing or legal choices. Inspect the actual schema and sample before selecting rows or downloading at scale. [19]

### Recommended data tiers

| Source | Appropriate initial use | What must remain explicit |
|---|---|---|
| Qualified local expert logs | Action supervision, gold diagnostics and reconstruction calibration | Capture gaps, auto-yields, legal menus and engine mapping |
| Blind expert corrections | Preferred/acceptable actions at learner states | Confidence, provenance, missing information and selection bias |
| Public 17Lands turn summaries | Weak supervision, turn progression, deck context and outcome pretraining | Missing intra-turn choices and reconstruction uncertainty |
| Normalized 17Lands Parquet | Efficient sampling and joins | It inherits the original information limits |
| Public human event logs | Event ordering and public-history learning | Missing private cards and decision menus |
| Bot trajectories | Student-state generation and correction candidates | Bot identity, policy quality and unverified automatic judgments |
| Expert videos | Selected strategic examples and explanations | Inference effort and actor-versus-broadcast visibility |

Penny Dreadful publishes useful human action sequences, including casts and targets, while ordinary draws can lack the drawn card's identity. These are valuable public sequences with an incomplete private decision state. [20] Private tracker or platform archives are an access hypothesis. Ask whether the needed records are retained and exportable; do not assume that because events occurred, a complete research-ready corpus must be available.

17Lands recommends public exports and discourages scraping its unsupported API. The board includes a narrow research-access request draft and a voluntary donor packet. Nothing is sent by this plan. [21]

### The highest-upside data experiment

Take exact captured games, erase detail to match the public turn-summary schema, and reconstruct them. Compare endpoint agreement, action order, targets, legal choices and strategically equivalent decisions against the withheld original trace. Include rejected turns in the denominator and stratify by mechanic and turn complexity.

Then compare first-compatible-path labels with multiple compatible histories, partial orders, compatible-label sets and a bounded marginal likelihood over latent trajectories. Reconstruction-compatible actions are not automatically expert-endorsed acceptable actions. Account for chance/observation factors or specify the conditional objective, and prevent duplicate candidate paths from gaining artificial probability mass. Mask genuinely unknown supervision. Use a development portion of exact logs to calibrate reconstruction confidence, then confirm on distinct source games or a later fresh collection. Inspected calibration cases are no longer untouched evidence. Keep future evidence confined to offline labeling; it must not enter the actor's supposed earlier observation.

This is a proposed constraint-based latent-trajectory imitation program. It could make a large imperfect dataset useful while preserving what the data actually says. It is more ambitious than simply giving guessed labels a lower weight.

## 5. Concrete experiment order

### Stage 0: make the evidence trustworthy

Freeze the target, information boundary, card pool and evaluation definition. Audit the actual deployed observation and action path, including history and mana-enabling choices. Validate one capture path, raw parser, actor-view reconstruction and game-level splits. Profile throughput and storage. Prepare the blind expert interface.

Deliverables: an exact-enough supported path with explicit gaps, a baseline and an evaluation contract. Missing commits or checkpoints remain unresolved; this report does not claim to have audited unprovided implementation files.

### Stage 1: demonstrate that expert information improves a simple learner

Collect the initial ordinary games and the small review pilot. Compare static demonstrations, current-learner state corrections, and corrections plus bounded continuations. Use the same compact policy and matched expert effort. Expand beyond one strategy when qualified coverage permits: a combo deck, an interactive deck and a linear deck create different demands. Do not ask the expert to play unfamiliar decks merely to fill a table.

Deliverable: a fresh-game improvement or a useful negative result that identifies the bottleneck. Loss reduction alone does not pass the gate.

### Stage 2: improve the decision interface and use of computation

Compare flat candidate scoring with structured factorization, a learned routine/exception policy, and persistent history. Run the reconstruction fidelity pilot in parallel. Belief and search researchers can use the frozen policy while human data collection continues; they do not need to wait for the imitation campaign. Test looped reasoning only on qualified data with a strong simple control. Introduce bounded search only after beliefs and information boundaries are sound.

Deliverable: measured tradeoffs in strength, critical errors, latency and stored capacity. Preserve a simple baseline throughout.

### Stage 3: qualify and distill a stronger decision source

Evaluate conservative search, short information-set subgames and learned simulator query allocation. A teacher can qualify for a narrow domain through independently verified local benefit, allowing a bounded experimental teaching set. Broad teacher claims and scaling require fresh full-game evidence. Distill distributions or confidence-aware comparisons, retain older experience and evaluate fresh generations.

Compare action-value credit, history-aware training-only privileged critics, opponent populations and shared deck adapters in isolated experiments. Ataraxos, Expert Iteration, VRPO, ReBeL and Student of Games provide relevant components and controls; none is a drop-in solution for full Magic. [22–27]

### Stage 4: expand ambitious methods and confirm a frozen candidate

Explore executable semantic contrasts, conditional resource values, learned interruptible plans and automatic failure curricula. Use reachability, information-boundary and transfer checks. Keep terminal strength separate from proxy rewards and synthetic puzzle success.

Freeze the candidate and run a predeclared untouched schedule. Report independent deal clusters, paired differences, training-seed variation, failures and cost. The original 200-game screen has too little within-matchup replication for precise small-gain claims. The evaluation team should choose sample sizes for the smallest useful effect and adapt uncertainty estimates to the actual design. [28]

## 6. The research team and message board

| Role | Tasks | Responsibility |
|---|---|---|
| C — Coordinator | C01–C04 | Scope, contracts, budget, dispatch and synthesis |
| D — Data acquisition | D01–D08 | Logs, source availability, public artifacts, video pilot and access drafts |
| R — Reconstruction | R01–R05 | Fidelity, compatible histories, adapters, provenance and splits |
| I — State/action interfaces | I01–I06 | Public facts, memory contract, invariance, grammar and compression |
| H — Expert collaboration | H01–H08 | Blind review, corrections, takeovers, uncertainty and expert time |
| P — Policy learning | P01–P08 | Baselines, imitation, grammar, preferences, offline methods and specialists |
| L — RL and credit | L01–L05 | Decision clock, action values, privileged critics, population and scaling |
| S — Beliefs and planning | S01–S06 | Sampling, search, distillation, subgames, tools and tactical proofs |
| A — Architecture | A01–A06 | Memory, loops, supervision, halting, bounded LLM use and conditional world models |
| M — Semantics and strategy | M01–M06 | Rules representations, contrasts, resource values, shaping, curricula and options |
| E — Evaluation | E01–E08 | Partitions, paired games, diagnostics, external comparisons and review |

These are ownership roles, not a requirement to hire eleven people. A small team can combine roles while keeping evaluation review independent from implementation. Start with the coordinator's scope/contracts, then data inventory, interface audit and evaluation specification. Add the reconstruction audit once its pinned sources and small sample are available.

The message board is append-only: one JSON file per finding, question, blocker, review or decision. This avoids multiple researchers overwriting one shared diary. Each message states the task, claim, evidence artifact, result or source statement, uncertainty, downstream implication and requested decision. Evidence status is one of source-reported, locally reproduced, inference or hypothesis. Seeded research notes are marked source-reported or inference, never completed local experiments.

The coordinator issues a small context packet containing the task, immediate evidence, exact inputs, constraints, budget, acceptance criteria and next consumer. Researchers do not need the whole conversation. They request missing information through the coordinator, and all expert-time requests go through one liaison.

Only reviewed findings enter the compact decision register. Decisions are adopt, revise, defer or stop. A negative result is useful when it narrows the next experiment. The offline HTML displays the board and knowledge notes; the kit's files can be shared in a repository or team folder. It is not a deployed multiuser service.

## 7. What the next expert session should accomplish

1. Preserve one or two normal game logs with deck and client metadata.
2. Have the capture researcher return a readable sample and a gap report.
3. Review the first 20–30 blind positions in short sessions, stopping when information is missing or the session becomes tiring.
4. Pick a few cases where the follow-through matters and provide a bounded continuation.
5. Give a short conditional-strategy interview using those concrete positions.
6. Require the team to show what changed in fresh games before scaling your manual work.

The ambitious destination is an expert-corrected compact policy that remembers legal history, recognizes important exceptions, can spend additional reasoning or simulator calls where they help, and distills those improvements back into cheap decisions. The staged board makes that destination testable without requiring every speculative component to work at once.

## Primary references and source notes

Consulted December 10, 2026. Public author reports are not local reproductions. The kit includes additional scoped reading leads and marks verification status.

1. [Wizards: creating Arena log files](https://mtgarena-support.wizards.com/hc/en-us/articles/360000726823-Creating-Log-Files-on-PC-Mac-Steam)
2. [DraftZero v0.1.0 decision-oriented Arena parser](https://github.com/danieljbrooks/draft-zero/blob/v0.1.0/src/draftzero/gameplay/arena.py)
3. [MTGArena_Game_Extractor](https://github.com/gmfricke/MTGArena_Game_Extractor)
4. [DAgger](https://proceedings.mlr.press/v15/ross11a.html)
5. [ThriftyDAgger](https://proceedings.mlr.press/v164/hoque22a.html)
6. [Potential-based reward shaping](https://wordpress.andrewng.org/index.php/publication/policy-invariance-under-reward-transformations-theory-and-application-to-reward-shaping/)
7. [Pointer Networks](https://arxiv.org/abs/1506.03134)
8. [Temporal abstraction and options](https://web.eecs.umich.edu/~baveja/Options.html)
9. [Mage-bench purpose and limitations](https://mage-bench.com/docs/about/)
10. [Mage-bench architecture and trajectories](https://github.com/GregorStocks/mage-bench/blob/master/doc/architecture.md)
11. [Looped Actor](https://arxiv.org/abs/2609.37432)
12. [Tiny Recursive Models](https://arxiv.org/html/2510.04871v1)
13. [Universal Transformers](https://research.google/pubs/universal-transformers/)
14. [Thinker: Learning to Plan and Act](https://papers.neurips.cc/paper_files/paper/2023/hash/4761fab863f0900d90cf601fce6d5155-Abstract-Conference.html)
15. [DraftZero current project](https://github.com/danieljbrooks/draft-zero)
16. [DraftZero imitation-learning report](https://github.com/danieljbrooks/draft-zero/blob/main/docs/019-imitation-learning-report.md)
17. [DraftZero gameplay-data audit](https://github.com/danieljbrooks/draft-zero/blob/main/docs/008-gameplay-data.md)
18. [DraftZero tagged turn reconstruction code](https://github.com/danieljbrooks/draft-zero/blob/v0.1.0/src/draftzero/gameplay/turnreplay.py)
19. [TrevorJS normalized 17Lands corpus](https://huggingface.co/datasets/TrevorJS/17lands-corpus)
20. [Example public Penny Dreadful match log](https://logs.pennydreadfulmagic.com/match/291310914/)
21. [17Lands FAQ and API guidance](https://www.17lands.com/faq)
22. [Ataraxos paper](https://arxiv.org/pdf/2511.07312) and [implementation](https://github.com/AtaraxosAI/doudizhu)
23. [Expert Iteration](https://arxiv.org/abs/1705.08439)
24. [VRPO](https://arxiv.org/html/2605.19235v1)
25. [ReBeL](https://arxiv.org/abs/2007.13544)
26. [Student of Games](https://pmc.ncbi.nlm.nih.gov/articles/PMC10651118/)
27. [History-aware asymmetric RL](https://arxiv.org/abs/2105.11674) and [informed critics](https://proceedings.mlr.press/v306/ebi26a.html)
28. [rliable: evaluation methodology and tools](https://agarwl.github.io/rliable/)

Project-specific baseline details come from the supplied MTG_AI_RESEARCH_FINDINGS.md and the preceding MTG_AI_METHODS_REVIEW_2026-12-10.md. Their linked implementation artifacts were not supplied for independent reproduction.
