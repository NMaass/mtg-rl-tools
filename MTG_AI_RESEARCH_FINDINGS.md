# Magic AI research: findings, experiments, and remaining limits

Status as of December 10, 2026. Covers the local Basilisk comparison campaign through Dev37. Training remains paused at the user's request. This report consolidates existing results; producing it did not resume training or run new matches.

## Where we stand

**We can reuse Basilisk 3, train models locally, and run reproducible complete Pauper games. We have not demonstrated a reliable improvement in playing strength or reached the goal.**

The goal is to beat Basilisk 3 in at least 70 of 100 matches across a matrix of the top ten Pauper decks, with models making the strategic decisions. The broader ambition is a player that understands context, resources, and plans: why saving removal matters, when to change roles, or why Abrade and Lightning Strike have different value in different games.

The latest completed comparison produced 110 wins in 200 games for deck specialists, versus 102 for the unchanged reference and 106 for shared training. The specialist advantage was uncertain, and its entire net gain came from Red Storm. A separate repeat with our working Basilisk checkpoint scored 96/200. These results describe development schedules, not the final benchmark.

My assessment is that **further research is feasible, but a route to 70% has not been demonstrated**. The current evidence supports keeping the simulator bridge and evaluation infrastructure. It argues against spending heavily on longer versions of the same weak training recipes. The next useful result needs to show that a model learns transferable strategic information and uses it in complete games.

The most useful findings are these:

- Five demonstrations can be memorized almost perfectly without improving overall play.
- Shared training can improve some demonstrated decks while damaging others. Fixed deck specialists preserved the other decks exactly, although they did not establish a reliable overall gain.
- Our consequence predictors often learned average future changes while failing to distinguish the consequences of competing actions on held-out games.
- Card text and structured rules expose relevant distinctions, but adding them did not establish better play than the existing policy.
- A local pretrained language model can play through a constrained action interface. The tested fine-tune nevertheless produced severe failures, and inference was expensive.
- Reproducibility checks caught real defects. Passing those checks establishes that an experiment is interpretable; it does not establish strategic competence.

## What the benchmark actually measures

The intended final target and the experiments completed so far are different:

| Item | Intended target | Current ten-deck development setup |
| --- | --- | --- |
| Opponent | Basilisk 3 | Frozen released weights through an explicit legacy-input projection in an extended engine |
| Decks | Top ten meta decks | Ten frozen Pauper mainboards; not a newly refreshed metagame survey |
| Match format | BO1 versus BO3 and sideboarding still unresolved | London mulligans, best-of-one games, no sideboarding |
| Success | At least 70 wins in 100 matches | No final 100-match evaluation has run |
| Strategic decisions | Models | Model-controlled decisions without heuristic strategic repair |
| Evidence | Broad, repeatable strength | Mostly small, exploratory, paired development comparisons |

The frozen pool contains Mono Red Madness, UB Faeries, Mono Blue Terror, Red Storm, Spy Combo, Dimir Control, Boros Metalcraft, Grixis Affinity, Mono Red Rally, and GW Bogles.

Earlier historical eight-deck comparisons kept seven cards without London mulligan choices. Their results describe that earlier setup, not the current ten-deck protocol.

Most recent evaluations use 100 ordered matchup seeds, each played from both controller seats, for 200 games per policy. Policies reuse that schedule to support paired comparisons. Thus, a three-policy evaluation contains 600 completed games but only 100 distinct matchup/deal clusters. One deal per ordered matchup is insufficient to characterize that matchup reliably. Some earlier schedules also have disclosed initiative imbalances.

The confidence intervals in these reports are exploratory. They mix deal and matchup variation, generally come from one training seed, and do not correct for the many approaches examined during development. Scores from different experiments must not be ranked as if they came from the same tournament.

The opponent limitation matters. Its released parameter bytes remain unchanged, but appended card-identity embeddings are zero and the compatibility projection omits some newer inputs. We have not shown that this opponent is as competent on the extended cards as an appropriately trained native model. Some recorded wins involved poor opposing choices. Beating this configuration would be useful evidence, but would not automatically establish the same claim against the untouched public client or strong human play.

Sources: [benchmark and compatibility history](target/basilisk3-match/meta/CURRENT_META.md), [same-architecture comparison](target/basilisk3-match/meta/SAME_ARCHITECTURE_DEV32.md), and [specialist evaluation](target/basilisk3-match/meta/DECK_SPECIALISTS_DEV36.md).

## What we built and reused

### A compact structured policy already exists

Basilisk's released model is a graph policy/value network with 1,230,994 parameters. It encodes visible game objects, their relationships, and the available actions, then scores the current legal menu. Much of its parameter count is a preallocated card-embedding table. It is not a pretrained language model.

This addresses the idea of selecting actions without describing every choice in prose. A small network can already select a legal action directly. A menu index, however, gets its meaning from the current state and action descriptor: action 7 is not the same move in every position. A useful compact representation must still distinguish targets, modes, costs, combat choices, and the objects those choices refer to.

We imported the released weights and used exact native tensors after an initial Python re-encoder disagreed with the native model. Historical parity checks covered 476 decisions, with score differences below 0.000040 and no highest-score action disagreements. The bridge was also repaired to use the validated actor-visible observation export after broader games exposed failures in the older export.

The extended engine now supports the tested ten mainboards. This required card additions, input compatibility work, and model-controlled London mulligans. It is a Basilisk/mtg-kernel research bridge, not a completed general XMage tokenizer or universal Magic interface.

The engine enforces rules and supplies action menus. That is distinct from a heuristic choosing strategic moves. No card-specific action repair was added to rescue bad policies. The interface can nevertheless create a learning burden: some spells appear only after the player manually activates mana that the automatic payment planner does not handle. The policy must learn those enabling sequences.

There are also concrete observation gaps. An energy witness produced equal exported V8 observations and legal menus for otherwise identical states with zero and six energy, yet Jolted Awake could return Gurmag Angler only in the latter. This did not establish equality of the native tensors, but it exposes missing public information in that observation interface. Representation limits can affect a student as well as the frozen opponent; more training cannot reliably recover an unavailable fact from an otherwise identical input. [Compatibility and energy witness](target/basilisk3-match/meta/CURRENT_META.md)

### Full-game evidence is available

Runs preserve configurations, source and model identities, natural outcomes, and decision traces. Selected games have exact replays. Later trainers preserve populated optimizer and random state, so an interrupted update sequence can be reproduced.

Readable replays show the hero's actual information and legal alternatives. They do not invent model explanations or turn personally inspected situations into training answers. This follows the requested distinction between evaluating how the player behaves and training it to pass a curated situation gauntlet.

Some verification was costly, and some early implementations were wrong. Examples include an incorrect later-turn target, an outcome-label mapping error, omitted combat flags in an experimental encoder, and mismatched language-model forward paths. The failed artifacts remain preserved. These fixes make the findings more trustworthy; they should not be counted as better gameplay.

Source: [import, historical experiments, and engine work](target/basilisk3-match/RESULTS.md).

## Approaches tried

### 1. Continue training Basilisk's architecture

We tested ordinary policy-gradient training, longer training, stronger updates, broader sampling, longer temporal credit, an added action-to-object attention module, and removal of public-state hash inputs. PPO is the policy-gradient algorithm used here: it updates action probabilities from complete model-generated games while limiting how far the policy moves in an update.

An initial transfer screen also tested existing project checkpoints: Entity V2 won 1/8, the older entity model 0/8, and a terminal-reward MLP 1/8. Those encoders do not consume every kernel field, and the sample was tiny. The screen established poor performance for those transferred configurations, not a fair architecture ranking or proof that Basilisk beats every possible version of our prior work.

| Experiment | Result on its own matched schedule | What it supports |
| --- | --- | --- |
| Historical eight-deck comparison | Imported release 61/128; ordinary PPO 67/128; attention plus PPO 67/128 | Training changed play; no established attention benefit or reliable strength gain |
| Longer historical training | Release, 32-game PPO, and 256-game PPO each 67/128 | More games did not help this recipe on that schedule |
| Higher training temperature | Both trained variants 62/128; release 70/128 | Broader sampling did not rescue the tested recipe |
| Dev11, faster learning for appended card identities | Fast 106/200; slow 94/200; release control 98/200 | A development signal worth testing, but Storm still lost all 20 games |
| Dev12, full ten-deck training | Stronger updates 105/200; base 103/200; full credit 99/200; previous checkpoint 101/200; release 91/200 | No established improvement over the previous trained endpoint |
| Dev32, fresh repeat of the working reference | Strong400 96/200 | Reusing the architecture works; the selected checkpoint remains far from the target |

“Strong400” names the working reference produced by a fixed 400-game training run. It does not mean we have statistically identified our strongest possible policy. Its changing scores across fresh schedules are one reason to avoid choosing a winner from isolated totals.

Dev32 also compared Torch categorical sampling with the opponent's native sampler, without a fresh untrained Torch control on that schedule. Its 96/200 measures those deployed configurations; it cannot isolate the effect of training alone. Earlier comparisons did include an imported-release control.

An earlier endpoint trained on six lists also failed to retain an apparent gain when tested across all ten: it won 93/200 against a control's 97/200. Broader deck coverage changed the conclusion. Success in a supported subset cannot substitute for the requested matrix.

These runs do not establish an architecture ceiling. Their training budgets are small relative to the variety of Magic positions. They do establish that simply extending or lightly adjusting these recipes has not yielded convincing progress. Reusing Basilisk, ordinary PPO, attention, and temporal-credit changes are not novel algorithms.

Sources: [historical and Dev11–12 results](target/basilisk3-match/RESULTS.md), [Dev32](target/basilisk3-match/meta/SAME_ARCHITECTURE_DEV32.md).

### 2. Learn from five complete demonstrations

The assistant played five selected practice games and won each. The selected baseline policies lost those same starts. After excluding one documented scry-order mistake, the dataset contains 709 nonforced decisions across Red Storm, Boros Metalcraft, UB Faeries, Dimir Control, and GW Bogles. Of those labels, 418 are passes.

This is useful training material, but it is not five independently sampled expert games or a reproducible exported teacher policy. Decisions within a game are correlated. Selected wins provide limited coverage of recovery, failure, mulligans, and alternative plans. Teacher knowledge and the student interface also differed in some experiments.

| Experiment | Result | Limitation revealed |
| --- | --- | --- |
| Dev14, uniform imitation | Fit 708/709 choices; won 102/200 versus release 100/200 and strong400 106/200 | Near-perfect training fit did not establish generalization |
| Dev14, rebalanced imitation | Fit 706/709; won 103/200 | Reweighting games and pass/nonpass choices did not establish a gain |
| Dev15, preserve the released policy on additional positions | High retention 99/200; ordinary imitation 91/200; release and strong400 each 99/200 | Better preservation recovered behavior but did not surpass controls |
| Dev36, shared versus deck-specific models | Shared 106/200; specialists 110/200; baseline 102/200 | Specialists preserved untaught decks; overall strength improvement remained uncertain |

The interference finding is more concrete than the headline win rates. In Dev14, uniform imitation won 38/100 on demonstrated decks versus the release's 26/100, but fell to 64/100 on untaught decks versus 74/100. Dev15 reduced held-out divergence from the release without establishing stronger play.

Dev36 trained five separate copies selected by the registered own deck. The other five decks used unchanged strong400 weights. All 100 untaught-deck specialist traces matched the baseline exactly, including model scores, choices, and outcomes. Each game still used one model to make every strategic choice. The design stores six networks including the fallback.

The specialists' net advantage over baseline was eight wins, or four percentage points, with an exploratory interval from minus one to plus nine points. **Storm accounts for that entire net gain.** Shared training actually won slightly more on the taught group, 41/100 versus 39/100; the specialists' higher overall total came from preserving the untaught group.

This makes specialization a credible way to contain regressions. It does not establish superior reasoning or an advantage beyond this small dataset. Shared and specialist training also differ in stored capacity, optimizer interactions, and gradient clipping, so the comparison does not identify a single cause.

Sources: [demonstrations](target/basilisk3-match/meta/TEACHER_DEV14.md), [retention](target/basilisk3-match/meta/RETENTION_DEV15.md), [specialists](target/basilisk3-match/meta/DECK_SPECIALISTS_DEV36.md).

### 3. Learn causal consequences and longer plans

The motivation was the concern that an eventual win or loss supplies too little useful credit for an early strategic choice. We tested auxiliary future prediction, branches from alternative actions, terminal-outcome preferences, and sequence preferences.

| Experiment | Observed result | Interpretation |
| --- | --- | --- |
| Early later-turn auxiliary prediction | Corrected model 60/128; ordinary PPO 62/128; release 67/128 | Predicting aggregate future state did not improve play |
| Dev13, immediate public dynamics before PPO | Sampled pretrained policy 76/200; matched softened policy 85/200; release 105/200 | No benefit; many targets stopped before spell resolution |
| Dev17, complete-game branch preferences | Pairwise and winner-imitation policies each 93/200; parent 106/200 | Only 140 of 800 roots had different sampled returns |
| Dev19, sequence preference training | Sequence 101/200; parent 101/200 | No improvement; a separate root-only arm had an incomplete capped game |
| Dev22, consequences through a later own turn | Correct targets 92/200; permuted targets 101/200; ordinary PPO 106/200; parent 98/200 | The correctly assigned auxiliary targets did not help |
| Dev23, isolate prediction quality | Held-out action-difference error 37.6–40.6% worse than predicting zero difference | Good training fit concealed poor generalization |
| Dev24, repeat continuations | Averaging repeated outcomes did not rescue the frozen predictors | Sampling noise was real, but insufficient to explain the failure |
| Dev25, trainable graph with structured card rules | Correct-rule predictors remained about 17–23% worse than zero difference | Richer inputs did not make this consequence task generalize |

Several limitations recur. A one-decision horizon can end before the spell resolves. Counts of life, mana, cards, and battlefield objects omit identities and interactions that matter. A branch rolled out by a weak fixed policy measures what happens under that policy, not what a strong player could achieve. Many different initial choices reach the same terminal result, leaving little preference signal. Actual hidden simulator state was used to generate training branches; that does not make those branches a valid decision-time planner.

Dev23–25 tested a more demanding question than “does prediction loss fall?” They asked whether the model can distinguish sibling actions on held-out games better than predicting no difference. The models failed that test. Increasing compute on these exact predictors is difficult to justify.

These results do **not** disprove causal learning. They tested small datasets, limited representations, particular continuation policies, and mostly aggregate targets. They did not produce a general learned simulator or establish a learned strategic cost function.

The eventual game outcome remains the desired result. A causal model could help assign credit or evaluate plans, but an intermediate proxy can also reward the wrong behavior. The useful question is whether it predicts meaningful differences between feasible plans and improves fresh complete games. We have not demonstrated that yet.

Sources: [Dev13](target/basilisk3-match/meta/CAUSAL_DEV13.md), [Dev17](target/basilisk3-match/meta/COUNTERFACTUAL_DEV17.md), [Dev19](target/basilisk3-match/meta/SEQUENCE_DEV19.md), [Dev22](target/basilisk3-match/meta/TURN_CONSEQUENCE_DEV22.md), [Dev23](target/basilisk3-match/meta/CONSEQUENCE_DISCRIMINATION_DEV23.md), [Dev24](target/basilisk3-match/meta/CONSEQUENCE_RELIABILITY_DEV24.md), [Dev25](target/basilisk3-match/meta/SEMANTIC_CONSEQUENCE_DEV25.md).

### 4. Represent what cards do

We tested frozen card-text vectors, context-dependent attention to those vectors, and structured rules extracted from engine programs.

| Experiment | Candidate versus matched controls | Finding |
| --- | --- | --- |
| Dev18, static text embeddings | Correct text 101/200; shuffled 97/200; identity only 92/200; parent 102/200 | No established improvement over parent |
| Dev20, contextual text attention | Correct text 100/200; shuffled 91/200; no text 95/200; parent 101/200 | Correct alignment helped relative to shuffled text, but not relative to parent |
| Dev26, structured rules plus 1,600 PPO games per training arm | Correct rules 103/200; shuffled 92/200; identity only 98/200; parent 102/200 | No established strength gain over parent |

The rules audit did recover relevant distinctions from the user's examples: Bolt and Strike share three-damage features but differ in cost; Chain Lightning adds copying behavior; Abrade has creature-only damage and artifact removal features. Extracting those facts is useful. It does not show that a model values them correctly when the opponent is at three life or has a dangerous artifact.

All 147 distinct mainboard card names extracted, but 22 contained explicit opaque behavior and 30 had features outside the original vocabulary. Several Storm cards retained opaque effects. Expanding a vocabulary cannot recover behavior that the extractor never decomposed.

These comparisons suggest that the assignment of semantics can matter, while failing to show a net improvement over the inherited policy. A shuffled representation may damage a model; beating that damaged control alone is insufficient. We have not demonstrated compositional transfer to unseen cards or a new mechanic.

Sources: [static semantics](target/basilisk3-match/meta/SEMANTIC_DEV18.md), [contextual semantics](target/basilisk3-match/meta/CONTEXT_DEV20.md), [coverage audit](target/basilisk3-match/meta/RULES_COVERAGE_DEV21.md), [rules policy](target/basilisk3-match/meta/POLICY_RULES_DEV26.md).

### 5. Plan over plausible hidden worlds

Dev16 and Dev33 investigated whether model-guided continuations could sample hidden cards without depending improperly on the actual hidden opponent state. Dev33 retained 40 matched hidden-order perturbations across 20 archived positions. Their sampled responses matched under common seeds, and all 80 continuations ended naturally. Twelve perturbations had later unsampled divergence, providing evidence that distinct underlying states were tested.

This qualifies a limited information-boundary property. It does not qualify a general fair planner. London positions, shuffle-counter provenance, all states equivalent only from the hero's perspective, and a complete posterior over hidden cards remain unresolved. The upstream alternative exporter expects public per-owner decklists, which does not directly match an unknown-opponent setting.

No live search-selected policy was evaluated here. This direction remains plausible, but its strategic benefit is untested. It would also inherit weaknesses in the continuation model unless those are addressed.

Sources: [public-world adapter](target/basilisk3-match/meta/PUBLIC_WORLD_DEV16.md), [hidden-order probe](target/basilisk3-match/meta/HIDDEN_TWINS_DEV33.md).

### 6. Use a pretrained language model and fine-tune it

We ran Qwen3.5-4B locally in four-bit MLX form. It received actor-visible state, card rules, and a legal-action menu. A grammar constrained its response to legal indices; it did not need to write prose to choose a move.

The baseline completed games, but its behavior was unreliable. One winning game included Fiery Temper aimed at its own player. Storm play included inappropriate mana colors and spending mana in upkeep before reaching an empty main phase. A separate win involved the opponent enchanting the hero's creature. Wins alone did not establish competent planning.

| Experiment | Observation | Limit |
| --- | --- | --- |
| Dev27, base model | One win and one loss; parent lost both | Two selected deals cannot establish strength |
| Dev28, bounded reasoning | Reasoning, nonthinking, and parent each won 2/4 | Reasoning took 3.12 times the game time; every reasoning choice reached its 512-token cap |
| Dev29, supply the complete own deck | Both Qwen variants won 1/4 | Added context took 2.09 times the game time without an observed advantage |
| Dev30–31, local LoRA | All 709 examples trained once in about 3.7 hours | Training completed, but the resulting play was poor |
| Dev34–35, align training and inference | Revised runtime matched scores on the checked contexts and reproduced an update | Engineering qualification only; no new playing-strength result |

The LoRA experiment updated 114,688 parameters in the final full-attention block. It used full examples rather than truncating away the decision context. Reported peak MLX allocation was about 5.2 GB; this is not total machine memory consumption.

Only two matched deals completed before the evaluation stopped. Trained Qwen lost both. On the Faeries deal, it chose seven mulligans, reduced its opening hand to zero, and never played a land. The next game timed out after an hour with no assigned outcome. There is no complete tournament score for this checkpoint.

A later probe found differences between the full-context training path and chunked deployment path. Five of eight first-token comparisons exceeded the registered tolerance, although all eight selected the same first token. We cannot attribute the poor strategy to that discrepancy. Dev35 qualified an aligned implementation on nine answer positions across four contexts in two adapter modes. That implementation still needs to be installed consistently in both gameplay arms before a fresh strength test.

The evidence supports local technical feasibility, not the claim that this LLM or this fine-tune is the right strategic model. Five games, correlated labels, pass imbalance, narrow adapter placement, and limited retention are plausible limitations. We have not isolated their individual effects. The results also do not establish that pretrained LLMs generally fail at this task.

Sources: [base model](target/basilisk3-match/meta/LOCAL_QWEN_GAMES_DEV27.md), [reasoning](target/basilisk3-match/meta/LOCAL_QWEN_REASONING_DEV28.md), [own-deck context](target/basilisk3-match/meta/LOCAL_QWEN_DECK_CONTEXT_DEV29.md), [training and stopped evaluation](target/basilisk3-match/meta/LOCAL_LORA_DEV31.md), [aligned runtime](target/basilisk3-match/meta/ALIGNED_TRAINING_DEV35.md).

## Data and compute: what is actually established

The completed campaign primarily used model-generated games, simulator branches, and five assistant demonstrations. It has not demonstrated a successful training pipeline based on reconstructed 17Lands records or MageZero data. Those earlier research leads should not be counted as validated inputs to these results. This report does not claim a comprehensive re-audit of every earlier worktree or public project.

Simulator data has the advantage of exact actions and transitions. Its weakness is the generating policies: repeating their play can reproduce their blind spots. Branching increases the number of observations, but thousands of branches from a small set of roots do not supply thousands of independent strategic situations.

Reconstructed external records would need a separate quality assessment: which states and actions were observed, which were inferred, whether multiple hidden histories fit the record, and whether uncertainty is preserved. Filling a gap is not evidence that the filled value is correct. No demonstrated outcome here resolves that acquisition problem.

Most compact-policy experiments ran cheaply on the local CPU. Dev36 took about 40 seconds to train the shared model, 48 seconds for specialists, and about 15 minutes for training, evaluation, audits, and replay rendering together. This shows that another useful small-policy experiment does not inherently require a 32 GB GPU.

The local Qwen work proved that bounded fine-tuning can run on the available Mac, while showing how repeated long prompts make gameplay slow. Those measurements concern this Mac and implementation, not the user's separate laptop GPU.

The saved Inkling investigation identified a possible provider route and a Kaggle notebook route, but no provider inference or training ran. Its tokenizer measurement found a longest training example of 11,215 tokens, exceeding the investigated notebook's default context. Neither long-context training capacity nor account quota was established. Provider availability and pricing in that historical note are not reverified by this report.

We have not established that a Google AI subscription grants the required GPU access, provisioned a RunPod machine, or verified a free 32 GB allocation. A notebook is an interface; its attached device, memory, session limits, and software determine what it can run. More GPU memory could enable a larger model or context, but it would not repair an uninformative objective or inadequate data by itself.

Sources: [specialist runtime](target/basilisk3-match/meta/DECK_SPECIALISTS_DEV36.md), [local fine-tuning](target/basilisk3-match/meta/LOCAL_LORA_DEV31.md), [historical Inkling access and context investigation](target/basilisk3-match/meta/INKLING_ACCESS_RESEARCH.md).

## The paused experiment

Dev37 starts from Dev36's demonstrated-deck specialists and compares two ways of assigning temporal credit during further complete-game PPO training. Both use a learned value baseline and terminal game reward. One uses GAE lambda 0.95; the other uses lambda 1, which gives every stored decision the terminal return target.

The distinction matters because decay occurs per nonforced hero decision, not per turn. A long sequence of passes and enabling actions can strongly attenuate the direct terminal-reward contribution to early choices. This is a reason to test the alternative, not proof that it solves macro strategy. Lambda 1 was already tried in a different earlier setup without an established gain.

Each arm was planned for 1,000 training games, followed by a 200-game evaluation of each endpoint and the unchanged starting policy. Qualification reproduced trained optimizer state and subsequent updates exactly.

**The campaign stopped at 296 committed training games and 2,770 optimizer updates in the short-credit arm.** The full-credit campaign has not run. There is no completed strength comparison. A monitoring timeout and later disk-reserve stops interrupted execution; those are infrastructure failures, not evidence about which learning method wins. A further continuation draft exists but is unreviewed and unlaunched. The goal remains paused.

Source: [Dev37 report](target/basilisk3-match/meta/SPECIALIST_CREDIT_DEV37.md) and [current work state](target/basilisk3-match/meta/CURRENT_WORK.json). Some later sections of the Dev37 report retain historical running-stage descriptions; its opening pause status and the current state record govern this summary.

## Which approaches still have a future?

The following are judgments from the evidence, not completed experiments or a commitment to resume work.

| Direction | Assessment | Evidence needed before scaling |
| --- | --- | --- |
| Compact structured action policy | Keep as a cheap baseline and possible deployment model | Repeatable full-game gain from a specific representation or training change |
| Deck-specific learning | Worth pursuing for regression control | Replicated gains across several taught decks, while retaining the proven fallback behavior |
| More diverse demonstrations | Worth investigating; five selected wins were insufficient here | Fresh whole-game generalization as training-game diversity increases, including failures and recovery |
| Compositional card semantics | Still plausible, but current implementations disappointed | Held-out card/mechanic transfer and better play than the unchanged parent, not merely shuffled controls |
| Learned causal continuation or value | Potentially valuable; current predictors are not ready | Reliable action discrimination on fresh games, followed by complete-game benefit |
| Hidden-world planning | Strategically relevant and largely untested here | A qualified information boundary and a bounded planner that improves fresh games |
| Pretrained LLM teacher or player | Open question; the tested Qwen fine-tune should not advance | A competent unchanged baseline, consistent training/deployment, tolerable latency, and retained behavior after training |
| More of the same PPO or failed auxiliary loss | Low priority without a new hypothesis | Evidence identifying a fixable bottleneck, rather than a larger run alone |

The largest methodological gap is that we have generated much more evidence of *fitting and execution* than of *strategic generalization*. A better next experiment would make a specific falsifiable claim: more diverse demonstrations improve unseen games; a new representation distinguishes meaningful action consequences; or bounded planning changes a losing line into a stronger distribution of outcomes. Each needs a matched control and a fixed evaluation endpoint.

For the user's macro-strategy concern, complete trajectories should remain central. Inspect whether a policy can preserve interaction, sequence mana across a plan, recover after disruption, and change roles. Such inspection explains behavior; it must not become a hidden answer key. Full-game outcomes still decide whether the behavior actually helps.

Before claiming the final target, we would need a frozen match format and deck snapshot, an explicit opponent-compatibility claim, adequate coverage of deals and initiative, and a final candidate selected without using the final test. A 70/100 observed result would satisfy the stated count under that protocol; it would not by itself establish that the underlying win probability is at least 70%.

There is no demonstrated novel winning architecture yet. There is a reusable experimental system, a concrete regression-containment result, and several negative results that narrow the search. A stronger Magic model remains a plausible research objective. The evidence does not yet justify promising that any current approach will reach it, or that buying more compute is the missing step.

## Evidence and portability

This file contains the findings and interpretation needed to read it on its own. The links provide deeper evidence, including reports, saved plans, traces, and audits. They point into the local `target/basilisk3-match` research directory, which is ignored by Git. Sharing this Markdown alone will preserve the narrative and tables, but will not include those underlying artifacts.

The canonical [decision trail](target/basilisk3-match/decisions.tsv) preserves experiment choices, corrections, and stop conditions. The [historical results](target/basilisk3-match/RESULTS.md) and individual reports contain additional implementation details. No checkpoint is promoted by this consolidation, and no paused job is resumed.
