# 25 additional research directions for a Magic: The Gathering playing bot

**Research cutoff: December 12, 2026. Scope: two-player gameplay with fixed decklists.** Deck construction, drafting, deck selection, and sideboard optimization are excluded. A proposal can be a complete learning approach or a component of a stronger combined system.

## Recommendation

Build around a fast learned policy, then pursue improvements in three places: reasoning consistently under hidden information, solving constrained Magic decisions explicitly, and obtaining a more informative training signal from each game. The highest-value early experiments are Q-boosting, interruptible priority handling, future-aware mana payments, mulligan optimization, paired counterfactual training, and actively selected expert corrections. The largest strategic research bet is information-set-consistent subgame solving.

The additions below are numbered **26–50** to follow the 25 archived teams. “Distinct” means a different mechanism from the documented approaches, not a claim that the underlying concept is a new invention. All proposed Magic applications require evaluation; evidence from another game is a reason to experiment, not proof of Magic strength.

## What the archive already contains

The supplied archive has **24 writeup files from 23 teams**. Ranks 21 and 25 explicitly have no public writeup. The audit covered the available writeup text and graphics captions/OCR; embedded external videos and every raster/SVG detail were not independently analyzed.

The competition closed August 31, 2026, and many archived writeups were published in September. Treating the collection as only basic August-era PPO would understate it. It already includes:

- Transformers and recurrent policies; semantic card embeddings; structured engine-program and relational features.
- Imitation, self-play PPO, specialist policies, opponent leagues, and dedicated exploiters.
- Hidden-card memory, Bayesian archetype inference, expected hidden-card counts, and negative evidence from actions not taken.
- Privileged training critics, outcome/effect auxiliary heads, and distributional values.
- Engine lookahead, sampled hidden worlds, Gumbel/PUCT/ISMCTS-style search, and public-information lethal proofs.
- Autoregressive choices, approximate action macros, equivalent-action merging, teacher distillation, and boosted-tree models.
- Human replay review and targeted training interventions.

Consequently, “use search,” “add beliefs,” “train a specialist,” “use an LLM to parse cards,” and “ask an expert to review games” are not sufficient additions on their own. Several writeups also report that extra search failed to improve play or made it worse.

## Recent research that changes the menu

These sources are primary papers or project documentation. Their results should be kept separate from the Magic adaptations proposed here.

| Source | Verified timing | Relevance |
|---|---|---|
| [Ataraxos: Scalable decision-making for games of imperfect information](https://www.nature.com/articles/s41586-026-11036-y) | September 30, 2026 | Coordinate self-play learning and decision-time policy improvement under hidden information. |
| [NashDreamer](https://arxiv.org/abs/2609.01549) | September 1, 2026 | Learn multi-agent latent dynamics for competitive imperfect-information games. |
| [Local Updates, Global Learning](https://arxiv.org/pdf/2609.03660) | September 3, 2026 | Alternate local value/regret updates with global batch-model fitting. |
| [Look Back](https://arxiv.org/abs/2611.29259) | November 22, 2026 | Separate action effects from environmental luck using counterfactual returns. |
| [Prompt, Prove, Patch](https://arxiv.org/abs/2612.08961) | December 5, 2026 | Generate and repair executable policies using verified counterexamples. |
| [Property-Guided LLM Program Synthesis for Planning](https://arxiv.org/abs/2605.16142) | First posted May 15; revised December 9, 2026 | Give a program synthesizer concrete failures of formal properties. |
| [GAE Falls Short / Q-boosting](https://arxiv.org/abs/2605.19235) | First posted May 19, 2026; listed at NeurIPS 2026 | Reduce stochastic-action noise in policy learning. This is an earlier 2026 idea absent from the archive, not a post-August invention. |

The [MageZero README](https://github.com/WillWroble/MageZero/blob/main/README.md) reports an October 2026 third public alpha with a precompiled XMage distribution and training CLI. [Spellbench](https://jackmaiorino.github.io/spellbench/index.html) publishes a December 6 Foundations reference panel. These are useful starting points for implementation and comparison; neither establishes that the proposals below already achieve expert human play.

## A. Change the learning and search machinery

### 26. Make search a controlled improvement to the learned mixed strategy

**Proposal.** Adapt Ataraxos-style decision-time improvement: evaluate candidate actions under sampled hidden states, then make a bounded update to the current action distribution using an objective coordinated with self-play training. Sample from that improved distribution. This is a local policy-distribution update, not online fine-tuning of all network weights.

**Magic application.** Determine how often to attack into a possible trick or leave interaction mana available. The objective includes sustaining a strategically sensible mixture of actions, rather than always taking the largest noisy rollout estimate.

**Distinct from the archive.** Rank 5 already has Gumbel search, and several teams use sampled worlds. The addition is the alignment between the learning update, decision-time update, regularization, and stochastic deployment.

**First experiment.** In a small fixed-deck interaction game, compare the raw policy, rollout argmax, Gumbel search, and the regularized update at equal simulator cost. Use exact exploitability only where the subgame is small enough to solve.

**Risk.** Bad beliefs or a large update can still make search worse. The source demonstrates the approach in other games, not Magic. **Evidence:** Ataraxos.

### 27. Replace ordinary GAE with Q-boosting

**Proposal.** Use a training-only action-value critic and Expected SARSA-style backups to average over stochastic future actions. Keep the actor restricted to the information available to its player. This changes how learning assigns credit while retaining a familiar policy-optimization framework.

**Magic application.** An early sequencing choice should not receive wildly different credit merely because later sampled attacks or blocks happened to go well or badly.

**Distinct from the archive.** Ranks 2, 3, 9, and 17 already use privileged critics. The extra mechanism is a Q critic and expectation over action choices, rather than simply a better state-value baseline. This specifically targets action-sampling variance.

**First experiment.** Change only the advantage estimator for a fixed matchup. Compare learning curves at matched simulator steps and also report wall-clock cost across multiple seeds.

**Risk.** Summing over all legal actions can be expensive in large combats; approximating that expectation can reintroduce error. **Evidence:** Fan and Farina’s Q-boosting/VRPO paper, first posted May 2026.

### 28. Solve tactical situations across whole private-hand ranges

**Proposal.** At a combat or stack boundary, solve an imperfect-information subgame for both players’ contingent strategies. Force decisions to agree across hidden states the acting player cannot distinguish. Use a learned continuation value where the bounded subgame ends.

**Magic application.** Attacking a 3/3 into a 4/4 can make sense with a trick or as a bluff. The defender must react to the same observed attack without knowing which hand produced it. A solver must preserve that uncertainty throughout the continuation.

**Distinct from the archive.** Sampling a hand, solving as if it were known, and averaging is different: it can allow a future policy to react to information it never receives. The proposal directly addresses that problem, often called strategy fusion.

**First experiment.** Solve two-creature games with one or two possible private tricks exactly. Compare against determinized search before expanding the card pool.

**Risk.** Hand ranges, history, and boundary values can become enormous. Approximate Magic implementations do not automatically inherit equilibrium guarantees from poker solvers. [ReBeL (2020)](https://arxiv.org/abs/2007.13544) is a primary foundation for this direction. Current work includes the author-listed NeurIPS 2026 paper on public-belief search, but its inaccessible full text was not used for performance claims.

### 29. Learn a multi-agent world model for strategic imagination

**Proposal.** Train a centralized latent dynamics model from simulator trajectories while maintaining separate player-visible observations and policies. Use short imagined rollouts for strategic training; use the real engine for legality, exact consequences, and evaluation.

**Magic application.** Estimate whether a line tends toward a favorable race, resource exhaustion, or an unmanageable opposing engine across several turns, without requiring every training rollout to be fully simulated at the lowest level.

**Distinct from the archive.** Rank 20 predicts immediate successor representations. This proposal learns a multi-step model that separates game dynamics from both players’ changing policies, then uses it to generate training experience.

**First experiment.** Restrict to one matchup and short rollout horizons. Compare imagined and engine-derived action rankings, then require a net improvement in sample efficiency and actual playing strength.

**Risk.** Model errors compound, and central training information must not become a hidden-information shortcut for the deployed actor. **Evidence:** NashDreamer, September 2026. Its guarantees assume an idealized model, not an arbitrary learned Magic simulator.

### 30. Represent hidden information as decision-relevant response capabilities

**Proposal.** Learn a compact predictive representation of what can happen under candidate lines: probability of one usable answer, two answers, a protected blocker, immediate lethal, or a successful follow-up. Condition these questions on mana, timing, targets, and the proposed action.

**Magic application.** Several removal spells may be interchangeable against the current creature. They cease to be interchangeable if only one can hit its color, if a spell is sorcery-speed, or if the opponent needs to answer twice.

**Distinct from the archive.** Card embeddings, effect features, and marginal hidden-card counts already exist. This is a decision-conditioned compression target: retain distinctions that change continuation values, and test which distinctions can safely be discarded.

**First experiment.** Compare a full-hand posterior with a response-capability representation on the same tactical decisions and compute budget. Include near-identical states where a hidden distinction changes the best action.

**Risk.** A compact vector can confidently erase the one relevant difference. This is our research proposal; no claim of a proven sufficient representation for full Magic is being made.

## B. Improve reasoning about hidden information

### 31. Model complete plausible hands, including correlations

**Proposal.** Learn a constrained generative posterior over entire hidden hands. Respect hand size, deck copy counts, public reveals, searches, discards, and known cards. Preserve dependencies between cards instead of predicting each card’s probability independently.

**Magic application.** If the opponent has one unknown card, it cannot simultaneously be removal and a counterspell. With two cards, whether the answers tend to occur together can determine whether presenting two threats is safe.

**Distinct from the archive.** Rank 6 already learns Bayesian beliefs and negative evidence from non-actions. The new target is the legal joint distribution and its correlations, not Bayesian inference itself.

**First experiment.** Score joint predictions on held-out trajectories, reserving actual private hands for evaluation only. Then test decisions deliberately sensitive to correlated answers.

**Risk.** A posterior trained only on the bot’s own behavior can misread human or unfamiliar policies. The model also needs an appropriate uncertainty model when the opposing list is not known in advance.

### 32. Infer how this opponent plays, separately from which deck they have

**Proposal.** Maintain a posterior over opponent behavior: willingness to counter early threats, bluff frequency, removal patience, risk tolerance, or preferred trade patterns. Update this alongside hidden-card beliefs and fall back toward a population prior when evidence is scarce.

**Magic application.** Passing with mana available means something different for an opponent who counters every first threat than for one who saves interaction for a specific engine card.

**Distinct from the archive.** Archetype routing and population-average non-action inference already appear. Rank 10 also conditions imitation on demonstrator identity. This proposal adapts to an initially unknown opponent’s behavior during play rather than using a fixed identity or deck classifier.

**First experiment.** Give several scripted or learned styles identical decks. Test adaptation to held-out styles after different amounts of observed play, including deliberate style changes.

**Risk.** A weak hand can look like a cautious player. Overfitting a few observations is worse than using a well-calibrated generic opponent model.

### 33. Choose lines partly for the information they obtain

**Proposal.** Value an action by the future decisions it enables after observing the opponent’s response. The objective remains winning probability; information is useful only when it can change a subsequent choice.

**Magic application.** Use a reveal effect before committing resources, or lead with an expendable threat when the response can change whether to expose the important one. Include the mana, card, and tempo cost of probing.

**Distinct from the archive.** Existing belief models interpret information that arrives. This proposal actively selects actions to obtain decision-relevant information and evaluates a conditional follow-up policy.

**First experiment.** Construct paired scenarios where a probe is useful and where the same information arrives too late or cannot change the play. The bot should buy information only in the useful cases.

**Risk.** Rewarding lower uncertainty directly encourages pointless probing. An opponent declining to act is evidence, not proof that an answer is absent.

### 34. Model what your plays reveal about your own hand

**Proposal.** Add an explicit model of the opponent’s posterior over our hand. Evaluate how a candidate action changes that posterior and therefore changes their likely responses. Learn when to preserve ambiguity or reveal a resource for tactical gain.

**Magic application.** If the bot leaves interaction mana available only when it actually has interaction, an observant opponent can exploit that pattern. Its attack and mana-use patterns should remain credible across multiple private holdings when doing so has strategic value.

**Distinct from the archive.** This adds a second-order belief object: what the opponent believes about us. It is separate from estimating their hidden cards. A full equilibrium solver might learn the behavior implicitly; here it becomes an explicit modeling experiment.

**First experiment.** Use a small bluffing combat game against an adaptive defender. Measure whether the defender can infer private holdings from otherwise comparable public choices and exploit that inference.

**Risk.** Modeling an opponent who is more attentive than the real one can waste resources. This must be judged by winning performance, not merely by making actions harder to predict.

### 35. Train against plausible errors in the belief model

**Proposal.** Maintain a calibrated set of plausible opponent-hand distributions around the nominal posterior. Optimize a controlled mixture of average-case value and performance under credible belief errors.

**Magic application.** If the estimated probability of a board wipe is slightly wrong, the bot should not collapse into reckless overextension. It also should not play every game as though the opponent certainly has the wipe.

**Distinct from the archive.** This models uncertainty about the belief estimator itself. It is different from using a posterior, adding more opponent snapshots, or choosing the worst imaginable hidden hand.

**First experiment.** Keep decklists fixed while changing opponent behavior or deliberately perturbing the prior. Look for robustness improvements without a large loss against the original distribution.

**Risk.** Excessive pessimism produces passive, losing play. Calibrate the size of the uncertainty set from actual posterior errors and evaluate the tradeoff explicitly.

## C. Exploit Magic’s decision structure

Magic’s priority windows, stack, combat assignments, and mulligan rules create useful specialized problems. The rules interface must preserve the player’s actual opportunities to act. The current official reference used here is the [Comprehensive Rules effective November 6, 2026](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt), especially rules 103.5, 117, and 508–510.

### 36. Learn interruptible policies for passing priority

**Proposal.** Let the policy choose conditional waiting instructions, such as “wait until a spell targets this creature” or “wait until the next relevant combat window.” Check the instruction at every genuine decision boundary and interrupt it when its condition or strategic assumptions change.

**Magic application.** Holding removal should not require the network to rediscover the same plan at many consecutive pass decisions. It must still regain control when an opposing action makes responding important.

**Distinct from the archive.** Rank 16 has macros, and several teams compress automatic effects. This is learned waiting across another player’s actions with explicit interrupt and termination conditions.

**First experiment.** Compare raw priority decisions with interruptible options using the same underlying policy capacity. Measure missed responses, effective decision horizon, training speed, and full-game strength.

**Risk.** An incorrect stop condition can skip the only winning opportunity. Preserve all response windows in the engine; compress the policy’s decisions, not the rules.

### 37. Remove redundant action sequences only when their equivalence is certified

**Proposal.** Use partial-order reduction: identify independent actions whose order can be exchanged without changing relevant state, observations, or opponent opportunities. Search one representative of each such sequence class.

**Magic application.** Some payment permutations using genuinely interchangeable resources can be collapsed. Spell order often cannot, because triggers, information, costs, and responses can differ.

**Distinct from the archive.** Rank 11 merges equivalent individual candidates; rank 16 accepts approximately equivalent macro outcomes. Here the reduction applies to sequences and requires an information-preserving independence condition.

**First experiment.** Exhaustively compare full and reduced search trees on small scenarios. Include adversarial examples where the final board looks identical but the available responses differ.

**Risk.** Final-board equality alone is insufficient. Begin with a narrow set of provable equivalences and measure the search budget saved before expanding coverage.

### 38. Optimize mana payments for the future actions they preserve

**Proposal.** Enumerate legal payment choices into distinct residual-resource classes. Evaluate the continuation value of the plays each payment leaves available. Let a constrained optimizer select the payment while a learned model estimates strategic opportunity cost.

**Magic application.** Two payments cast the same creature, but only one leaves the colors for interaction, preserves a utility land, or avoids tapping a creature needed as a blocker.

**Distinct from the archive.** Resource features and autoregressive selections are already present. This explicitly reasons over future action availability after payment, rather than learning a generic sequence of taps or assigning fixed prices to colors.

**First experiment.** Freeze spell selection and replace only the payment module. Use difficult resource-preservation positions, then test complete paired games.

**Risk.** Mana restrictions, resource interactions, and future draws make a single scalar price per color inadequate. The optimizer must use the current engine’s legal payment semantics.

### 39. Solve mulligans as a fixed-deck optimal-stopping problem

**Proposal.** Compare the value of keeping, with optimized bottoming, to the expected value of a redraw followed by another keep/mulligan decision. Use the known deck’s draw distribution and condition values on play/draw and legitimately known matchup information.

**Magic application.** A two-land hand can be excellent or unkeepable depending on colors, curve, interaction, and the opponent. Bottoming the wrong card can undo an otherwise sound keep decision.

**Distinct from the archive.** The archive discusses Pokémon setup and opening-hand probabilities but does not solve an equivalent discretionary mulligan problem. The decklist stays fixed throughout.

**First experiment.** Compare against a land-count heuristic and the baseline policy. Evaluate downstream full-game win rates, not an invented score for how attractive the hand looks.

**Risk.** A weak continuation model makes bad keep values. Re-estimate the stopping policy as the playing policy improves; keep mulligan-specific rules and formats explicit.

### 40. Optimize entire attack and block assignments

**Proposal.** Treat combat as a structured adversarial optimization problem. Generate attack sets, evaluate legal defensive assignments and relevant responses, and use learned continuation estimates to prioritize candidates. Any pruning claimed to preserve exactness needs valid bounds. Preserve dependencies among creatures rather than deciding each one independently.

**Magic application.** An apparently poor attacker can force a block that protects another attacker or changes the next-turn race. The best defense may preserve a critical engine creature instead of maximizing immediate material.

**Distinct from the archive.** A lethal prover asks whether a win can be forced immediately. This solves general nonlethal exchanges. It also addresses a different bottleneck from #28: #28 preserves private information; #40 efficiently searches combinatorial assignments.

**First experiment.** Solve small public-board combats exactly, then add one possible hidden trick. Compare decision regret and eventual win rate against a generic sequential attacker/blocker head.

**Risk.** Ignoring instant-speed interactions creates confidently wrong solutions. Treat the combat optimizer as a candidate generator or bounded solver unless all relevant continuations are represented.

### 41. Refine strategic abstractions when a counterexample proves they are too coarse

**Proposal.** Start with a compact representation that merges similar states or actions. When detailed simulation reveals that a merged distinction changes the best decision, retain that witness and split the abstraction only where necessary.

**Magic application.** Initially treat two lands as equivalent, then separate them when one has a relevant activated ability. Initially group two creatures, then split them when a death trigger changes a trade.

**Distinct from the archive.** Rank 16 chooses fixed expert abstractions. This method learns which distinctions deserve added complexity from demonstrated decision errors. Unlike #37, it allows a provisional approximation and repairs it rather than requiring exact equivalence from the start.

**First experiment.** Deliberately start with coarse mana/combat abstractions. Measure how many refinements recover correct small-state decisions, compared with increasing detail everywhere.

**Risk.** Refinement can grow until it recreates the original huge state space. Prioritize witnesses by measured decision loss and recurrence.

### 42. Build small imperfect-information endgame tablebases

**Proposal.** Exactly solve restricted late-game families and store their information-set values and contingent policies. Include the remaining possible draws and opponent holdings. Use the results both at runtime and as strong training targets.

**Magic application.** A race with one relevant attacker, a small set of live draws, and two possible opposing instants can teach when to wait, bluff, trade, or play toward an out.

**Distinct from the archive.** Immediate lethal proof does not solve multi-turn stochastic endings. This is a bounded strategic solution, including positions without a forced immediate win.

**First experiment.** Solve one tiny ending family; hold out combinations of resources and responses. Test whether learned values transfer to similar endings in complete games.

**Risk.** Information sets, cycles, and horizon truncation complicate exact solving. State the limits of each tablebase, and never index the deployed policy by an opponent’s actual hidden hand.

## D. Get more learning from simulations and expert time

### 43. Use paired counterfactual continuations to separate play quality from luck

**Proposal.** At selected decisions, compare alternative lines across matched hidden-state samples and appropriately coupled chance events. Train on estimates of how the choice changes winning chances, or use those estimates as variance-reduction signals.

**Magic application.** Distinguish a sound line that loses to an unlikely topdeck from a bad line rescued by a lucky draw.

**Distinct from the archive.** Rank 20 contrasts immediate successor representations, and rank 16 learns rollout-based macro values. This adds systematically paired multi-turn counterfactual credit throughout training.

**First experiment.** Compare ordinary and paired action-value estimates at equal simulator cost. Measure action-ranking stability, label variance, and downstream policy improvement.

**Risk.** Reusing the same RNG seed is not enough when actions change draw or shuffle events. Preserve correct marginal distributions, average over the player’s hidden-state uncertainty, and do not replace a valid learning objective with uncorrected hindsight labels. **Evidence:** Look Back, November 22, 2026; the simulator-based Magic adaptation is our proposal.

### 44. Spend expert annotations on decisions the bot is likely to mishandle

**Proposal.** Select the bot’s own positions using disagreement among policies, expected consequence, and frequency. Ask the expert to compare plausible lines and identify a condition that reverses the preference. Aggregate these corrections into subsequent training.

**Magic application.** Ask: “Which of these two attacks would you choose, and what range of opposing hands makes you switch?” This captures a strategic boundary rather than a single unexplained move.

**Distinct from the archive.** Several teams inspect replays. The addition is an explicit active-query criterion, on-policy correction dataset, and learning objective for alternatives and conditional preferences.

**First experiment.** Compare 200 actively selected annotations with 200 random annotations under the same expert-time budget. Evaluate on untouched decisions and fresh games.

**Risk.** Experts can disagree, and outcome knowledge can bias labels. Show only information available at the decision and allow “uncertain” or “both are defensible.” This is particularly attractive when the project has access to an expert Magic player.

### 45. Train an adversary to find difficult, reachable positions

**Proposal.** Search legal trajectories for positions the current player mishandles but a stronger reference can improve on. Restart some training from those replayable positions, while retaining ordinary complete games in the training mix.

**Magic application.** Find situations where spending the last removal spell too early loses to a second threat, including closely related positions where racing is actually correct.

**Distinct from the archive.** Opponent leagues, random initial boards, and matchup curricula already exist. This proposal selects specific reachable states using demonstrated decision loss, a better continuation, and relevance to real play.

**First experiment.** Introduce a small controlled share of such restarts. Require fewer targeted mistakes and improved or preserved full-game strength on a separate evaluation set.

**Risk.** A failure-seeking generator can concentrate on hopeless, impossible, or irrelevant positions. Require a legal replay prefix, a demonstrably better line, and occurrence-aware sampling.

### 46. Synthesize and repair executable strategy programs

**Proposal.** Let an LLM propose a short conditional policy for a bounded tactical family. A simulator and verifier search for legal counterexamples; those failures drive revision. Retain explicit applicability conditions, fallback behavior, and the scope of verification.

**Magic application.** Generate a pilot for a sacrifice/combo engine that knows what resources to preserve, how to respond to an interruption, and when to abandon the attempt.

**Distinct from the archive.** This is a learned program-repair loop, beyond fixed macros, card-text parsing, or an LLM selecting each move. The model’s output must survive executable tests against adversarial responses.

**First experiment.** Choose one tactical family. Compare counterexample feedback with numeric win-rate feedback at equal synthesis cost, then test unseen interruptions and resource configurations.

**Risk.** Bounded testing is not a proof of general correctness. Verified success in one family does not imply global strategic optimality. **Evidence:** Prompt, Prove, Patch, December 5, and Property-Guided LLM Program Synthesis, revised December 9, 2026.

### 47. Retrieve solved strategic motifs and revalidate them

**Proposal.** Store solved cases with structural preconditions, relevant hidden-information ranges, successful continuations, and known counterexamples. Retrieve a few candidates for the current state, check their applicability, and use them to guide search.

**Magic application.** A previously solved “two threats versus one usable answer” motif may suggest sequencing. It must be rejected if the current mana, target restrictions, or response range invalidates it.

**Distinct from the archive.** Current-game history tokens remember what happened in this game. This retrieves solved decision structure across games. Unlike #46, retrieval need not generate or repair a new executable program.

**First experiment.** Hold out complete games and near-related state families. Compare search with and without retrieval at matched cost, including near-misses that should fail the applicability check.

**Risk.** Surface similarity is unreliable. Stored examples must not import the actual hidden hand from their source game as if it were known now.

### 48. Learn when more computation is likely to improve the move

**Proposal.** Train a controller to choose among immediate action, more belief samples, a deeper tactical solve, or a larger evaluator. Train it on measured improvements from extra computation, not just policy uncertainty.

**Magic application.** Use little time on routine priority passes and more on a pivotal block, mulligan, or response sequence. A confident policy can still be wrong, so occasionally explore extra computation in apparently easy states during training.

**Distinct from the archive.** Fixed search budgets, adaptive candidate pruning, and time-bank allocation already appear. The new objective is decision-dependent expected benefit per unit of computation across the whole game.

**First experiment.** Compare uniform, time-bank, uncertainty-triggered, and learned allocation with the same total decision-time budget. Measure decisive mistakes and overruns as well as wins.

**Risk.** The controller can inherit the search method’s blind spots and repeatedly deny compute to the positions that most need it.

### 49. Use local regret updates with periodic global model refits

**Proposal.** Adapt LUGL: accumulate local tabular value or counterfactual-regret updates, periodically fit a batch model to generalize those updates, then continue with the new approximation. Begin with a bounded matchup or tactical subgame where abstractions make repeated situations common.

**Magic application.** Learn fine-grained response thresholds in a compact combat or stack game without committing every part of the project to a large neural-network training loop.

**Distinct from the archive.** Rank 16 uses Monte Carlo candidate labels and XGBoost; rank 24 uses boosted-tree imitation teachers. The addition is the alternating local RL/regret-update and global-refit mechanism, particularly information-set counterfactual regrets, not boosted trees themselves.

**First experiment.** Compare the refit loop against neural regret/value learning using the same observable features and simulation budget.

**Risk.** Full Magic produces few repeated raw states. The abstraction must be useful, and small-game results do not establish full-game scalability. **Evidence:** Local Updates, Global Learning, September 2026.

### 50. Teach decision boundaries through minimal, valid state changes

**Proposal.** Construct paired states that differ in one strategically meaningful condition. Supervise both sensitivity—when the preferred action should change—and invariance—when an irrelevant change should leave the preference intact.

**Magic application.** Compare an attack with and without one relevant untapped source, with the defender one life above or below a threshold, or with a relevant death trigger present or absent. Ask what changes the decision rather than rewarding an explanation alone.

**Distinct from the archive.** Rank 20 contrasts action-induced next states. This contrasts input positions and action preferences. #45 selects hard positions; #50 specifies a learning objective over controlled pairs.

**First experiment.** Hold out entire combinations of mechanics. Measure correct preference flips, stability under irrelevant edits, and transfer to complete games.

**Risk.** A one-field edit can create an unreachable or causally inconsistent state. Use validated local subgames or legal generated trajectories, and keep mechanic tests distinct from representative gameplay training.

## Which experiments to start with

The priorities below are research judgments, not measured win-rate predictions.

| Priority | Direction | Why it earns an early experiment |
|---|---|---|
| 1 | **44 — Active expert correction** | Immediately turns scarce expert time into targeted data and exposes what the model misunderstands. |
| 2 | **38 — Future-aware mana payments** | A concrete Magic-specific source of mistakes; can be isolated while leaving spell choice unchanged. |
| 3 | **39 — Mulligan optimal stopping** | A bounded fixed-deck decision problem with a clear downstream outcome. |
| 4 | **27 — Q-boosting** | A precise alternative to a common training component; testable without redesigning the whole agent. |
| 5 | **43 — Paired counterfactual credit** | Could extract more learning from every expensive simulation and reduce luck-driven labels. |
| 6 | **36 — Interruptible priority options** | Potentially shortens the effective decision horizon while preserving tactical control. |
| Largest research bet | **28 — Whole-range tactical solving** | Directly addresses strategic errors caused by searching the wrong information structure. |
| Second ambitious track | **46 — Verified strategy-program synthesis** | Could discover reusable conditional plans that are difficult to learn from sparse terminal rewards. |

Start with one well-supported matchup and a small set of contrasting fixed opponents. A useful matchup should expose interaction and sequencing rather than consist entirely of racing. Freeze the original policy as a baseline; test additions individually before combining them. The archive already establishes a credible baseline recipe, so a new experiment should establish the value of its new mechanism.

## Evaluation requirements that make results interpretable

1. **Hold decklists fixed when comparing policies.** Swap seats and, where relevant, swap which agent pilots each deck. A stronger deck should not masquerade as a stronger decision algorithm.
2. **Keep evaluation outside the learning loop.** Hold out seeds, opponent policies, and tactical families. Add a small expert-reviewed set without repeatedly tuning to it.
3. **Measure cost as well as wins.** Report simulator calls, actual decision latency, training time, and memory. Compare search methods under an equal total time budget.
4. **Respect information sets.** The actor and runtime retrieval must only receive information the player knows. Privileged training targets need deliberate treatment rather than accidental leakage.
5. **Use paired comparisons carefully.** Report uncertainty across seeds and matchups. Coupled randomness must remain valid when lines alter drawing, shuffling, or event counts.
6. **Separate tactical correctness from overall strength.** A drop in missed responses or combat regret is useful evidence; improvement must ultimately survive complete-game tests.
7. **Scope strength claims.** Exact exploitability is practical only for small solved subgames. At full Magic scale, adversarial opponents provide an imperfect robustness test, not proof of equilibrium or expert-human strength.

Spellbench’s published boards provide a current example of fixed-deck comparisons and explicitly disclosed engine/benchmark boundaries. They also illustrate why a search-equipped bot should be measured against its unsupplemented policy rather than assumed stronger.

## Archive novelty map

| New IDs | Closest existing material | Added mechanism |
|---|---|---|
| 26, 28 | 5, 9, 18, 23: Gumbel/PUCT/ISMCTS, determinization | Matched regularized policy improvement; consistent contingent strategies across private ranges. |
| 27 | 2, 3, 9, 17: privileged state-value critics | Action-value expectation backups that remove additional action-sampling variance. |
| 29 | 20: immediate state-action dynamics pretraining | Multi-step, multi-agent latent imagination used for policy training. |
| 30, 31 | 6, 19, 22: expected hidden-card counts and beliefs | Decision-sufficient response queries; legal joint correlations across a whole hidden hand. |
| 32 | 6, 10, 18: action-likelihood beliefs, identity-conditioned BC, archetype routing | Online posterior over an unfamiliar opponent’s behavior, separately from cards/deck. |
| 33, 34, 35 | 1, 6, 19: information tracking and belief estimation | Active information acquisition; modeling what our actions reveal; uncertainty about the belief model. |
| 36 | 6, 14, 16: effect compression and macros | Learned, interruptible waiting through opposing actions and priority windows. |
| 37, 41 | 11, 16: equivalent individual options and fixed macro abstraction | Certified sequence independence; counterexample-driven refinement of coarse abstractions. |
| 38, 39, 40 | Resource features, general action policies, 14’s lethal prover | Future response-set payment optimization; discretionary mulligan stopping; general combat assignment solving. |
| 42 | 7, 14: immediate lethal proofs | Multi-turn stochastic imperfect-information ending solutions. |
| 43 | 16: rollout candidate values; 20: contrastive successors | Paired multi-turn causal action credit under correctly coupled chance. |
| 44, 45 | Expert replay review, leagues, random starts, curricula | Active on-policy correction objective; reachable-state adversary with verified better continuations. |
| 46, 47 | Fixed macros, semantic card parsing, history tokens | Verified conditional program synthesis; cross-game retrieval with applicability checks. |
| 48 | 16, 18: candidate pruning and time-bank search budgets | Learned decision-dependent value of additional computation. |
| 49 | 16, 24: XGBoost values and GBDT imitation | Local tabular RL/regret updates followed by periodic global batch refits. |
| 50 | 20: action-conditioned successor contrastive pretraining | Controlled input-state interventions teaching preference sensitivity and invariance. |

## Source notes and limitations

- **Archive:** `pokemon_tcg_simulation_top25.zip`, supplied in this conversation. Rank references identify its numbered team folders, not a ranking of the new proposals.
- **Competition date:** [Kaggle competition overview](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/overview).
- **Ataraxos:** [Nature article](https://www.nature.com/articles/s41586-026-11036-y). The indexed primary publication and methods excerpts were retrieved; direct full-page retrieval failed. No numerical performance claims are needed for these proposals.
- **Q-boosting/VRPO:** [Primary arXiv entry](https://arxiv.org/abs/2605.19235); [author publication list](https://web.mit.edu/~gfarina/www/publications/). The primary indexed abstract supports the mechanism; the first posting predates the competition’s end.
- **NashDreamer:** [Primary arXiv entry](https://arxiv.org/abs/2609.01549). The primary indexed abstract supports centralized multi-agent modeling; this is not a claim of Magic implementation.
- **ReBeL:** [Primary paper, 2020](https://arxiv.org/abs/2007.13544). An older foundation for information-consistent search, explicitly separated from the late-2026 developments.
- **Look Back:** [Primary paper](https://arxiv.org/abs/2611.29259). Direct primary abstract and submission date read.
- **LUGL:** [Primary full paper](https://arxiv.org/pdf/2609.03660). Direct primary text read.
- **Prompt, Prove, Patch:** [Primary paper](https://arxiv.org/abs/2612.08961). Its own abstract distinguishes bounded failure search from proof over the whole problem class.
- **Property-Guided Synthesis:** [Primary paper](https://arxiv.org/abs/2605.16142). December 9 revision date read directly; results concern classical planning.
- **Public-belief and predictive-state leads:** [Farina’s author publication list](https://web.mit.edu/~gfarina/www/publications/) confirms the NeurIPS 2026 public-belief search paper. The complete Gravel and counterfactual-predictive-state primary papers were not accessible. No performance figures or theoretical guarantees from their secondary summaries are relied on. #28 and #30 are formulated as research proposals.
- **Magic rules:** [Official November 6, 2026 Comprehensive Rules](https://media.wizards.com/2026/downloads/MagicCompRules%2020261106.txt). Rule accuracy and simulator support should be checked for the chosen card pool before training.
- **Implementation and evaluation:** [MageZero](https://github.com/WillWroble/MageZero/blob/main/README.md), [Spellbench](https://jackmaiorino.github.io/spellbench/index.html). These are current project reports with explicit scope boundaries, not independent evidence that a general expert Magic bot has been achieved.

**Recommended overall direction:** retain a compact learned policy as the everyday decision-maker; add carefully chosen Magic solvers and information-consistent planning; use counterfactual simulation and expert corrections to teach the policy where it fails. Treat each of the 25 additions as a falsifiable experiment rather than a feature checklist.
