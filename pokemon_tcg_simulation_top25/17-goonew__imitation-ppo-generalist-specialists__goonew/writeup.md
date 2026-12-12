#  17th Place Solution: Broad Coverage, Focused Specialists, Complementary Decks

A 2.56M-parameter Transformer, imitation learning, PFSP self-play PPO, and two decks with complementary matchup profiles

- Leaderboard placement in this archive: **17** (goonew)
- Article authors: goonew
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789312296888
- Kaggle write-up license: MIT

---

## Overview

1. **A ~2.6M-parameter Transformer.** The board and the legal moves are encoded as tokens of one sequence; a pointer head picks a move and an autoregressive head handles multi-select. We first trained a generalist able to pilot any archetype, then fine-tuned a few archetypes from it.
2. **Imitation learning, then PPO.** The opponents are a league of weight-frozen past checkpoints, and their decks are drawn by **two-stage PFSP** — archetype first, then a list inside it — both weighted toward what we lose to. Models are finished by weight averaging or an ensemble.
3. **We rebuilt the engine locally.** A batched VecEnv and a full CUDA port of the engine for speed, plus a determinism patch that seeds the RNG for A/B tests.
4. **Card-text embeddings** transfer learning between similar cards — for archetypes with almost no replays, and for cards unseen in training.
5. **We measured the metagame per rating band and simulated the ladder**, then submitted two archetypes that cover each other's weaknesses. 

## 

Our central challenge was **coverage, not just policy strength**.  A hole in the opponent distribution is something to be exploited. PFSP cannot select an archetype missing from its opponent pool; merely adding a deck is insufficient unless an opponent can pilot it competently. Yet imitation data follows ladder popularity, leaving uncommon archetypes poorly represented.

Our eventual entries illustrate this problem: in the recovered submission pool, Arboliva ex and Dragapult / Blaziken appeared in only **9 and 13 submissions**, respectively, with almost no daily top-episode coverage. Neither had a usable deck-specific imitation corpus.

We therefore built a generalist that could share knowledge across cards and archetypes, improved it through league-based reinforcement learning, and fine-tuned selected specialists. Finally, we chose complementary decks rather than simply taking the two highest estimated ratings.

![](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/02-Inline-image.png)

*Figure 1: Training pipeline and its connection to deck selection.*

## 1. Architecture: Reason Jointly About the Board and Legal Moves

The engine supplies a variable-length list of legal options; the agent returns indices. We encode the board and options together:

```text
[CLS] + state tokens (≤128) + action tokens (≤64)
```

Each token contains **8 categorical IDs, 28 scalars, and a mask bit**. The encoder has three post-norm Transformer layers (width 192, four attention heads) with full self-attention. The policy reads action-token representations; value heads read `[CLS]`. Shared entity tags link an action to its target Pokémon.

![](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/03-Inline-image.png)

*Figure 2: Shared encoder and output heads; dashed components are training-only.*

### Make Exact Mechanics Explicit

Our representation combines observations, tracked history, and engine-derived features:

| Token groups | Information |
|---|---|
| g1–g6, g9 | Deck/prize ledger, event history, energy types, discard counts, and scalars |
| g7 | Action-to-Pokémon entity tags |
| g8, g10–g12 | Resolved damage across 770 attacks, KO counts, uncertainty, locks, cost changes, shields, and rule modifications |
| g13 | Intermediate damage allocation for Arboliva |

## 

The principle was simple: **do not ask a small network to relearn what the engine already computes exactly**. We decoded the search API's state blob to recover persistent effects omitted from the official observation.

Arboliva exposed a particularly consequential omission. **Oil Salvo** allocates six 20-damage hits, but damage resolves only after all six selections. Without allocation context, the policy receives identical inputs repeatedly, so deterministic argmax places every hit on the same Pokémon. We exposed the engine's intermediate `State.selectCounts` through two scalars on damage-context options. This made previous allocations visible before damage resolved. Only Arboliva uses g13.

### Shared Card Representations and Conditional Decisions

Played, targeted, and effect-triggering cards share a **1,269 × 64 embedding table**, with an identity-initialized role transform. This preserves card identity across roles.

A pointer head scores legal options. For multi-select decisions, independently taking the highest-scoring options ignores dependencies: the best second discard depends on the first. Our **autoregressive decoder** instead scores remaining candidates and a learned STOP token, conditioned on earlier selections while reusing the encoder output.

![](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/04-Inline-image.png)

*Figure 3: Conditional multi-select decoding with a learned STOP.*

### Heads for Training

Three heads are used only during training.

- **Observation-only value (`v_obs`).** A 192→64→1 tanh MLP predicts the ±1 outcome, providing the baseline for PPO advantages.
- **Tactical auxiliary head (`aux`).** Six sigmoid outputs predict our Active Pokémon being knocked out next turn, the opponent taking two prizes within two turns, whether the opponent can win immediately, our next attacker's readiness, deck-out risk, and whether we take a prize next turn. These targets make short-horizon threats explicit.
- **Privileged critic (`v_priv`).** A second encoder pass appends up to 48 tokens representing the opponent's hand, deck, and prizes. A same-shaped value MLP produces predictions that are distilled into v_obs, with the aim of reducing uncertainty in value estimation. **The policy never receives these hidden-card inputs.**

The model has **2,559,629 parameters**, 86.8% in the encoder. Inference uses 2,530,179 parameters, approximately 10.2 MB in FP32.

![](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/05-Inline-image.svg)

*Figure 4: Parameter allocation by module.*

## 2. Training: Broad Initialization, Targeted Improvement

We collected **3,331 deck lists spanning 164 archetypes** from Limitless tournament results and decks recovered from **8,581 Kaggle submissions**. Deck sampling has two levels—archetype, then list—so archetype coverage and within-archetype variation remain separately controllable. This separation lets us adjust the archetype mix without tying its sampling weight to the number of collected lists.

### Imitation Learning

Across **58 days**, daily top-episode replays yielded **287,683 episodes**. We retained decisions from the winning side, extracting the observation, legal options, and selected action. Inputs were restricted to information visible to that player.

This initialized the generalist; PPO then improved it, followed by archetype-specific fine-tuning.

### A League Focused on Difficult Opponents

PPO opponents came from a league of previous checkpoints, the imitation initialization, public rule-based bots, and other archetypes' specialists. Learned opponent policies remained weight-frozen. **Two-stage PFSP** prioritized archetypes we lost to, then difficult deck lists within those archetypes. This targets weaknesses without collapsing archetype selection and list selection into one sampling decision.

![](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/06-Inline-image.png)

*Figure 5: Two-stage PFSP process that first prioritizes difficult Pokémon deck archetypes and then difficult 60-card deck lists within the chosen archetype.*

### Checkpoint Ensembles and Weighted Averages

Checkpoint aggregation mattered more than simply training longer in the following comparison:

| Method | Top-32 win rate | Inference cost |
|---|---:|---:|
| Single checkpoint | 79.16% | 1× |
| Another 21 hours of training | 79.43% | 1× |
| Four-checkpoint prediction ensemble | 82.26% | 4× |
| Weight average of the latest 64 checkpoints (SWA) | **83.49%** | **1×** |

## 

The prediction ensemble used checkpoints six hours apart; weight averaging worked best over approximately 24 hours. We submitted **Arboliva as an ensemble**, because it appeared susceptible to strategy cycling, and **Dragapult / Blaziken as a SWA model**.

![](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/07-Inline-image.svg)

*Figure 6: Nine independently verified specialists out of twelve versus the generalist on identical deck lists; gains from checkpoint aggregation.*

### Transferring Knowledge to Unseen Cards

Broader sampling alone cannot solve sparse replay coverage. We augmented the learned card table with semantic features:

```text
W_effective = W_card + α · sem_proj(S)
```

Here, `S` contains **242 features per card**: 178 structured features, including 43 effect tags, and 64 TF-IDF/SVD dimensions derived from effect text. A learned gate controls the semantic contribution. Card identity remains learnable; semantics adds a shared channel rather than replacing the ID table. The text component uses TF-IDF/SVD, not a pretrained language model. Similar effects can therefore share useful representations even when card identities differ.

![](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/08-Inline-image.png)

*Figure 7: Semantic card features, illustrated by training-seen Boss's Orders and held-out Team Rocket's Giovanni.*

#### Experiments

For evaluation, we excluded **every game containing any of ten selected decisive cards** from imitation training: **22.1% of games** became the held-out pool. Action-match accuracy on these games was **50.9% with real effect text**, compared with **43.0% without the embedding**.

This supports transfer to unseen cards, but measures agreement with replay actions—not win rate or zero-shot mastery of an entire archetype. Its practical role was to provide a more transferable starting point for subsequent reinforcement learning.

## 3. Deck Selection: Optimize for the Ladder, Then Diversify

A matchup matrix alone does not describe the opponents encountered at a particular rating. We measured **archetype distributions by rating band** and simulated the ladder to connect matchup strength with expected rating.

Each simulation started at **μ=600, σ=200** and ran **400 games** with 1v1 TrueSkill updates. Opponent selection mixed **10% uniform sampling** with **90% rating-proximity sampling**, using a fitted width of **83.5 rating points**. For each sampled result, the update was:

```text
c² = 2β² + σ² + σ_opp²
t = s · (μ − μ_opp) / c
v = φ(t) / Φ(t);  w = v(v + t)
μ ← μ + s · (σ² / c) · v
σ² ← σ² · (1 − (σ² / c²) · w)
```

Here, `s=+1` for a win and `s=−1` for a loss; φ and Φ are the standard normal density and cumulative distribution functions.

Because our matchup matrix used our own agents in both seats, we adjusted win probabilities for opponent pilot strength:

```text
p′ = Φ(Φ⁻¹(p) + (r_ref − μ_opp) / (√2 · β))
```

Here, `r_ref` is our pilot's rating with that archetype. Calibrated parameters were **β=150, τ=10, σ_opp=40**, with a **σ floor of 25**; before each game, variance increased by τ². Before the evaluation round, the simulator estimated **938** for a deck observed at **908–939**—a useful calibration check, not a guarantee of future performance.

### Two Entries, Different Failure Modes

Only two submissions could remain active. Rather than select so solely by simulated rating, we chose **Arboliva ex and Dragapult / Blaziken for their complementary weaknesses**.

The table reports **our submitted deck's wins–losses and win rate**, not the opponent's. Selected matchups are shown; totals include all tested opponents:

| Opponent archetype | Dragapult / Blaziken | Arboliva ex |
|---|---:|---:|
| Dragapult ex | 155–135 (53.4%) | 176–153 (53.5%) |
| M Kangaskhan / Slowking | 84–146 (**36.5%**) | 149–72 (**67.4%**) |
| M Kangaskhan / Crustle | 29–9 (**76.3%**) | 8–42 (**16.0%**) |
| Hydrapple ex | 97–87 (52.7%) | 72–85 (45.9%) |
| **All opponents** | **624–476 (56.7%)** | **614–495 (55.4%)** |

## 

The aggregate rates are similar; the failure modes are not. **Arboliva covers the Slowking weakness, while Dragapult / Blaziken covers Crustle.** This hedges against shifts between those opponents rather than assuming one forecast will remain correct. The smaller matchup samples, especially Crustle, also warrant caution.

![](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/09-Inline-image.png)

*Figure 8: Evaluation-round ratings, August 17–31, 2026. Dashed lines mark the final gold cutoff (1130.9) and eighth place (1214.2).*

## 4. Engineering: Make Broad Training Affordable

Coverage requires enough simulation throughput to train across many decks. **Submitted agents used only the official engine binary**; the following infrastructure was local to training and testing:

| Component | Implementation and performance |
|---|---|
| `cg_fast` | Batched low-level API bindings / VecEnv: **1.53M selections/s** |
| `cg_cuda` | Approximately 30,000 engine lines ported to a single GPU megakernel: **2.08M selections/s on an RTX 3090** |
| Determinism patch | Seeded search RNG for reproducible A/B comparisons |

## 

Larger batches with SDPA, overlapping rollouts with updates, and replacing Gloo with NCCL brought training throughput to **16,500 steps/s on four RTX 5090s**. These training rates are separate from the engine-only selection benchmarks above.

## Conclusion

We finished **17th**, with ratings roughly in the **1,100–1,200 range** during evaluation. The solution combined broad training coverage with selective specialization: semantic card features addressed sparse imitation data, engine-derived context exposed otherwise invisible decision state, PFSP targeted weak matchups, and checkpoint aggregation strengthened the final policies. Complementary deck selection then reduced reliance on a single metagame forecast.

**The key was not one universally dominant deck, but a training pipeline broad enough to discover and develop viable alternatives.**
