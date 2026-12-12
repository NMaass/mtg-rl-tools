# 22nd Place: Transferring Knowledge Across Decks and Metagames

Shared knowledge, specialized strategies, and rapid adaptation in Pokémon TCG

- Leaderboard placement in this archive: **22** (熱異常)
- Article authors: Sayaka Miki
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/22nd-place-transferring-knowledge-across-decks-an
- Kaggle write-up license: MIT

---

Our team ranked **22nd of 6,807**, with a rating of **1134.8**, in the September 8 leaderboard snapshot. We chose Hydrapple and Dragapult for our final submissions.

 **Code and models:** [GitHub repository](https://github.com/LinkinPony/ptcg-rl-public). 

## Model design and training

We wanted to train one policy across several decks while allowing it to learn the sequencing and priorities each deck required. The [Orbit Wars first-place solution](https://www.kaggle.com/competitions/orbit-wars/writeups/1st-place-solution-scaling-reinforcement-learnin) and Sutton's [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) shaped our approach: give the model rich observations, enough capacity to use them, and enough training experience to learn from.

We represented each card with a learned identity embedding and 109 static features from the engine, including HP, evolution stage, and attack costs. For cards on the board, we added information about ownership, location, damage, status, attachments, and previous evolutions. We also encoded the full 60-card decklist as an unordered set with copy counts, so the model could relate the current position to the resources in its deck. Following [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588), we added eight learned register tokens to the board encoder.

Every deck used 15 shared Transformer blocks. We grouped decklists into **strategy families**, each with eight additional blocks, and gave each exact list its own learned prompts and residual modules. The trained model covered **24 lists in 20 families**.

Deck-specific prompts added learned offsets to the policy, value, and register tokens before encoding. After blocks **5, 10, 15, and 20**, we added corrections to those same tokens. Each correction combined shared bottleneck transformations, weighted by coefficients learned for that deck, with an **exact residual** from its own bottleneck network. These networks normalized a token, projected it to a smaller dimension, applied GELU, and projected back to the original width. The result was added to the token, with separate parameters for policy/register and value tokens.

At the heads, the deck's residuals adjusted the decoder query and candidate-action embeddings before scoring, changing the relative scores of legal actions. A separate network mapped the value token to three corrections, added to the win/draw/loss logits before softmax. The exact decklist determined which private networks were used, so lists in the same family could learn different action priorities and value estimates.

To incorporate history, we passed a pooled board representation through a four-layer causal Transformer that could attend to up to 192 event–state–action blocks. Its output conditioned the action and value heads. We also used public decklists to estimate which opposing cards remained unseen, and trained an auxiliary belief head to predict those cards.

![Shared and specialized model layers, history, and action decoding](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/02-Shared-and-specialized-model-layers-history-and-action-decoding.png)

*Figure 1. Shared and family layers encode the board, with exact-list residuals at selected layer boundaries and in the action and value heads. History provides additional context; colors distinguish parameter ownership.*

The engine supplied legal actions and selection constraints. We used an autoregressive pointer decoder to choose among them, reusing the card representations for action candidates. For a search or discard involving several cards, each selection became part of the input for the next. The model could therefore account for combinations without enumerating every possible subset, while engine masks kept each choice legal.

Legal actions alone did not describe their consequences. We supplied 33 additional features by asking the engine to evaluate attacks and abilities in two sampled hidden states consistent with the player's information. These features captured effects such as damage counters and spread damage.

We combined reinforcement learning with imitation from public games. Starting from previously learned weights, we ran three epochs of behavioral cloning on **7,100 games and 587,882 decisions from eight decklists**, using

$$
\mathcal L_{\mathrm{BC}}
=-\frac{1}{|\mathcal D|}\sum_{\tau\in\mathcal D}
\frac{1}{T_\tau}\sum_{t=1}^{T_\tau}
\log\pi_\theta(a_t^\tau\mid h_t^\tau).
$$

Here D is the demonstration dataset. Each trajectory τ contains one player's T decisions, with a denoting the demonstrated action and h the available context and history at step t. Averaging within trajectories gave each player's game equal weight, regardless of its length or outcome. We used AdamW with a peak learning rate of **1e-4**, a short warmup, and cosine decay. Only the policy loss was active during this stage.

We then continued with PPO, using terminal rewards of **+1 for a win, 0 for a draw, and −1 for a loss**, with no intermediate reward shaping. We computed GAE advantages from the value head's estimate of P(win) − P(loss). For actions involving several selections, we used values for partially completed actions to divide the advantage among choices while preserving its total. We applied PPO clipping separately to each choice and summed the contributions within the decision.

The full training objective was

$$
\begin{aligned}
\mathcal L&=\mathcal L_{\mathrm{PPO}}+c_V\mathcal L_V
-c_H\mathcal H+c_B\mathcal L_B,\\
\mathcal L_V&=\tfrac12\left(\mathcal L_{\mathrm{state}}+\mathcal L_{\mathrm{prefix}}\right).
\end{aligned}
$$

Both value losses used clipped regression to the same return target. For partial selections, we averaged the value errors over choices and summed the choice entropies for H. To train the belief head, we normalized the counts of unseen opposing cards into a target distribution. The belief loss was cross-entropy divided by the logarithm of the card vocabulary size. These targets came from the actual opposing deck during training, while the policy saw only information available to the player. We averaged RL losses within decks before combining them with the target deck weights; belief supervision included only decisions with nonempty targets.

We initially trained all layers, then froze the shared layers while adapting individual decks. When joint training resumed, we warmed the shared learning rate from **5e-6 to 1e-5**. We used **5e-5** for specialized parameters so they could adapt faster. Both rates then stayed fixed. The final joint-training settings were:

| Setting | Value |
|---|---|
| Optimizer | AdamW; β₁ = 0.9, β₂ = 0.999; weight decay 0.01 |
| Learning rate | Shared: **1e-5**; family and exact-list parameters: **5e-5** |
| Discount / GAE parameter | γ = 1.0 / λ = 0.99 |
| Policy / value clipping | 0.2 / 0.2 |
| Value / entropy / belief weights | 0.5 / 0.01 / 0.05 |
| Decisions per optimizer step | 16,000, accumulated from smaller GPU batches |
| PPO epochs per collection | 1 |
| Maximum gradient norm | 1.0 |

We targeted an opponent mix of **35% current policy, 55% historical policies, and 10% fixed public agents**, sampling difficult historical opponents more often. In current-policy self-play, we trained on both players' decisions.

## Deck selection and iteration

Training across decks gave us flexibility as the metagame changed. Most lists came from [Limitless](https://limitlesstcg.com/decks) or successful Kaggle competitors, with a few modifications developed with GPT-5.6 and Fable 5. We identify specific lists by compact **deck hashes**; the appendix DECKS.md contains all 27 lists in our matchup evaluation.

For our selected Hydrapple list, **1628cfd93d1e**, we copied the specialized parameters from an earlier Hydrapple list, **6e5a0a56c7ef**, and kept the shared layers. We first trained only the copies, then resumed joint training. The new list thus had its own parameters without having to learn from scratch.


![Copying a trained Hydrapple strategy for a new decklist](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/03-Copying-a-trained-Hydrapple-strategy-for-a-new-decklist.png)


*Figure 2. The new Hydrapple list starts with copies of an existing strategy's parameters. These adapt independently before training resumes on both shared and specialized layers.*

To compare decks, our August 14 evaluation tested 18 saved policies from successive training stages, each playing all 27 lists. Every candidate faced the same reference policy on every opposing list, with equal numbers of games going first and second and independent shuffles. The table pools **209,702 resolved games** across the saved policies, weights opponents equally, and counts draws as half a win.

| Rank | Deck | Exact hash | Score | Matchups above 50% |
|---|---|---|---:|---:|
| 1 | Alakazam · 2× Nighttime Mine | 2effe81eb4f1 | 59.2% | 18/27 |
| 2 | Alakazam · 3× Battle Cage | cd0ce8f39f3a | 58.2% | 18/27 |
| 3 | Crustle / Kangaskhan · 2× Kangaskhan; 4× Crushing Hammer | ad60d426b61d | 58.2% | 18/27 |
| 4 | Hydrapple / Meganium · 2× Dawn; 2× Poké Pad | 1628cfd93d1e | 58.1% | 20/27 |
| 5 | Dragapult / Munkidori | 15225166d768 | 55.6% | 17/27 |

![Rankings of 27 decklists and Hydrapple and Dragapult matchup scores](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/04-Rankings-of-27-decklists-and-Hydrapple-and-Dragapult-matchup-scores.png)

*Figure 3. Left: each deck's average score across opponents. Right: Hydrapple and Dragapult's scores against that row's deck. Draws count as half a win; green marks scores above 50%.*

Hydrapple had the most matchups above 50%, including **61.5% against Dragapult/Munkidori**. Alakazam was its weakness: Hydrapple scored 35.1% and 43.4% against the two leading lists, whereas Dragapult scored 53.5% and 59.7%. Follow-up evaluations on August 16 supported this complementarity. Together with Dragapult's prevalence late in the competition, this made it a natural second deck.

Our Hydrapple list came from [ANDPAD's public replay](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55456492&episodeId=92577613). Ogerpon attaches Grass Energy and draws cards, Meganium increases the Energy those cards provide, and Hydrapple turns that Energy into damage. Forest of Vitality helps establish the evolved Pokémon. Playing the deck well requires sequencing searches, draws, evolutions, attachments, and retreats to bring these pieces together.

![Hydrapple's Energy interactions and an example turn](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/05-Hydrapple-s-Energy-interactions-and-an-example-turn.png)

*Figure 4. An engine probe confirms a 330-damage attack with five Grass Energy cards and Meganium. [Replay 93856647](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55564817&episodeId=93856647) shows our policy setting up and attacking in a game it won six prizes to none.*

We first tried Hydrapple after asking GPT for decks that could challenge Grimmsnarl, Alakazam, and Dragapult. It struggled at first, then climbed from near the bottom of our local rankings to first and gave us our first temporary Kaggle rank 1. Alakazam later scored higher locally but disappointed in our submissions. We had also grown attached to Hydrapple after watching it improve, and chose to stay with it.

## Training throughput

Improving throughput took more engineering effort than any other part of the project. We used C++ for batched simulation and engine probes, with GPU inference in the collection workers and GPU updates in a separate learner. We measured throughput over complete training cycles.

The main optimizations were packed attention, BF16, and batching samples by strategy family to reduce padding and tensor copies. In our August 8 comparison, family grouping, compiled layers, and improved history reconstruction reduced the learner phase from **635 to 349 seconds** and raised end-to-end throughput from **971 to 1,615 decisions/s**, while preserving the training objective and optimizer-step boundaries.

We also overlapped collection and learning: workers collected the next window of decisions while the learner updated on the current one. This kept workers busy, but meant the next update used data from a policy one update old.

![Packing, family batching, and overlapping collection with learning](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/06-Packing-family-batching-and-overlapping-collection-with-learning.png)


*Figure 5. Packing reduces padding, family batching groups compatible samples, and the pipeline overlaps collection for window k with learning from window k−1.*

During final joint training, median throughput reached **1,961 retained decisions/s**. Our records account for at least **1.266 billion decisions retained for training** across the selected model's lineage; some earlier records are incomplete. For deployment, we kept only Hydrapple's required parameters, leaving **86.3 million**. In an August 17 evaluation of 400 games, complete agent calls averaged **0.140 seconds** using three CPU threads and greedy action selection.

## Conclusion

We built an architecture that was not tied to any particular deck or metagame. This let us adapt quickly as the field changed and introduce new decklists while reusing what the model had already learned. Our final Hydrapple submissions demonstrated the practical value of this flexibility. The same design gives us a foundation for adapting to future changes in the card pool, including cards being removed, revised, or added.

Time pressure left us with too little opportunity for early ablations. In **76,800 post-competition full-game trials** on a fixed Hydrapple panel, resetting history at every decision changed the score by **+0.24 percentage points** (95% interval −0.82 to +1.29), while masking the engine-derived features reduced it by **2.50 points** (95% interval −3.54 to −1.43). The limited effect of history on this panel suggests that a simpler model could have saved engineering effort. In future work, we want to test these choices earlier and explore how well the approach transfers to new decks.

This was the most fun we've had in a Kaggle competition. A huge thank you to the organizers and all competitors for making it such a great contest. We can't wait to keep competing in future Playgrounds!
