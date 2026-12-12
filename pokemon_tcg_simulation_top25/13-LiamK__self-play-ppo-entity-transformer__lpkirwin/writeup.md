# Liam K - PTCG strategy writeup

Self-play RL with PPO, 2.7M parameters, single model plays all decks

- Leaderboard placement in this archive: **13** (LiamK)
- Article authors: LiamK
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/liamk-ptcg-strategy-writeup
- Kaggle write-up license: MIT

---

## Summary

Before this competition I had no experience with the Pokémon TCG, so chose a model-driven approach that didn't rely on personal game knowledge. 

I trained a generalist 2.7M parameter model using pure self-play PPO. It learned most top leaderboard archetypes: 16 distinct submitted decks across 8 archetypes rated above 1100 (top ~30); four of these reached first place. I finished 13th on the final leaderboard.

The model represents all 120 cards in one fixed array. Cards keep persistent positions in this array while their in-game locations are reflected in changing attributes. A shared entity-transformer produces option logits, a selection-count distribution, and a value estimate.

The agent around the model is minimal. JSON observations from the [engine](https://matsuoinstitute.github.io/cabt/index.html) are encoded into tensors, a forward pass is run, and model outputs are decoded into actions. Small trackers enrich the observation with known card identities and past game events.

Training ran on my local machine (Intel i9, RTX 5070 Ti, 32GB RAM) using PyTorch.

## Approach

I began by thinking about what a strong PTCG-playing system would look like outside this competition. Such a system could be used (e.g.) as a training tool, a balance checker, or a computer opponent.

There are two roles it would need to take on:

1. **The pilot.** Competently play any deck, including learning new cards/decks.
2. **The builder.** Construct or evolve strong decks from a universe of available cards.

An ideal system would be self-contained: you could update the game engine with new cards, point the system at it, and have it discover strong decks and how to play them.

Creating a strong pilot is more tractable than creating a builder. The in-game decision space is much narrower than the combinatorial space of 60-card decks from a universe of 1,000+ cards. A good pilot is also a likely *prerequisite* for a good builder: without one you would struggle to evaluate the decks a builder produces.

The pilot was also more critical for the simulation competition, so that’s where I spent most of my effort. I have a number of builder ideas I am continuing to explore.

## Model architecture

I had three priorities when designing the model:

1. **Generalization.** Play all decks well with a single set of weights.
2. **Efficiency.** Push the limits of what is possible with small, locally-trained models.
3. **Simplicity.** Avoid special-casing and complex training pipelines.

The diagram below gives a high-level view:

![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/02-Inline-image.png)

*Figure 1: model architecture.*

The 2.7M-parameter model serves as both PPO actor and critic. It produces a state value, a categorical distribution over selection count, and option logits. The last two combine to determine the agent’s action.

Model inputs are parsed from the engine’s JSON observation and enriched from two sources:

* Static card/attack attributes loaded from the game engine.  
* Two (per-player) trackers remember known-but-hidden game state: each player’s own deck, revealed opponent cards, and a rolling buffer of 32 recent events.

The encoded state is egocentric: the acting player is ‘self’ and the other player is the opponent (allowing the model to learn from both seats).

A key design choice was the fixed 120-card array. I experimented with separate arrays for different card zones (deck, bench, etc.), but their heavily-variable sizes wasted computation on padded tokens. The 120-card table better matches the physical constraint of the game: cards move around, but there are always 120 of them. This model trained faster with smaller tensors, and produced noticeably stronger gameplay than previous versions.

I used five types of tokens:
![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/03-Inline-image.png)

Learned embeddings are used for categorical features. The tokens travel through a set of multi-head attention blocks:

* Events pass through **2 causal self-attention layers**, preventing past events from observing future ones. This helps in situations where event order matters (e.g. if you place a card on top of your deck and then shuffle it, the placement event is invalidated).  
* State, summary, card, and event tokens (the ‘entity’ tokens) then share **4 self-attention layers**, allowing each token to use the full game state. The value and count heads read the updated global state token.  
* The options then query the entities in a **single cross-attention layer** to produce option logits. Cross-attention felt natural, as it answers the key question the agent faces each step: “given everything we know about the game state, which option is best?”. It also avoids option self-attention, which would be quadratic in a potentially large option count.

All layers use pre-layer normalization, width 192, 6 heads, MLP ratio 2.

Finally, the action decoder draws from the count head, and then takes that many (Plackett-Luce) draws from the option logits.

## PPO implementation

Training used a straightforward implementation of [PPO](https://en.wikipedia.org/wiki/Proximal_policy_optimization). Only terminal (-1, 1) rewards were given. I used [GAE](https://arxiv.org/abs/1506.02438) as the target for the value function with γ=0.997 and λ=0.95 given the long decision-making horizon.

An older model checkpoint was used as a frozen teacher to regularize training and prevent forgetting or strategic cycles. A small penalty was added on KL divergence from the teacher’s outputs. I found this was sufficient, and didn’t try approaches like league training.

The complete objective function was:

```
L = L_ppo + c1 L_val + c2 D_pol + c3 D_val + c4 E
```

Where ` L_ppo`  is PPO loss, `L_val` is value loss, `D_pol` and `D_val` are teacher policy/value losses, and `E` is policy entropy. The other terms (c1, c2, ...) are coefficients, tuned so that gradient norms roughly matched these ratios: 70% policy loss, 20% value loss, 9% teacher regularization, 1% entropy.

## Training process

Training was as continuous as possible on my local machine, generating about 67M self-play games and 320K PPO updates over the two-month competition. This is cumulative across model iterations: when I updated the architecture I used the old model as the teacher to bootstrap the new one.

I built a database of 15K+ decks from internal and external sources (Meta Kaggle, Kaggle API, Limitless API, self-generated decks) and updated it daily.

Training cycles used broad populations of 300-400 decks weighted to reflect expected opponent distributions. Later, I used ‘focus’ training cycles which up-weighted an archetype (e.g. Slowking) or a pair of archetypes (e.g. Dragapult vs. Hydrapple) to target observed weaknesses.

After each cycle I would run student vs. teacher evaluation. If this was a statistically-significant win for the student, it would become the next cycle's teacher.

The diagram below visualizes the process. I would set 2-3 days of curriculum in advance, then use those results to inform the next round.

![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/04-Inline-image.png)

*Figure 2: the training process.*

I found these tactics helpful to break through training plateaus:

* **Use mirror matches** for up to 20% of games (same deck on both sides). Otherwise, new decks often lost >95% of their initial matches and gained no useful training signal.  
* **Temporarily boost entropy for focus decks**. Slowking, for example, requires key setup moves that the model was not exploring. In these cases I would boost the entropy coefficient by ~10x, then anneal it back to its base level. This boost *only* applied to focus decks, not the broad distribution.  
* **Cap episode length** to combat stalling. Venusaur had problems with non-terminating episodes: it can make unlimited energy-shuffling moves, so can avoid losing by never finishing its turn. I capped episode length at 300 and gave the win to whichever player had taken *fewer* actions before the cap.

Below is a chart I would regularly monitor to find decks that were strong on the external leaderboard but weak internally. Red dots highlight undertrained decks that would be prioritized for focus cycles.
![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/05-Inline-image.png)

*Figure 3: external vs. internal strength.*

## Evaluation

I used two types of evaluation:

1. **Model vs. model.** After each training cycle, the student played the teacher for 8-40K games using a broad deck distribution. To reduce noise, games were scheduled in blocks of four: two decks were drawn, and each model played both decks from both seats (moving first vs. second). Evaluation was still noisy; 2-3pp gains in win rate were needed for statistical significance.  
2. **Deck gauntlet.** Evaluate 5-10 submission candidate decks against a pool of ~200 opponents, all piloted by one model. The opponent mix had a big impact on the results and had to be chosen carefully (e.g. a high concentration of Dragapult would make Hydrapple candidates look better).

## Deck selection

With my lack of previous PTCG experience, I didn't try to construct decks card-by-card. Instead, my strategy was to use my training and evaluation framework to source a large population of candidate decks, train them, and submit the strongest ones.

In that spirit, I won’t explain detailed deck mechanics since those weren’t the basis of my strategy. Instead I'll explain how I selected decks based on analyses of archetype matchups.

To understand the distribution of decks, I used [MDS](https://en.wikipedia.org/wiki/Multidimensional_scaling) on edit distance to visualise different decks/archetypes. In the chart below, each bubble represents a deck, sized based on representation and colored based on energy mix.  
![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/06-Inline-image.png)

*Figure 4: deck archetypes (color = energy mix).*

I used these visualizations to explore archetype strengths/weaknesses using both internal and external performance data. Below, bubbles are color-coded based on an Alakazam deck’s expected win rate against every other archetype. The Alakazam cluster is on the far right (win-rate 50% by definition). Dragapult decks are at the bottom, colored red because Alakazam does poorly against Dragapult. Grass decks are on the left, in green because Alakazam reliably beats them.  
![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/07-Inline-image.png)

*Figure 5: deck archetypes (color = Alakazam's expected win-rate).*

Based on analyses like this, I submitted two decks for the final evaluation period:

1. A **Dragapult** deck with Chi-Yu.  
   1. Given the volatility of the leaderboard, I wanted one conservative pick: a consistently-strong previous submission.  
   2. The metagame was trending towards Dragapult; not unexpected, since Dragapult was so dominant in [in-person tournaments](https://limitlesstcg.com/decks?time=all&type=all&format=TEF-POR&region=all&division=all).  
   3. This Chi-Yu variant tested better locally against the Grass/Slowpoke decks also gaining ground on the leaderboard. Chi-Yu adds a Fire-vs-Grass advantage and can remove key stadiums like Academy at Night. Versus more common Dragapult decks used in the competition, this deck included TR's Watchtower to disrupt opponents' Dudunsparce engines.
2. An **Alakazam** deck.  
   1. A tactical pick, and a more direct counter to the Grass/Slowpoke trend. As seen above, Alakazam loses to Dragapult but wins against Slowking/Grass/Crustle. If those archetypes dominated the final leaderboard, a strong Alakazam submission would do well.  
   2. This hypothesis on relative strengths played out: among top 30 teams, this Alakazam deck had a 65% win-rate against Hydrapple decks and 57% against Slowking. Unfortunately, its 40% win-rate against Dragapult worked against it.
   3. The deck uses the standard mechanic of using search/draw cards and Dudunsparce to build up a large hand for Alakazam's 'Powerful Hand.' Versus the most common Alakazam decks, this version drops Nighttime Mine, Xerosic's Machinations, and Shaymin in favor of 4x Battle Cage and extra copies of other tech cards. Xerosic was useful when the meta was dominated by Alakazam, but Battle Cage is a better fit for Dragapult opponents (prevents bench damage) and made Shaymin redundant.

**Dragapult deck:**  
![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/08-Inline-image.png)

**Alakazam deck:**  
![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/09-Inline-image.png)

## Submission history

The model’s ability to generalize is highlighted in the table below, showing my submissions in the second half of the competition (after my model architecture had stabilized).

Scores above 1100 are highlighted. 16 decks across 8 archetypes reached this level. Many submissions played two different decks with the same model weights.

![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/10-Inline-image.png)

Below is a time series of each submission's score.

![](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/11-Inline-image.png)

*Figure 6: leaderboard score per submission.*

## Future work

There are several areas it would be interesting to pursue.

* Model architecture: additional summaries, scratchpad tokens for intermediate state, recurrent selection.  
* Model capacity: at 2.7M parameters, it has lots of room to grow.  
* Automate curriculum selection: frame it as a [bandit problem](https://en.wikipedia.org/wiki/Multi-armed_bandit): choosing focus areas expected to produce the largest evaluation gains.
* Continue experiments with model-driven deck building:  
  * Use the value head from the existing model to drive card selection.  
  * Use LLMs to suggest candidate decks and add them to the training pool.
  * Train an auxiliary model that predicts win/loss given full deck lists, run it alongside RL training.  
  * Train a model using external data (e.g. from [limitless](https://play.limitlesstcg.com/decks)) to discriminate between human-created decks versus synthetic or randomized decks (similar philosophy to [GANs](https://en.wikipedia.org/wiki/Generative_adversarial_network)).
