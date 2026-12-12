# Learning to Play Pokemon TCG like a Human with Action Abstraction

James Cox & Henry Chao

- Leaderboard placement in this archive: **16** (James Cox & Henry Chao)
- Article authors: James Cox, Henry Chao
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788899222020
- Kaggle write-up license: MIT

---

# Overview

- We determine every possible attack, target, supporter combination (a candidate) in a position and execute the chosen candidate with a rules-based bot.

- We used Monte Carlo rollouts to estimate the winrates of candidates against heuristic training opponents.

- We fit an XGBoost model on those winrate labels to score the candidates at runtime, playing the top-scored.

# Introduction

How hard is the Pokemon TCG to play well? From a computational perspective, Pokemon contains three of the biggest challenges of game AI at once: a large action space, inherent randomness and imperfect information.

We are competitive Pokemon players who have both finished fourth at the World Championships, and to us the action space does not appear large. The best players consider attacks, not actions. Once an attack is chosen, most actions follow automatically.

Our primary hypothesis was that we can shrink options through **action abstraction**: grouping sets of actions that lead to similar outcomes and choosing between groups rather than the actions themselves.

In poker, a superhuman bot does not decide between thousands of possible bet sizes. Clusters of bet sizes do approximately the same thing, so the bot chooses between a few representative options.

We claim that similarly in Pokemon, a set of actions that result in using the same attack, into the same target, with the same supporter leads to near-equivalent outcomes. Where they differ, we argue the loss is smaller than the cost of considering every action.

With an average of six decisions per game, we can afford to evaluate each option by simulating the rest of the game many times, observing the winrate, and training a model on those results to make choices in game. These simulations are how we manage the other challenges, imperfect information and randomness. We discuss these in training.

# Raging Bolt

We chose Raging Bolt as our deck archetype for three reasons.

First, action abstraction is most useful in a deck with many attackers. Raging Bolt has seven main attackers, more than any top deck.

Second, our bot's intended architecture requires that our attack is known near the start of each turn. Cards that shuffle your hand into your deck, e.g. Lillie's Determination and Unfair Stamp, force you to make commitments before knowing your total attacking options. Raging Bolt is one of the few decks that lose little from not including these cards.

Finally, our attack detection system is deck specific and had to be built early, which meant we needed to commit to one archetype before the final meta was known. Raging Bolt is competitive against most decks, due to its large range of strong attackers, excellent for an uncertain meta.

**Final Submission Deck List**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2F2658fcaa25aab39f8ae6c1c824e43241%2FDecklist.png?generation=1789320180764856&alt=media" width="700">

To replace Unfair Stamp's disruption, we included two copies of Xerosic's Machinations. Xerosic is uncommon in Raging Bolt decklists. We use it here because it's valuable in our two worst matchups, Alakazam and Crustle. Xerosic also creates unique situations we expect other bots are unlikely to have seen. For example, the bot could run the opponent out of energy with Xerosic, then use Wellspring Ogerpon's Sob to trap a Pokemon with a high attack cost. This is a strategy our bot learned.

Other decklist choices were made to simplify and expand attack possibilities:

| Card                        | Our Count | Standard | Reason                                                                     |
|-----------------------------|-----------|----------|----------------------------------------------------------------------------|
| Glass trumpet               | 2         | 1        | Putting energy into play increases attack options                          |
| Grass energy                | 9         | 7        | Increases Teal Dance draws and probability of attaching each turn          |
| Ciphermaniac's Codebreaking | 0         | 1        | Ordering around Ciphermaniac's Codebreaking is complicated and situational |

# Bot Structure

**Bot Pipeline**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2F1e135e41295bbe437550d144d5e94246%2FPipeline_4.png?generation=1789332288763466&alt=media" width="700">

**Attack determination**

This part of the bot determines which attacks/supporter/target combinations are possible given a board state and the current cards in hand. Each combination becomes a candidate.

**Gameplay bot**

The gameplay bot is rules-based and handles everything outside the model choice. It plays the turn up to the freeze (the point where all initial draws are completed and a candidate is chosen), executes the attack plan and sets up for future turns.

**Gameplay Bot Structure**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2Fd3e384500ba08b0e5b9def7d3102bdce%2FGameplay_bot4.png?generation=1789320209845573&alt=media" width="700">

# Attack Model

**The Candidate Space**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2Fdef24933f6045c0ac4cef3f954d13950%2FCandidates1_2.png?generation=1789320231094855&alt=media" width="700">

**How One Candidate is Built**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2Faf7bac52ab12561a636c85f32defd228%2FCandidates2_2.png?generation=1789320241883095&alt=media" width="700">

We excluded three attacks: Latias's Eon Blade and Meowth's Tuck Tail, which we decided are too rarely useful to be worth managing, and Raging Bolt's Burst Roar, whose cost of discarding the hand is challenging to represent in features.

# Training

From each freeze state we simulate (rollout) the rest of the game many times for each candidate, recording the winrate, with both sides played by fixed policies. Everything the bot does not see, including the opponent's hand, their deck order, their prizes, and its own deck order, is randomised in each rollout. Even when the opponent's hand or prizes can be inferred from play, we sample uniformly.

Averaging over those games handles randomness; the belief state handles imperfect information, since rollouts represent different possibilities for hidden information.

Initially, even attack, target and supporter choices were determined by a rules-based ranker, the heuristic. This heuristic reached the top of the ladder early in the competition and is the baseline for following charts.

The opponents were represented by heuristic bots across seven decks. We began acquiring public opponent bots but found building our own more effective, as we could tune them to play well against Raging Bolt.

| Archetype  | Bot-Type  |
|------------|-----------|
| Grimmsnarl | Hand-made |
| Alakazam   | Hand-made |
| Crustle    | Hand-made |
| Lucario    | Public    |
| Dragapult  | Public    |
| Garchomp   | Public    |
| Archaludon | Public    |

We used a pruning algorithm that kept rolling out candidates close to the best, while ones out of contention were dropped early, since the ranker benefits more from accurate winrates on decisions where the choice is close.

**Real Training Example Against Alakazam**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2Faba52b534cae86c12d3393e033d297ec%2FBoard1_2.png?generation=1789320253562377&alt=media" width="750">

**Real Training Example Against Grimmsnarl**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2F623a1d4e26a6c60b17ea833f00f29c08%2FBoard2_2.png?generation=1789320262853408&alt=media" width="750">

**Total Training Data**

| Stat       | Count      |
|------------|------------|
| Games      | 5,521      |
| States     | 33,183     |
| Candidates | 711,316    |
| Rollouts   | 22,245,313 |

# Model

We fit an XGBoost model on the winrate labels to score each candidate and rank them at freeze. The score of a candidate is relative within a position, not an absolute win probability. We gave the model each position's average winrate as an offset, so it only learns the differences. Each label was weighted by its number of rollouts.

A tree-based model on hand-built features was chosen because it's appropriate for our 700,000 candidate rows, and because it lets us check feature importance in general and on board states.

Board-state features only act through interactions with candidate features, so the top 10 are exclusively candidate features.

**Top 10 Features Ranked By Mean Absolute SHAP Value**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2F6fcc5da8b92a650c41ea15445866d810%2Fshap_chart.png?generation=1789320294821100&alt=media" width="650">

*Note: Opponent "Attackers" and "Key Support" are curated lists per opponent deck, of its damage dealers (e.g. Dragapult ex) and the support Pokemon most relevant against us (e.g. Froslass). Whether a target is trappable by Sob or whether the opponent has plausible lethal are rules-based judgements about the board a candidate produces. This uses the model of our best-performing submission (as do all other tests): we submitted two slightly different models.*

We had 227 active features. The top ten split between offence (prizes, KOs) and defence (opponent has plausible lethal, attacker KO would lose the game); the model learned to weigh both, without being told to.

Interaction features worked well. "Non-attacker left active: retreat cost - energy" combines four features to represent how stranded our opponent's end-turn active is. It ranks sixth.

Testing the success of the features, we compare our model to full runtime search (picking the highest winrate candidate from rollouts). The model maintains roughly 80% of the gain.

**Model vs Runtime Search - Gain Over Heuristic**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2F169af3b2b82dd6bc6d2fbf4c7ed705fa%2FBar1-3.png?generation=1789320324477831&alt=media" width="750">

*Note: % kept = (full model - heuristic) / (runtime search - heuristic). 1,000 games per matchup for runtime search. 2,500 for the heuristic and full model.*

Across the five matchups above, the model improves on the heuristic by an average of 19.5pp.

# Iterative Improvement

The ranker was refit six times during training, each time making it the rollout policy for following training games, such that later labels were created with the most up-to-date version of the ranker. The final model used all six iterations.

# Generalisation

The core challenge of this structure was that we had to generalise to matchups outside training, and policies unlike our heuristic bots. We represented 21 decks in features. Against these (94.6% of ladder games) the model ranks candidates, otherwise the heuristic does.

We used features defined the same way for every deck. Modelling the attackers of each deck is simple. In other cases we had to represent specific interactions. Key support KOs was a list containing only Froslass, and the bot learned that knocking it out was important. We added Thwackey as key support for Festival Lead on the judgement that it has the same role there. After adding this we saw the bot targeting Thwackey more with no retraining.

Due to the importance of generalisation, key decisions used Leave One Deck Out (LODO) tests, holding out one deck and its bot from training, then measuring performance against that bot. XGBoost parameters and features were decided using LODO. It's also our main test of over-reliance on training matchups.

**LODO Test - Gain Over Heuristic**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2Fe5b318e3a09e0d417e45658acbf05874%2FBar2-3.png?generation=1789320336430701&alt=media" width="750">

*Note: % kept = (held out model - heuristic) / (full model - heuristic), 2500 games of each test.*

Approximately 50% of the model benefit over the heuristic is maintained when a deck is left out. Lucario maintained the least in LODO, likely since the heuristic was already strong in the matchup.

Our strongest test of generalisability comes from matchup winrates on the competition ladder. We use Raging Bolt's winrates in human tournaments as comparison.

**Bot Ladder winrate vs Raging Bolt's human tournament winrate, by matchup**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2F0f06904f1193f1a312891ddf4ba154f2%2FDumbell1-3.png?generation=1789320351431720&alt=media" width="750">

*Note: Games against submissions with \>1050 Elo (top 92 submissions). Human winrates from major tournaments in the format (LimitlessTCG Labs). All matchups with n \> 10. \* = not in training*

Considering matchups represented in training, the bot exceeded the human winrate in the Alakazam and Crustle matchups, as expected due to the Xerosic tech. Dragapult, however, is below the comparison. Dragapult was represented poorly in training: we won almost 40pp more against it locally than in the competition. In replay review, the bot played Xerosic against Dragapult more than we would have, which we consider overfitting to the local bot.

The model also overfit to a bug in the Alakazam bot. Two weeks before the deadline we observed the model using Sob targeting Kadabra, a sensible play only if the opponent cannot evolve. We realised the local Alakazam bot had a bug where it would not evolve Kadabra if it had a powered-up Alakazam on the bench. We fixed the bug, discarded all existing Alakazam data, and the behaviour disappeared.

Of the unseen matchups, the bot exceeded the comparison winrate in the two with large samples, winning 66.3% against Slowking and 51% against Meganium. These matchups are usually even to negative, and we did not prepare for them in training or decklist. The Lopunny matchup was below the comparison, but not significantly. Together with LODO, this is our evidence the bot performed well against matchups it was not trained against.

# Result

We finished 16th at the final snapshot, with roughly the 10th-12th best average across the evaluation period.

**Ranking Window, Final 9 Days**

| Rank of Average | Team                       | Average Rank | Final Snapshot |
|-----------------|----------------------------|--------------|----------------|
| 1               | Luca                       | 1.02         | 1              |
| 2-7             | …                          |              |                |
| 8               | Azat Akhtyamov             | 8.08         | 10             |
| 9               | Majkel1337                 | 12.43        | 12             |
| 10              | @kdcyberdude               | 12.44        | 19             |
| **11**          | **James Cox & Henry Chao** | **13.19**    | **16**         |
| 12              | やる気元気ミワハルキ       | 14.01        | 8              |
| 13              | e-toppo + kurupical        | 14.21        | 11             |
| 14              | LiamK                      | 14.39        | 13             |
| 15+             | …                          |              |                |

*Note: 9 days was our longest window with complete data. For all day windows 2-9 we were between 10th and 12th in ranked average.*

# Limitations & Future Improvements

Our biggest limitation is our weak opponent representation. We only trained against seven decks with fixed policies. Better opponents and more decks, including others' bots from this competition, would materially improve performance.

The future turn setup system was rules-based, and while the rules were sophisticated, rollouts could improve this structure. We attempted to roll out small decisions, such as Cyrano and Ultra Ball, but saw optimistic gains lower than 1pp.

The eventual goal for this structure is to run search at runtime. Due to the competition constraints (the compute allocation at runtime and our limited time to represent our opponents), we could not do it. The average improvement from our full model to runtime search was 4.2pp against known opponents. Against Crustle, our worst matchup and the one with real headroom, search gained 9.8pp. Starting from LODO models, search gained 14.7pp on average.

**LODO, Full Model and Runtime Search Winrates**

<img src="https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F32580912%2Fa95e7971c41d2ceaa5d8b792eeb651e9%2FDumbell2-3.png?generation=1789320367662073&alt=media" width="750">

# Conclusion

We hypothesised that action abstraction would be a good method to reduce game actions, and that a model making only those decisions could play well. It did: choosing only attack, target, and supporter, the ranker beat the heuristic by an average of 19.5 percentage points across matchups. That gain was not matchup specific: it maintained roughly half when each deck was removed from training and in the competition remained competitive on matchups it had never seen.

To a computer, Pokemon is one of the hardest games there is. To a player, it can be as simple as three decisions a turn. Our model trained on 33,000 of those decisions held its own against bots trained on billions.

# References:

[LimitlessTCG data](https://labs.limitlesstcg.com/decks/raging-bolt-ogerpon?tournaments=68%2C67%2C66%2C65%2C64%2C63%2C62)
