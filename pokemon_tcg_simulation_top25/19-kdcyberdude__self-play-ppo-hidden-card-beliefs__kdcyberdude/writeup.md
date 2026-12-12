# Policy × Deck: Engineering a Competitive Pokémon TCG Agent

Belief-aware policy training, structured game representations, and controlled evaluation of a competitive Pokémon TCG agent.

- Leaderboard placement in this archive: **19** (@kdcyberdude)
- Article authors: Karandeep Singh
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/building-a-competitive-pokemon-tcg-agent
- Kaggle write-up license: MIT

---

# In this report

[Agent](#agent) · [Deck](#deck) · [Competition](#competition) · [Consistency](#consistency) · [Robustness](#robustness) · [Conclusion](#conclusion)

<br>

<a name="agent"></a>

# Agent (Agent Design and Training)

We developed a Pokémon TCG agent that brings card mechanics, exact deck composition, and evolving beliefs about hidden opponent cards into a shared decision model. We trained the agent with self-play PPO, progressing from broad practice across decks to specialization on the submitted lists.

> We recommend reading the **[full write-up on our website](https://kdcyberdude.com/blogs/how-to-build-a-pokemon-tcg-agent/)**, where clearer figures and interactive charts make the results easier to follow. You can look more closely at the details, make your own comparisons, and draw your own conclusions.


<br>



Watch how the board, the agent’s own deck, and estimates of hidden cards feed into decisions and learning. This visual walkthrough explains how the components fit together and why we chose this design. **This architecture explanation is not repeated in the written report.**

<iframe width="100%" height="460" src="https://www.youtube.com/embed/n6Gj3twUR9c?rel=0" title="Policy × Deck architecture walkthrough" frameborder="0" allowfullscreen></iframe>


<br>

---

## How did training produce the two specialists?

We first trained a **generalist with PPO self-play** across **356 unique 60-card lists**, learning from game outcomes. Real decks supplied varied game plans; synthetic legal lists filled gaps in card coverage. This built a foundation in card interactions for both specialists.

<br>

Lucario and Dragapult then **continued from the generalist’s weights**. We gradually concentrated practice on each submitted list, while retaining other decks to keep opposing policies competent across matchups.

| Specialist | Specialist deck sampling percentage | Decision steps |
| --- | --- | ---: |
| Lucario Hariyama | 60% → 80% → **95%** | 1.662 billion |
| Dragapult Munkidori | 60% → **95%** | 804.5 million |


<br>
<br>

---

<a name="deck"></a>

# Deck

## Why did we choose Lucario and Dragapult?

After general training and fine-tuning, we tried training the deck and gameplay policy together for defensive Crustle archetype. This produced no usable result before the deadline, so we adopted a public Dragapult list. Meanwhile, we trained Lucario for longer to study performance scaling and convergence. Its stronger results made it our primary submission.

![Lucario and Dragapult submissions: specialist practice, ratings, game scores and training systems][submitted-agents]

<br>

## How do the two decks win?

### Lucario’s game plan

Lucario uses Lunatone–Solrock to draw cards and prepare Mega Lucario attackers. Premium Power Pro boosts damage to secure knockouts, while Hariyama offers a single-Prize alternative when the Prize trade favors it.

### Dragapult’s game plan

Dragapult uses Budew’s Item lock to buy time to evolve, while Drakloak helps find the needed cards. Dragapult then damages the Active Pokémon and spreads damage counters across the Bench, with Munkidori moving counters to help finish knockouts.

<br>

## How often are key cards available, and how were they used?

These hypergeometric probabilities count physical cards in the opening seven. Search options can overlap, and the resulting hand may still lack a playable setup.


![Opening-card access and observed play for Lucario and Dragapult][access]

**Hypergeometric distribution**
Draw seven cards from 60 without replacement. Each row is the chance of at least one listed card with k copies; Premium Power Pro requires at least two of four copies.

$$
\Pr(X \ge 1) = 1 - \frac{\binom{60-k}{7}}{\binom{60}{7}}
$$

$$
\Pr(\text{Premium} \ge 2) = 1 - \frac{\binom{56}{7} + 4\binom{56}{6}}{\binom{60}{7}}
$$

<em>k is the listed copy count; C(n, r) is a binomial coefficient. Raw hands exclude legal setup, mulligans, Prizes, search costs, evolution timing and shared search allocation.</em>

<br>

## Deck optimization with a frozen policy

Card counts must support a plan the policy can execute. We searched the Dragapult card pool while holding gameplay fixed, testing deck selection through outcomes.

<em>This later local experiment did not produce the competition submissions.</em>

### Search method

> Evolutionary search mutates and crosses over legal 60-card decks. A trainable surrogate predicts performance from game outcomes to prioritize simulations. A trained, frozen Dragapult policy plays both sides against 18 opponent decks. Final comparisons use fresh local games.

### Candidate cards

> **Archetype-guided, not blind.** 41 unique candidates: 40 from 56 known Dragapult-family lists, plus Grass Energy from the poor starting deck. Proposals used this run’s outcomes; the policy’s exact training list stayed hidden until selection was frozen.

### Fresh local evaluation

![Fresh local win rates for the initial deck, optimized deck and policy’s training list, with wins and game counts][deck-search-results]

<em>Source: fresh local games against the same frozen 18-deck panel, with 2,304 games per list.</em>

**Gain over the initial deck: +59.85 percentage points** (paired-block 90% interval +58.34 to +61.36).

**Gap to the policy’s training list: −5.16 points** (paired-block 90% interval −7.22 to −3.11). Its one-sided 95% lower bound misses the −5-point threshold. Intervals pair 128 schedule blocks across 18 opponents.

<br>

### Search progress

![Deck-search progress across 300 rounds, with the full search and a magnified view of later rounds][search-progress]

The search evaluated **15,997 distinct decks** across **300 rounds and 1,041,408 search games**. The best later search estimate was **65.83% in round 265**; a fresh held-out evaluation of that deck scored **58.20%**.

<br>

## Initial deck → optimized deck

[![All 41 candidate-card counts in the initial deck, optimized deck and policy’s training list, including zero counts][deck-counts]][deck-counts]



> **The policy should receive its exact 60-card deck as input.** This tells it which cards the current deck contains, so it need not rely on memorizing a training list to plan its play. This run used the legacy architecture without that input; whether adding it improves deck optimization remains untested.

<br>
<br>
---

<a name="competition"></a>

# Competition

## How did our submitted agents perform in the competition?

<br>

### Lucario’s position under different ranking methods (SR3 = Shared Rank 3 in our proposed grouping)

![Lucario’s official finish, mean and median ratings, and alternative ranking estimates][ranking-views]

<br>

## Why do we propose Shared Rank, and how does it compare with other ranking methods?

We propose **equal standing for teams in the same Shared Rank** among the top 23.


Shared ranks group **overlapping middle-50% rating ranges**. This brings rating level, variation and alternative ranking estimates into one comparison. Lucario belongs to **Shared Rank 3, containing 12 teams**.

<br>

### Scores across the top 23 teams

![Full comparison of all 23 teams, grouped by Shared Rank, with the alternative ranking methods][shared-ranks]


<br>
<br>

---

<a name="consistency"></a>

# Consistency

## How much did repeated match results vary?

**Both agents’ results varied by a similar amount.**
Dragapult won more often against this lineup. Its results fluctuated about as much as Lucario’s when we played fresh games.


<em>For each agent, we repeated the same 184-game match schedule 100 times. The decks and opponent agents stayed fixed; only shuffles and other chance events changed.</em>

![All 100 repeated-test results per agent, showing similar variation and different average win rates][repeatability]



<br>
<br>

---

<a name="robustness"></a>

# Robustness

## Which opposing deck types were hardest for Lucario?

Lucario’s game score exceeded 50% against **eight of eleven deck types**. **Slowking** was a concentrated weakness.

![Lucario’s game score against each opposing deck type in the selected top 23][matchup-spread]


<br>

## How often did Lucario beat Slowking?

Lucario won about **one in four games** against Slowking.

| Public comparison | Wins / games | Win rate |
| --- | ---: | ---: |
| Against Slowking / Kangaskhan | 66 / 258 | **25.58%** |
| Against all opponents | 700 / 1,222 | **57.28%** |

<br>

> <em>In the official final top 23, 4 teams used Slowking / Kangaskhan in their leading submission, including 2 in the top 10.</em>

<br>

## Can a strong overall score hide a weak matchup?

[![All four Lucario matchup loops and the Slowking weakness summary, with game scores and sample sizes][matchup-loops]][matchup-loops]


<br>

## How did turn order and starting hands affect results?

Both submitted agents won more often **going first** on Kaggle.

| Agent | Going first | Going second |
| --- | ---: | ---: |
| Lucario · 1,430 games | 62.10% | 53.32% |
| Dragapult · 1,402 games | 61.09% | 53.72% |

<br>


## Which opening cards were linked to wins on Kaggle?

These are the seven cards visible to the agent **before it chose its Active Pokémon**. Each row compares games with the named cards against games without that condition. We show four comparisons for each deck. Dragapult’s rows cover Budew alone, Bench setup, evolution support and Energy disruption.


### Lucario: won more often when its opening hand contained Fighting Energy or Fighting Gong.

**58.84% win rate** with at least one, versus **47.41%** with neither.

![Lucario opening-hand comparisons, with win rates and uncertainty ranges][lucario-openings]

<br>

### Dragapult: Budew with Bench and evolution support showed a larger, uncertain difference.

**67.59% win rate** with the full combination, versus **56.33%** without it. The adjusted advantage remained uncertain.

![Dragapult opening-hand comparisons, with corrected uncertainty ranges][dragapult-openings]


<em>Replays recorded early Itchy Pollen in **136/145 games** with that combination. These are observed choices, not evidence that the attack caused the wins.<em>


<br>
<br>

---

<a name="conclusion"></a>

# Conclusion

We built Lucario and Dragapult agents with structured card information, PPO self-play and deck specialization. The results highlight these lessons:

- **Overall performance can hide a difficult matchup.** Lucario won only about one in four public games against Slowking / Kangaskhan, the leading-submission archetype of 4 of the official top 23 teams. The cause of this weakness and an effective remedy remain untested.
- **Public results differed by starting conditions.** Both agents won more often going first on Kaggle. Lucario won 58.84% with opening Fighting Energy or Fighting Gong versus 47.41% with neither (+11.43 percentage points). Dragapult won 67.59% with opening Budew + Bench starter + evolution support versus 56.33% without the full combination (+11.26 points), though its adjusted association remained uncertain.
- **Optimize the deck and policy together.** Each submitted deck favored its own specialist. With a frozen policy, search improved a poor deck but fell short of the policy’s training list.


<br>
<br>

---

## Continue exploring

These results raise several deeper questions:

- Do specialists retain their advantage after modest deck edits?
- Did Lucario’s performance change during the competition?
- What did early Prize leads reveal beyond the overall results?

Explore these studies on the [interactive project page](https://kdcyberdude.com/blogs/how-to-build-a-pokemon-tcg-agent/).


<br>
<br>

---

### References

- [Kaelbling, Littman & Cassandra — Planning and Acting in Partially Observable Stochastic Domains (1998)](https://doi.org/10.1016/S0004-3702(98)00023-X)
- [Silver & Veness — Monte-Carlo Planning in Large POMDPs (2010)](https://proceedings.neurips.cc/paper_files/paper/2010/hash/edfbe1afcf9246bb0d40eb4d8027d90f-Abstract.html)
- [Brown et al. — Combining Deep Reinforcement Learning and Search for Imperfect-Information Games (2020)](https://proceedings.neurips.cc/paper/2020/hash/c61f571dbd2fb949d3fe5ae1608dd48b-Abstract.html)
- [García-Sánchez et al. — Automated Playtesting in Collectible Card Games Using Evolutionary Algorithms (2018)](https://doi.org/10.1016/j.knosys.2018.04.030)

[submitted-agents]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/02-submitted-agents.png?dataset_version_number=4&raw=true
[access]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/03-opening-access.png?dataset_version_number=4&raw=true
[deck-search-results]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/04-deck-search-results.png?dataset_version_number=4&raw=true
[search-progress]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/05-search-progress.png?dataset_version_number=4&raw=true
[deck-counts]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/06-deck-counts.png?dataset_version_number=6&raw=true
[ranking-views]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/07-ranking-views.png?dataset_version_number=4&raw=true
[shared-ranks]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/08-shared-ranks.png?dataset_version_number=4&raw=true
[repeatability]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/12-repeatability.png?dataset_version_number=5&raw=true
[matchup-spread]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/14-matchup-spread.png?dataset_version_number=4&raw=true
[matchup-loops]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/15-matchup-loops.png?dataset_version_number=7&raw=true
[lucario-openings]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/17-lucario-opening-hands.png?dataset_version_number=4&raw=true
[dragapult-openings]: https://www.kaggle.com/api/v1/datasets/download/kdcyberdude/ptcg-strategy-writeup-figures/18-dragapult-opening-hands.png?dataset_version_number=4&raw=true
