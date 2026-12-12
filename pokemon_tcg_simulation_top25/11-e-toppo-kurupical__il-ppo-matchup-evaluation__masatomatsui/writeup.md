# Betting on Decks We Could Measure

The metagame kept moving: measuring locally to choose before the leaderboard could tell us

- Leaderboard placement in this archive: **11** (e-toppo + kurupical)
- Article authors: kurupical, e-toppo
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787475504077
- Kaggle write-up license: MIT

---

## Executive Summary

Bronzong accounted for less than 0.1% of deck usage in the [Daily Top Episodes Datasets](https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-index) and remained at a leaderboard (LB) rating of 700–900 one day after submission. We nevertheless selected this deck, built for the anticipated evolution-heavy metagame, based on pre-deadline local evaluation. It reached a rating of 1194.8, taking our team to 11th among 6,807 teams.

Our infrastructure enabled candidate comparison as the metagame changed, without waiting for LB ratings to stabilize. Imitation learning (IL) using public match data produced diverse evaluation opponents, while shared training infrastructure supported reinforcement learning (RL) for submission candidates. We ran submission ZIPs directly against those opponents and weighted the measured matchup win rates by opponent frequencies estimated from top teams’ decklists.

We selected generalist Slowking and counter-meta Bronzong. Slowking reached 1166.0, which would have placed a separate team roughly 17th; both decks exceeded the gold-medal threshold. Win-rate and metagame estimates remained imperfect, but local evaluation supported selecting a candidate whose strength was not yet apparent on the LB.

## 1. A Moving Metagame

Public match replays let anyone analyze the metagame. Successful decks attracted countermeasures, and archetypes including Mega Lucario, Alakazam, and Grimmsnarl rose and fell over two months (Figure 1). Near the end, Dragapult resurged to 28%, Hydrapple ex became the third-largest archetype at 15%, and Slowking surged to 11% on the final day.

Winning after the deadline required selecting decks and agents for the latest metagame. LB feedback was too slow: the metagame changed before ratings stabilized, and we could not wait near the deadline. We therefore first built a local candidate-evaluation environment.

![Figure 1](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/02-Figure-1.svg)
*Figure 1: Daily deck shares in Daily Top Episodes, June 16–August 16, 2026, smoothed with a centered 3-day moving average. Shared scale; orange: submissions. Slowking’s final-day 11% is unsmoothed.*

## 2. Building a Virtual Evaluation Environment

The virtual evaluation environment combined agents representing the competitive field with a program playing against them under submission conditions.

We assembled opponents covering major real-world decks down to Tier 3, plus competition-specific strategies. Conventional decks built around evolution, Energy supply, and attacks connect actions directly to damage, Knock Outs, and Prize cards, simplifying RL. Preparing Energy in the discard pile or restricting opponents' actions delays rewards, making effective sequences harder to discover through exploration. To build diverse opponents quickly, we used IL on approximately 20,000 Daily Top Episodes matches, then four to eight hours of RL per deck.

We generally ran submission ZIPs directly against evaluation agents, eliminating implementation differences between evaluation and submission. Fixed engine seeds made match conditions reproducible; parallel execution accelerated hundreds of games across candidate-opponent combinations.

Shared training infrastructure for evaluation and submission agents was key. When the metagame changed, we could repeat IL on new replays and update evaluation agents and training opponents together (Figure 2).

![Figure 2](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/03-Figure-2.svg)
*Figure 2: Shared IL, separate RL, evaluation of unmodified submissions, and selection by metagame-weighted win rate.*

## 3. Metagame-Weighted Evaluation

We evaluated candidates in two stages. First, we measured matchup win rates over 200 games per seat, candidate, and opponent, using fixed seeds. Seats were evaluated separately because win rates differ structurally. Next, we estimated the post-deadline metagame from the top 100 LB teams' late decklists, weighting matchup results by opponent frequencies to calculate expected win rates (Figure 3).

![Figure 3](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/04-Figure-3.svg)
*Figure 3: Raw matchup win rates; 200 games per seat. Metagame weights renormalized over displayed opponents.*

Figure 3 uses raw measurements. Conservatively adjusting win rates downward against clearly underperforming evaluation opponents also left candidate rankings unchanged. We updated expected win rates on the penultimate day and selected the top two.

We trained and evaluated popular decks identically. Metagame-weighted expected win rates were 77.8% for Slowking and 68.7% for Bronzong, exceeding Dragapult's 58.0% and all remaining candidates. Increasing the share of each candidate's worst matchup alone by 20 percentage points did not reverse this ranking. We underestimated Slowking's share most, by 8.9 percentage points.

Bronzong sometimes lost unfavorable matchups common at lower ratings and remained at 700–900 one day after submission. Nevertheless, matchup evaluation indicated strength against the anticipated post-deadline metagame, supporting its selection despite a low LB rating and no track record at the top.

### 3.1 Comparing Predictions with Actual Matches

We checked our estimates against post-deadline matches (Table 1). Our largest metagame errors were underestimating Slowking at 8.1% versus 17.0% observed and overestimating Grimmsnarl at 12.7% versus 3.0% observed. Both submitted agents maintained high ratings, skewing matchups toward top teams and contributing to fewer Grimmsnarl and more Dragapult encounters than estimated.

![Table 1](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/05-Table-1.svg)
*Table 1: Estimates versus observations; n denotes observed games.*

Predicted and observed win-rate tendencies often agreed. However, Slowking won 51.6% against Alakazam, versus an estimated 85.5%. Our evaluation Alakazam had neither trained against Slowking nor learned counterplay using Shaymin, so we regarded 85.5% as an optimistic estimate. Slowking won 33% against Alakazam rated at least 1100 and 71% below that level. Of 64 higher-rated matches, 58 were concentrated in three submissions. This bias toward opponents using Shaymin effectively depressed the overall win rate.

In reviewed logs, Bronzong counterplay was not prominent; many matchup results were close to estimates. Hydrapple was an exception (62.3% vs. 32.7%), which we mainly attributed to our weak evaluation Hydrapple. The Hydrapple deck does not depend entirely on evolution: its Basic Pokémon Ogerpon also attacks. We had therefore already judged this matchup unfavorable for Bronzong. Knowing our evaluation Hydrapple was weak, we confirmed that conservative correction preserved the ranking (Section 3). Bronzong’s rating rose gradually as predicted at selection time (Figure 4).

![Figure 4](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/06-Figure-4.svg)
*Figure 4: Post-deadline rating trajectories.*

Initially, Slowking had few users, so we expected little impact from mirrors or countermeasures. Its surge immediately before the deadline invalidated that assumption (Figure 1). Conservatively revising estimates for more mirrors and counterplay-induced losses still left its ranking unchanged, so we retained it.

## 4. Agent Design and Training

We tokenized board states and legal actions because card and legal-move counts vary by position. Board inputs included observable cards, game state, public information history, and known deck-top cards. Legal actions encoded action type, card, target, and effect.

Shared early layers learned common card–board relationships; later layers split into deck-specialist and generalist routes to learn deck-specific decisions. Cross-attention retrieved information using action queries and board keys and values. A Policy MLP scored each candidate, and a Value MLP predicted expected return (Figure 5a). See attachments for details.

Multiple selections were autoregressive, conditioned on earlier picks. Candidate features and base scores were reused, adding only corrections from selection history. This avoided enumerating all combinations or rerunning the entire Transformer (Figure 5b). At inference, we summed probabilities of candidates judged equivalent before choosing the most probable action.

![Figure 5](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/07-Figure-5.svg)
*Figure 5: (a) Shared and deck-specialist architecture; (b) autoregressive selection with reused candidate features.*

We selected an approximately 12M-parameter Transformer to balance evaluation win rate and inference speed.

Training began with BC on the Section 2 data for basic play, followed by PPO self-play to specialize each candidate. Opponents were sampled uniformly across K-means decklist clusters. Later, we added past models and strong team-developed agents to prevent opponent-specific overfitting.

Slowking trained for approximately 100 million games; Bronzong for approximately four million. Selected late, Bronzong had less training time but inherited shared card and board representations instead of learning from scratch. It nevertheless won more often than it lost against high-rated opponents (Section 3.1).

We added targeted tactical search to compensate for situational or lengthy action sequences that were difficult to learn within the available training time. Slowking searched same-turn routes to Kyurem’s own Trifrost when the opponent’s discard contained Colress’s Tenacity. Bronzong considered a rule-based Evolution Jammer route only on turn one going second. Search replaced policy choices only when the learned value favored the alternative; otherwise, the policy remained in control.

## 5. Submitted Decks: Generalist and Counter-Meta

We submitted two contrasting decks.

![Table 2](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/08-Table-2.svg)
*Table 2: Submitted decks’ roles and metagame-weighted expected win rates.*

No deck is universally favored, so we prioritized metagame-weighted expected win rate over avoiding unfavorable matchups. Submitting the top-ranked deck twice risks both slots if metagame estimates are wrong; different roles diversify that risk. Figure 6 and attached CSVs show 60-card decklists.

![Figure 6](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/09-Figure-6.jpg)
*Figure 6: Final 60-card decklists: Slowking (left), Bronzong (right).*

### Slowking: Generalist

Seek Inspiration discards the deck's top card and uses one of its attacks. Changing that card enables a toolbox of situational attacks. The main attack, Kyurem's Trifrost, deals 110 damage to three opposing Pokémon.

The basic win condition is early Trifrost to knock out multiple unevolved Benched Pokémon. Most top decks relied on evolution, allowing us to take Prize cards before they evolved while disrupting their setup.

Depending on the opposing board, we selected Kyurem for multiple targets, Conkeldurr for heavy damage to one target, and Annihilape's attack against high-HP opponents. Ciphermaniac’s Codebreaking and Academy at Night manipulated the deck top, while Wondrous Patch and Smoochum supplied Slowking with Energy. Our ACE SPEC, Secret Box, improved this combination's consistency.

We considered but excluded Shaymin counters Spectrier and Cofagrigus. Even our high-end estimate of Shaymin usage was 15%; we judged counter cards would not improve overall win rate.

### Bronzong: Counter-Meta

Bronzong was designed as a counter-meta deck for an evolution-heavy field. Evolution Jammer denied evolution early, disrupting evolution decks' game plans.

Much of the deck comprised search and other cards improving Evolution Jammer's setup rate. We targeted setup before opposing evolution: turn two going first or turn one going second. Salvatore enabled the latter (Table 3). We included Munkidori, Froslass, and Darkness Energy to keep fighting after establishing the lock or when setup failed. Hero’s Cape was our ACE SPEC, making the evolution lock harder to break. We considered Moltres against Hydrapple but excluded it based on overall win rate.

We tested dependence on the lock by measuring setup rates and conditional win rates against major evolution decks over 200 games per seat (Table 3). Without early setup, the deck still won approximately 35%.

![Table 3](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/10-Table-3.svg)
*Table 3: Evolution Jammer setup and conditional win rates; 200 games per seat. Setup: turn 1 going second, turn 2 going first. Non-setup results combine seats.*

We deliberately included a secondary plan for matchups where Evolution Jammer was ineffective or setup failed. Froslass's Freezing Shroud accumulated damage counters on Pokémon with Abilities, while Munkidori moved damage counters and inflicted Confusion with Mind Bend. The deck retained a 15–20% win rate against Basic Box, where Evolution Jammer provided little value, showing that the deck still had a secondary, albeit unfavorable, route to victory.

We examined dependence on opponents' unfamiliarity with Bronzong counterplay. Bronzong accounted for less than 0.1% of matches throughout the competition (Figure 1). Opponents had therefore likely not learned Evolution Jammer counterplay. However, we did not assume every team would fail to respond. We selected Bronzong after confirming that it remained competitive even under conservative assumptions where appropriate responses reduced its favorable Dragapult and Slowking matchups to even ones.

## 6. Challenges

- On the model side, equivalent actions were not always grouped correctly. Our code summed equivalent candidates’ probabilities but placed identical Abilities on same-species Pokémon with different HP in separate groups. In one game, three candidates for the same Ability together outweighed an attack, yet the attack was selected. After correction, the Ability was selected.

- IL depends on past metagames. Replay-trained evaluation agents cannot reflect strategies emerging immediately before the deadline. Including real-world decks through Tier 3 mitigated this bias.

- Evaluation agents were not equally strong. They did not reflect other teams' execution quality, including counter-card use, so we emphasized relative matchup comparisons over absolute values (Section 3.1). Mirrors leave only execution differences, preventing advance estimates of win rates if our decks became widespread.

- Metagame estimates can be wrong. A point estimate based on the top 100 teams' late submissions and preceding trends cannot fully capture last-minute surges (Section 3.1).

## 7. Conclusion

In a moving metagame, a reliable evaluation environment should precede agent improvement. IL both initialized policies and built evaluation opponents. With little time before the deadline, the LB alone could not provide accurate evaluation quickly enough. Local metagame-weighted evaluation supported our final decision.
