# Chaos Rising Tides

Reinforcement learning in a battle league where every retrained deck raises the bar for the rest

- Leaderboard placement in this archive: **23** (Oshbocker)
- Article authors: Oshbocker
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/chaos-rising-tides
- Kaggle write-up license: MIT

---

# Inspiration
As a child I became infatuated with the Pokémon Nintendo Game Boy game. Thirty years later my four- and seven-year-old sons brought Pokémon back into my life through the playing cards (PTCG) (Fig. I1). They inspired me to compete. I became completely obsessed, thinking about the competition as I fell asleep, as I woke up. Making sure my agents were still training on family vacation. I've remained obsessed, thinking of ways to improve the agents long after the submission window closed. Below I document my strategy for building a deck-agnostic deep reinforcement learning system that trained multiple agents to gold-level performance. With a few small tweaks and compute scaling this recipe will produce a contender to win the PTCG AI Battle. I collaborated with a coding agent. We ran hundreds of experiments but we've kept the scope of this document narrow. Thank you to The Pokémon Company, HEROZ, the Matsuo Institute, and Kaggle for organizing this competition.

# The model - architecture, reinforcement learning, and the league recipe

## 1. One network, any deck

While I was familiar with Pokémon I had little experience playing PTCG. I would be learning the game alongside my agents (and by playing with my seven-year-old). The game is imperfect information, so we encode every public fact.

**Tokens.** We built a policy that reads the engine's raw observation as a **set of tokens** and lets RL discover the game (Fig. M1). Every object on the board - our Active and Bench, the opponent's, each card in our hand, the stadium - becomes an *entity token*: a learned embedding of its card ID (1,268-card vocabulary) plus role, HP, energy, tools and status features. One *global token* carries the scalars (turn, prizes, hand/deck counts, known deck top) and a history block (discard bags, opponent cards seen, the last 16 events) [3]. A typical decision ranges from 12 to 23 entity tokens.

**The action space is the engine's option list.** Every decision offers a list of *legal* options (median 5, up to 43). We emit one *candidate token* per option, its type, the card or attack it references (1,557-attack vocabulary), its engine rank, and the embedding of the entity it acts on. A **pointer head** scores candidates by dot product with a query built from the board and the decision context [2]. The same head handles all 49 decision contexts, from "choose an attack" to "discard k of N". Multi-pick decisions are answered autoregressively with a learned STOP token. A value head predicts ±1 terminal outcome as reward. This architecture enabled diverse play that could optimize an [Alakazam deck](https://youtu.be/vkWxaCbbHts), a [Hydrapple deck](https://youtu.be/C-L7GrtPMuM), or anything else we threw at it.

**Transformer architecture base** [1] (8 pre-norm layers, 8 heads, d = 384; 17.4 M parameters) lets every candidate attend to every board object and every rival candidate. A card and an option are learned vectors, and the strategy is the learned attention between them.

**Cold-start prior for unseen cards.** A frozen 69-feature card table (type, HP, stage, rule-box flags, weakness/resistance, retreat) augments the deck embedding, so a card the net never trained on inherits a sensible representation. Throughout development we added features to our net and therefore built mechanisms to facilitate feature modification [9].

**Cheap to run.** Greedy argmax, no search [10] - our search probes bought no headroom [11, 12]: 41 ms per decision on CPU, a median 14 s of budget per game, faster than many high-scoring competitors (Fig. M7).

## 2. The reinforcement-learning setup

**Imitation start, league-play finish.** We distilled Kaggle's top episode replay corpus into ~59 M `(observation, legal options, choice)` decisions and behaviour-cloned (BC) the net under the pointer likelihood, demonstrably increasing performance over random initialization.

**Proximal Policy Optimization (PPO).** Clipped PPO [4] with GAE [5] (γ = 0.997, λ = 0.95), value clipping, gradient-norm 0.5, learning rate decay 4e-5 -> 1e-5. Two guards help a run survive unattended: a **ratcheting entropy controller** and a **per-minibatch Kullback-Leibler divergence (KL) circuit breaker**. Over the final submission pair's ~1.1-1.2 M games, entropy *rises*, approx-KL falls, and value loss decreases monotonically. Reward is terminal (win/loss/draw). The league is re-balanced and new entrants accepted at 1,000-iteration boundaries.

## 3. The training recipe: a diverse league with prioritised fictitious self-play (PFSP)

In pure mirror self-play entropy collapses. Our recipe is a **league** in the AlphaStar lineage [7, 8, 15], engineered for an intransitive game with a partially observable state where the opponent's *deck* is the hidden variable.

1. **One frozen checkpoint per unique deck.** The league registry holds our strongest pilot of every deck - 50 seats in the end.
2. **PFSP re-weights every iteration** [7]. Each seat's weight is multiplied by 4p(1-p), p = trainee's smoothed win rate (Fig. M3c), to up-weight contested matchups and down-weight mastered / hopeless ones. A 0.75 floor ensures no archetype is dropped entirely to avoid catastrophic forgetting. Fig. M3a shows the allocation for the Hydrapple submission.
3. **Diversity anchors.** The behaviour-cloned generalist sits in the league piloting a random deck from a 61-deck zoo. A cohort of **exploiters** (nets trained solely to beat the six final deck candidates) was seated for the last two phases so the finalists train against discovered holes.
4. **The rising tide.** Every round retrains actively explored archetypes; a promotion gate (weighted win rate vs the pool) decides which checkpoint keeps the seat. The survivors become the next round's opponents. Seven rounds, 166 runs, more than ten million games, over a billion decisions, one recipe.

### How different archetypes learn

The learning curves reflect the properties of **deck mechanics** and the prevalence of the archetype in the BC corpus (Fig. M10).

**Some decks the prior plays well**. The Crustle deck learns quickly starting at 55 % win rate, highest cold-start of the cohort. It is at 90 % of its 63 % plateau within ~830 iterations: heavily represented in the corpus *and* a short-horizon plan (a defensive wall built on ex-immunity). There is little left to discover. Grimmsnarl, the most common archetype in the corpus, starts at 51 % and plateaus fastest (~600 iterations).

**Combo decks struggle at first, then climb. Reward shaping can accelerate learning dynamics.** Honchkrow opens at **16 %** - a cold-start in both senses: the deck never appeared in the corpus and its three-stage Team Rocket Supporter discard chain is unique among archetypes. With the generic reward it takes ~1,600 iterations to reach 90 % of its plateau. We tested reward shaping with Honchkrow [6] to encourage playing the Supporters necessary to amplify attacks. It measurably accelerated learning dynamics and increased win rates (Fig. M9a-b). We wanted to field the Honchkrow deck for its uniqueness in the meta but it was weak to the most common archetype in the field, Grimmsnarl, and therefore couldn't reach its potential in the First Round format (Fig. M9c).

The two shipped agents sit mid-pack on time-to-competence (~1,450-1,500 iterations) but reach the cohort's highest plateaus (Hydrapple 65 %, Alakazam 62 %).

## 4. Measuring Robustness

We built well-calibrated measurement instruments.

- **Disentangling league co-adaptation from measurement**. Fix an agent, vary only the opponent's *generation*: round 5 improved every seat by 4.9 pp and round 6 +4.4 pp.
- **Consistency on the ladder.** The final pair's win rates are 55.6 % and 56.7 % over 2,783 frozen-weight games; against the gold zone ~48 %, below rank 300 above 90 % - monotone in strength as a calibrated policy should be (Fig. R2). Bradley–Terry strength 1,155 ± 14 / 1,144 ± 15 [13, 14] (Fig. R4).

# The decks: two concepts, every card earns its slot

**Experimentation.** Our deck registry contained 122 unique decks with 60 different decks receiving RL training. The standard process seeded a deck from the replay corpus or from limitlesstcg.com. After training a deck to competence we ran our card forensics package to determine beneficial card swaps from observed play statistics. Building a good deck remains an art.

**Selection.** Our final two decks were chosen after a 28,350-game internal round-robin (Fig. M4). They were also complementary: Alakazam beats Hydrapple. Hydrapple covers Alakazam's Dragapult softness.

## Hydrapple ex - ramp one energy type; scale (Fig. D2)

The deck runs a single energy type (17 Grass). Every engine piece compounds: Ogerpon's ability accelerates energy and cards - the agent uses it 13.5x/game (Fig. R10). Meganium makes each attached Grass count double, and Forest of Vitality lets Grass evolve the turn it lands, which is why Hydrapple ex (a stage 2) is online by turn 4.9 and closes 52 % of wins with its energy-scaling attack (Fig. R3). Bug Catching Set and Ultra Ball dig for exactly these pieces (2.5 and 2.0 plays/game); the one-of Unfair Stamp is the ACE-SPEC comeback play, held until turn 7.8 on average.

### Sylveon Case Study
Hydrapple could have done better still: it struggled against a deck built around a non-ex Sylveon whose Safeguard ability is identical to Crustle's. The card was invisible to our agent, absent from both the league and the encoder (Fig. R7). Two fixes: (a) seat the deck in our league, and (b) an effect-text representation (damage-immunity-vs-ex, etc.) attached to every card, giving a trained agent a prior for unseen cards with known abilities. Post-deadline we tested both. The league seat is the fix, taking the standard agent from 6 % to 71 % against the Sylveon deck. The effect-text tokens steered behaviour as designed (fewer ex attacks into Sylveon) but only under identity-dropout, which cost win rate. The lesson: representation buys recognition; only training experience buys the response. Training for the Second Round should therefore expand the league cheaply to as many cards as possible.

### Emergent adaptation: playing the opponent's stadium
Festival Lead was a deck in our league, and the way Hydrapple beats it surprised us. Festival Lead plans around the **Festival Grounds** stadium. We expected Hydrapple to replace Festival Grounds with the **Forest of Vitality** stadium.

Instead across all 20 retrievable ladder games, the opponent's Festival Grounds was in play on 68 % of our turns. Our agent learned to use Dipplin's ability to attack twice (Fig. M11). This behavior was discovered through league-play alone.

## Alakazam - hand size is the damage (Fig. D1)

Powerful Hand does 20 damage per card in hand. 34 of 60 slots are a draw engine and the agent plays it that way: it holds 12.1 cards when ahead, closes 772 of 777 wins with Powerful Hand. Every draw piece sees heavy use - Dudunsparce's draw ability 3,200 uses, Poké Pad 2.3/game, Dawn and Hilda 1.5/game each, Telepath Psychic Energy attached 3.4x/game because it searches cards into hand (Fig. R10). The tech slots are deliberate and measurably situational: Enhanced Hammer (special-energy removal) appears in only 36 % of games, the matchups that need it. Battle Cage and Shaymin blank the bench damage/attacks that would otherwise pick off 50-HP Abra.

# Built to scale

Our current agents are well suited to the Second Round BO3 format. We also have documented paths to performance increases.

In the First Round we deployed our 17 M-parameter (`medium`) net as a *compute cost* decision. Transformer architectures are designed to scale. In experiments, our 34 M `large` net learns **more per iteration** than `medium`, ~9 pp higher overall win rate at every matched step (Fig. M6a-b). The Second Round compute allocation ($3,000) allows us to scale to larger networks to gain 9 pp of performance beyond gains from planned representation improvements.

Hydrapple finished #23, a gold seat. Both agents spent the majority of the evaluation phase at higher positions (Fig. R1). Throughout the competition, when we weren't holding back our best decks, we proved that our recipe consistently placed agents of different archetypes in the top 8 (Fig. R1). Our agents would be favored against many of the top-20 agents in a BO3 format (Fig. R5). We estimate our submissions would have an 8-10 % chance of winning the PTCG AI Battle outright, without the documented improvements (Fig. R9). With an enhanced card pool we are confident our approach can discover and master a novel deck. Thanks again for the opportunity to compete in this competition and we hope to see you in the Second Round.
