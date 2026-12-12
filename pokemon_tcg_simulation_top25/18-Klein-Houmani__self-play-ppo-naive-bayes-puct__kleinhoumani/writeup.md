# Self-Play Reinforcement Learning for the Pokémon TCG with PPO

18th place in the Simulation Category with a 1M-parameter transformer, end-of-turn search, and hand-written rules

- Leaderboard placement in this archive: **18** (Klein Houmani)
- Article authors: Klein Houmani
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789104797937
- Kaggle write-up license: MIT

---

# Summary
I trained a ~1-million parameter transformer from scratch with self-play PPO for the Simulation Category. A base model was first trained and then fine-tuned against 15 opponent deck archetypes. At runtime a naive Bayes classifier predicts the opponent's deck archetype from their revealed cards and swaps in the matching fine-tuned model. PUCT search is run until the end of the agent's own turn and a few hand-written rules mask actions to help avoid common mistakes found by human review. Both of my submissions used this approach. The first finished 18th in the Simulation Category with a Sylveon deck (score 1162.4) while the second scored 1039.1 with a Dragapult ex deck.

# Problem Overview
- **Hidden information.** The opponent's deck, hand and prizes are hidden, and so are our own prize cards until we search the deck or have seen enough cards to deduce our prizes.
- **Randomness.** The game contains random shuffles, draws, and coin flips.
- **A long, chained action space.** A turn is a sequence of many decisions that depend on each other and on their order.
- **Sparse reward over a long horizon.** The ultimate goal that matters is who wins/loses at the very end of the game.
- **An unknown opponent and shifting metagame.** The matchup has to be inferred from revealed cards, and the ladder meta changes over the course of the competition.

# Deck Choices
I have prior experience playing the Pokémon TCG competitively. That experience helped drive the deck choices and action rules described later.

**Dragapult ex:** Dragapult has been the best performing deck in recent official events. In the recent International and Regional events that had a very similar card pool, Dragapult variants made up over 40% of decks that progressed to Day 2 (see table below). This dominance made it a clear choice for me to pick for one of my submissions. 

The deck aims to set up and attack with Dragapult ex in most matchups. Chi-Yu was included to help with the Crustle matchup since it is unaffected by Crustle's ability and hits Crustle for weakness. Team Rocket's Watchtower and Xerosic's Machinations were included primarily for the Alakazam matchup. They help by blocking Dudunsparce's ability and lowering the opponent's hand size, reducing Alakazam's damage output.

![](graphics/01-strategy-Self-Play-Reinforcement-Learning-for-the-Pokémon-TCG-with-PPO/02-Inline-image.png)

*Figure 1. The Dragapult ex list as submitted.*


**Sylveon:** I wanted to train another model but on a deck that made fewer decisions per turn and had at least an even matchup against Dragapult, Alakazam, and Mega Lucario decks due to their popularity in the meta. When researching decks in recent events, I came across a Sylveon deck played by a previous World Champion at the recent NAIC event. The deck met all of the criteria I was looking for. I copied the decklist and changed out a few cards to better adapt it for the metagame in the simulation category.

The deck aims to attack and stall with Sylveon in matchups where the opponent relies on ex attackers. For matchups where they don't rely on ex Pokémon, Espeon ex is used instead. Jacinthe, Jumbo Ice Cream, and Hero's Cape are used to help stall and make our Pokémon difficult to knock out. Team Rocket's Articuno and Team Rocket's Kangaskhan ex are included for the Alakazam matchup. Articuno's ability prevents effects of attacks to Basic Team Rocket Pokémon, which includes the damage counters placed by Alakazam's attack.

Note: the game engine had a bug in the interaction between Chi-Yu's Ground Melter attack, Jamming Tower, and Hero's Cape. When Ground Melter discards the Jamming Tower, Hero's Cape should become active again before checking for the knock-out. However, the engine did not do this. This allows Chi-Yu to one-shot Sylveon with a Hero's Cape attached. This impacted several of the agent's matches.

![](graphics/01-strategy-Self-Play-Reinforcement-Learning-for-the-Pokémon-TCG-with-PPO/03-Inline-image.png)

*Figure 2. The Sylveon list as submitted.*

**Top decks from the 7 latest major events with a similar card pool:**
| Archetype | 1st | Top 8 | Day 2 |
|---|---|---|---|
| Dragapult | 3 (42.9%) | 31 (55.4%) | 1035 (40.1%) |
| Raging Bolt | 0 (0.0%) | 4 (7.1%) | 155 (6.5%) |
| Alakazam | 1 (14.3%) | 2 (3.6%) | 135 (5.0%) |
| Festival Lead | 0 (0.0%) | 0 (0.0%) | 107 (4.9%) |
| N's Zoroark | 0 (0.0%) | 0 (0.0%) | 123 (4.5%) |
| Rocket's Mewtwo | 0 (0.0%) | 2 (3.6%) | 91 (4.2%) |
| Mega Lopunny | 1 (14.3%) | 2 (3.6%) | 85 (3.6%) |
| Hydrapple | 1 (14.3%) | 1 (1.8%) | 92 (3.4%) |
| Mega Lucario | 0 (0.0%) | 1 (1.8%) | 77 (3.3%) |
| Cynthia's Garchomp | 0 (0.0%) | 1 (1.8%) | 71 (3.2%) |

*Results of the 7 most recent Regional and International Championships (masters division, April to June 2026, limitlesstcg.com).*

# Agent

![](graphics/01-strategy-Self-Play-Reinforcement-Learning-for-the-Pokémon-TCG-with-PPO/04-Inline-image.png)

*Figure 3. Overview of the agent's training and runtime decision pipelines.*


## Model Architecture
Every card in play or in hand becomes a 593-dimensional token consisting of a learned embedding of the card ID, a PCA-compressed Qwen3-8B embedding of the card text, and live state features such as HP, energy, and status. A 125-dimensional global vector carries prizes, hand sizes, turn, and stadium state, while each legal option becomes a 2048-dimensional row. A seen-card tracker uses the engine's card serials to determine which of our cards are in our prizes.

The network is a Set Transformer with width 128, 4 layers, and 8 heads, totaling 1,001,987 parameters. A pointer head scores each legal option, and a value head predicts win or loss. The trunk also carries 26 training-only auxiliary heads (knockout and prize timing, damage and counter placement, energy attachment needs, opponent hand and deck contents, which bench Pokémon get attacked or evolved, ability and attack use, stadium and lock states). In my ablations they were neutral to a slight gain, at most half a point of win rate in total.

## Training: PPO self-play from scratch
The base model was trained using PPO and GAE (gamma 1, lambda 0.95) with only a win/loss reward. Training was 512 games per iteration with 20% of games against frozen past versions and everything was in fp32. One player always plays our selected deck while the opponent draws uniformly over the 16 archetype pools and then uniformly over that pool's decklists pulled from ladder replays.

Training was evaluated with the raw policy and no search. Every 25 iterations the current model played 96 games, 16 each against the four official sample agents, a random agent, and a rule-based Alakazam agent I had built earlier. The reported win rate is the average across all 96 games.

The Dragapult base ran 1035 iterations (~530k games) on an RTX 4090 with 24 CPU cores, about 25 hours in total. Each iteration takes about 85 seconds, with the CPU workers generating 512 games while the GPU trains on the previous batch. The learning rate was flat at 2.5e-4 until iteration 700, by which point the model appeared to have mostly plateaued. I then annealed the learning rate to zero by iteration 1035, with the entropy bonus annealed alongside it, which was worth +5.0 points in evaluation win rate.

![](graphics/01-strategy-Self-Play-Reinforcement-Learning-for-the-Pokémon-TCG-with-PPO/05-Inline-image.png)

*Figure 4. Pooled probe win rate of the Dragapult base every 25 iterations. The shaded region is the learning-rate and entropy anneal from iteration 700.*


## Matchup Fine-tuning and Archetype Router
After training the base model, 15 opponent deck-archetype fine-tunes were trained for 400 iterations each. The learning rate was flat at 2.5e-4 for the first 320 iterations, then annealed linearly to 0 over the last 80, with the entropy bonus held at 0.002, the same value the base ended on.

At runtime a naive Bayes posterior is kept over every decklist in the archetype pools. Each time the opponent reveals a new card, it is updated. The base model plays until the top archetype passes a confidence of 0.8. Once passed, the matching fine-tune takes over until confidence drops below 0.7. The posterior keeps updating after a swap, so control can return to the base model or move to a different fine-tune if later reveals point to another archetype. In validation it made 0 false switches in 200 games and locked onto the right archetype for all 16 pools.

| Archetype | Minimum Required Cards | Unique Lists |
|---|---|---|
| Grimmsnarl | 3 Marnie's Impidimp, 2 Marnie's Grimmsnarl ex | 111 |
| Alakazam | 3 Abra, 3 Kadabra, 2 Alakazam | 228 |
| Lopunny | 2 Buneary, 2 Mega Lopunny ex, 2 Dunsparce, 2 Dudunsparce | 13 |
| Crustle | 2 Dwebble, 2 Crustle | 111 |
| Dragapult | 3 Dreepy, 2 Drakloak, 2 Dragapult ex | 84 |
| Festival Lead | 2 Grookey, 2 Thwackey, 3 Applin, 3 Dipplin | 50 |
| Team Rocket | 3 Team Rocket's Tarountula, 3 Team Rocket's Spidops | 58 |
| Cynthia's Garchomp | 3 Cynthia's Gible, 2 Cynthia's Gabite, 2 Cynthia's Garchomp ex | 32 |
| Lucario | 2 Riolu, 2 Mega Lucario ex | 56 |
| Meganium | 2 Meganium | 21 |
| Basic Box | 1 each of Mega Kangaskhan ex, Lillie's Clefairy ex, Wellspring Mask Ogerpon ex, Teal Mask Ogerpon ex, Latias ex | 6 |
| Slowking | 3 Slowpoke, 2 Slowking, 1 Kyurem | 7 |
| Starmie | 2 Staryu, 2 Mega Starmie ex | 51 |
| N's Zoroark | 3 N's Zorua, 3 N's Zoroark ex, 1 N's Zekrom | 11 |
| Archaludon | 3 Duraludon, 2 Archaludon ex | 92 |
| Miscellaneous | any list in no other archetype | 150 |



## Search
Every decision invokes a PUCT search over the game engine. At each tree node the search picks the option

$$a^* = \arg\max_a \left[ Q(s,a) + c_{\text{puct}}\, P(s,a)\, \frac{\sqrt{1 + N(s)}}{1 + N(s,a)} \right], \qquad c_{\text{puct}} = 1.5$$

where P(s, a) is the pointer head's prior over the legal options, N(s) and N(s, a) are visit counts, and Q(s, a) is the mean backed-up value of the child, taken as the parent's value estimate until the child's first visit. One determinized world is sampled per decision. Each simulation descends the tree from the root by this rule, stepping the game engine through the chosen options, until it reaches a state where the turn passes to the opponent or the game ends. That leaf is scored by the value head, or by the exact result if the game ended, and the value is backed up along the path. To handle hidden information, our prize cards are sampled only from cards we haven't seen, while our deck is assigned the remaining cards not in our hand, discard pile, or prizes, and known card positions are pinned. The opponent's hidden cards come from the archetype router's belief of the closest matching decklist. Coin flips are 50/50 chance nodes, and Lillie's Determination, Judge and Unfair Stamp are sampled chance nodes with up to four sampled outcomes.

The budget follows the time bank. With *b* the remaining bank in seconds,

$$\text{simulations} = S \left( \frac{b - 40}{560} \right)^{k}, \qquad (S, k) = (256,\ 0.5) \text{ for Sylveon and } (192,\ 0.33) \text{ for Dragapult ex}$$

which gives a per-move deadline of 9 and 7 seconds respectively at a full bank. The raw policy takes over when less than 40 seconds remain.

In a 5,400-game sweep on an older version of the model, 1 versus 8 sampled worlds showed no improvement and the win rate plateaued between 48 and 256 simulations. For the final Dragapult model against the provided Lucario sample deck, raw policy against 128 simulations was flat within noise. In the end, I kept search depth higher since the time wasn't being used for anything else.

## Action Rules
After training the base model and its fine-tunes, I manually reviewed replays of the agent playing against itself and on the ladder and added hand-written rules to help mitigate common mistakes. Each rule is a mask that removes one or more actions and forces the agent to select one of the other choices. Only the counter cap rule was active during training while the others were added after training.

The rules below aim to address a few core problems the model was showing. These problems include a tendency to unnecessarily play cards when they aren't yet needed, poor damage counter placement with attacks, losing to deck-out, and on rare occasions, skipping evolving when it is available.

| Name | Deck | Rule |
|---|---|---|
| Counter cap | both | Prevents placing damage counters on already knocked-out Pokémon |
| Deck-out guards | both | Forces the agent to play Lillie's Determination, Judge, or Unfair Stamp if it will deck-out the next turn and can't win on the current turn |
| Counter shield | Dragapult | Prevents placing damage counters on a Pokémon with Mist or Rocky Energy attached |
| Meowth ex Supporter | Dragapult | Can only play Meowth ex when the ability fetches a supporter and the current search line plays that supporter on the same turn |
| Fetched card | Dragapult | Can only play Poké Pad, Ultra Ball or Night Stretcher when the current search line plays the fetched card in the same turn |
| Evolve before shuffle-draw | Dragapult | Forces evolving a Pokémon when possible before playing Lillie's, Judge or Unfair Stamp |
| Stadium discipline | Dragapult | Controls which stadium we keep in play depending on the matchup |
| Damage solver | Dragapult | Manual rules for damage counter placement when using Phantom Dive |
| Pokégear gate | Sylveon | Can only play Pokégear 3.0 when a supporter is needed for the current turn |


# Conclusion
A strong agent was successfully trained from scratch through self-play with PPO. Fine-tuning for specific opponent deck archetypes, search through the end of the turn, and hand-written rules from human review were each added on top of that base, and together they took a policy that was already decent to an 18th-place finish. 

Thank you to the hosts for organizing this event. This was my first Kaggle competition, and it was fun to build upon my AI knowledge and consider the Pokémon TCG in ways I previously hadn't thought of. I hope to see a similar competition again in the future!

# References
- Limitless TCG, https://limitlesstcg.com: Regional and International Championship results for the deck table, accessed 2026-09-11; decklist images exported from its deck builder.
- The Pokémon Company, HEROZ, Matsuo Institute, Addison Howard, Bovard Doerschuk-Tiberi. The Pokémon Company - PTCG AI Battle Challenge Strategy. https://kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy, 2026. Kaggle.
- PPO (Schulman et al., 2017), PUCT/AlphaZero (Silver et al., 2017), Set Transformer (Lee et al., 2019).
