# Graphics index: 熱異常 (rank 22)

Method context: One policy trained across several decks learns deck-specific sequencing; the team submitted Hydrapple and Dragapult, drawing on cross-deck transfer.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/22nd-place-transferring-knowledge-across-decks-an

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/01-Cover-image.png)
- Caption / alt text: Cover image
- Kaggle description: Write-up cover image
- Original source URL: https://www.kaggle.com/competitions/131772/images/header

**OCR text (best effort):**

```text
: Bates
pas
case
d,
```

### Shared and specialized model layers, history, and action decoding

- Original image: [02-Shared-and-specialized-model-layers-history-and-action-decoding.png](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/02-Shared-and-specialized-model-layers-history-and-action-decoding.png)
- Caption / alt text: Shared and specialized model layers, history, and action decoding
- Nearby article context: *Figure 1. Shared and family layers encode the board, with exact-list residuals at selected layer boundaries and in the action and value heads. History provides additional context; colors distinguish parameter ownership.* The engine supplied legal actions and selection constraints. We used an autoregressive pointer decoder to choose among them, reusing the card representations for action candidates. For a search or discard involving several cards, each selection became part of the input for the next. The model could therefore account for combinations without enumerating every possible subset, while engine masks kept each choice legal. Legal actions alone did not describe their consequences. We supplied 33 additional features by asking the engine to evaluate attacks and abilities in two sampled hidden states consistent with the player's information. These features captured effects such as
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F15429833%2Ffa5dcd2056ed8f52b816040ca239cd67%2Ffig_01_architecture.png?generation=1789309284334728&alt=media

**OCR text (best effort):**

```text
BUILT TO ADAPT / 01
Inside the policy
Encode the board = add history — choose a legal action.
alaid Bl 7]
Board + hand Own list Opponent belief
A
Game encoding
card identity + engine features
(PJ Deck-specific prompts
a
——_——————— |
a
1 5 layers Blocks 6-10 a | Exact residuals
Used by all decks f Small deck-specific updates
a
f alocks 13-35 fo
J
Selected family : Al Public history
Blocks 16-20 | A |
8 L <192 blocks
layers A E: event - S: state - A: action
OO
Pool board |
eS
meow 2088 ™ Causal memory 1
| 4 Transformer layers
Engine a —o.wOwoNoON—=
options + effects Temporal conditioning
history > queries + entities
fe) d on Z
* se nea [1
ya Te Value head A |
Pointer decoder = win / draw / loss "J
choose legal options in sequence i —
Belief head
(J Shared weights CI Family weights CD eExact-list parameters
```

### Copying a trained Hydrapple strategy for a new decklist

- Original image: [03-Copying-a-trained-Hydrapple-strategy-for-a-new-decklist.png](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/03-Copying-a-trained-Hydrapple-strategy-for-a-new-decklist.png)
- Caption / alt text: Copying a trained Hydrapple strategy for a new decklist
- Nearby article context: *Figure 2. The new Hydrapple list starts with copies of an existing strategy's parameters. These adapt independently before training resumes on both shared and specialized layers.* To compare decks, our August 14 evaluation tested 18 saved policies from successive training stages, each playing all 27 lists. Every candidate faced the same reference policy on every opposing list, with equal numbers of games going first and second and independent shuffles. The table pools **209,702 resolved games** across the saved policies, weights opponents equally, and counts draws as half a win. | Rank | Deck | Exact hash | Score | Matchups above 50% | |---|---|---|---:|---:| | 1 | Alakazam · 2× Nighttime Mine | 2effe81eb4f1 | 59.2% | 18/27 | | 2 | Alakazam · 3× Battle Cage | cd0ce8f39f3a | 58.2% | 18/27 | | 3 | Crustle / Kangaskhan · 2× Kangaskhan; 4× Crushing Hammer | ad60d426b61d | 58.2% | 18/27 | | 
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F15429833%2F7dffee2d6a6c6a170df6c13b963cb9a8%2Ffig_02_transfer.png?generation=1789309333452686&alt=media

**OCR text (best effort):**

```text
BUILT TO ADAPT / 02
Start with experience
Keep shared representations; copy a donor's deck strategy.
Adapting a new Hydrapple list
4 A ae
O | |
Donor Shared Family Exact
common game features family strategy exact-list tuning
6e5a0a56c7ef
CLONE
Keven new independent weights
| | A A ee
New route Retained | Family copy | Exact copy
1628cfd93dle
Shared weights frozen Independent, trainable copies
joint updates SELF-PLAY
after initial adaptation Learn the new list
et ee aoe
| | _ | |
Adapt | Adapted | Adapted
1628cfd93dle
```

### Rankings of 27 decklists and Hydrapple and Dragapult matchup scores

- Original image: [04-Rankings-of-27-decklists-and-Hydrapple-and-Dragapult-matchup-scores.png](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/04-Rankings-of-27-decklists-and-Hydrapple-and-Dragapult-matchup-scores.png)
- Caption / alt text: Rankings of 27 decklists and Hydrapple and Dragapult matchup scores
- Nearby article context: *Figure 3. Left: each deck's average score across opponents. Right: Hydrapple and Dragapult's scores against that row's deck. Draws count as half a win; green marks scores above 50%.* Hydrapple had the most matchups above 50%, including **61.5% against Dragapult/Munkidori**. Alakazam was its weakness: Hydrapple scored 35.1% and 43.4% against the two leading lists, whereas Dragapult scored 53.5% and 59.7%. Follow-up evaluations on August 16 supported this complementarity. Together with Dragapult's prevalence late in the competition, this made it a natural second deck. Our Hydrapple list came from [ANDPAD's public replay](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55456492&episodeId=92577613). Ogerpon attaches Grass Energy and draws cards, Meganium increases the Energy those cards provide, and Hydrapple turns that Energy into damage. Forest of Vitali
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F15429833%2Fe068238229360bf78a06520265e7413e%2Ffig_03_matchups.png?generation=1789309351436239&alt=media

**OCR text (best effort):**

```text
FIGURE 03 / POKEMON TCG Al BATTLE
Compare each list's overall score with Hydrapple and Dragapult's results against that list.
EXACT LIST A SCORE VS ALL OPPONENTS B SELECTED DECKS VS ROW
The row deck is the candidate Column candidate vs row opponent
Hydrapple Dragapult
1628cfd93dle 15225166d768
01 Alakazam 2effe8leb4fl e@ 59.2 85% 53.5%
2x Nighttime Mine i
02 Alakazam cdOce8f39f3a \.e@ 58.2 43.4% 59.7%
3x Battle Cage H
Crustle / Kangaskhan 9
03 2x Kangaskhan; 4x Crushing Hammer ad6od426b61d e 38.2 Swede 219%
04 Hydrapple / Meganium 1628cfd93dle — E.G 58.1 29.2% 8B
2x Dawn; 2x Poké Pad I
05 Dragapult / Munkidori 15225166d768 ooo’ 55.6 61.5% 59.7%
o6 Hydrapple / Meganium 100c5c775b71 e 54.7 53.8% Th
2x Xerosic; 2X Tapu Bulu
Hydrapple / Meganium 9 9
07 Celebi + Briar; 14 Grass 6e5a0a56c7ef e 54.2 39.9% 49.0%
08 Lucario / Hariyama 5ddb7ca27905 e 53.4 TR 47.6%
09 Okidogi / Solrock ea6a9881e2ad Le 53.0 47.2% TLS
10 Lopunny / Froslass 6e2894007e61 x) 52.2 79.9% 39.9%
Festival Dipplin
12 Grimmsnarl / Froslass 0d4083dd9351 'e 51.6 728% 63.5%
Pokégear + Tool Scrapper H
13 Hydrapple / Meganium 63392895640 e 51.2 59.4% BT
17 Grass; no Tapu Bulu
14  Lopunny / Dudunsparce 6fa64c0e3b2e e 49.3 738% 64.9%
15 Rocket's Mimikyu 31b76559d190 6 49.2 57.3% 60.8%
Grimmsnarl / Froslass 9
17 Dragapult / Blaziken £79a806594dd ry 48.3 65.3% 89.9%
18 Dragapult / Dusknoir 20bf17af3926 e 47.7 64.8%  7T%
19 Crustle / Kangaskhan 11549942349 e| 47.4 58.0% 212%
4x Kangaskhan; 4x Xerosic I
20  Crustle / Munkidori 71eb9591262a e 46.4 56.6% 64.6%
21 N's Zoroark e062af9a2b5¢ e | 46.2 60.1% 42.9%
22 Hydrapple / Meganium 2f6f25e18ce7 eo. 45.9 42.0% 54.2%
2x Rare Candy; 2 Poffin j ‘ ‘ ‘
23 Festival Dipplin a8fdeefcdd9e e | 44.0 55.2% 62.5%
Rabsca + Genesect; 5 Grass
24 Teal Mask Ogerpon o7d#7a20423d e| 43.8 62.8% 69.8%
25 Slowking / Kangaskhan ab5fb17f85f6 e 43.0 57.6% 48.6%
26 Garchomp / Roserade fc5317684867 e 38.8 88.5% 61.1%
27 Area Zero Kangaskhan fcc939f70603 e 32.5  TBI% 70.5%
0% 25% 50%
209,952 games - 18 saved policies - 27 opponents Column deck's score
Equal opponent weights - score = (wins + % draws) / resolved games k=
0% 50% 100%
Matchup colors: red < 50% : white = 50% - green > 50%
```

### Hydrapple's Energy interactions and an example turn

- Original image: [05-Hydrapple-s-Energy-interactions-and-an-example-turn.png](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/05-Hydrapple-s-Energy-interactions-and-an-example-turn.png)
- Caption / alt text: Hydrapple's Energy interactions and an example turn
- Nearby article context: *Figure 4. An engine probe confirms a 330-damage attack with five Grass Energy cards and Meganium. [Replay 93856647](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55564817&episodeId=93856647) shows our policy setting up and attacking in a game it won six prizes to none.* We first tried Hydrapple after asking GPT for decks that could challenge Grimmsnarl, Alakazam, and Dragapult. It struggled at first, then climbed from near the bottom of our local rankings to first and gave us our first temporary Kaggle rank 1. Alakazam later scored higher locally but disappointed in our submissions. We had also grown attached to Hydrapple after watching it improve, and chose to stay with it.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F15429833%2F23ab86ab659514dcad1e519e6292e87c%2Ffig_04_hydrapple.png?generation=1789309368387056&alt=media

**OCR text (best effort):**

```text
BUILT TO ADAPT / 04
Grass Energy into damage
Build Energy across the board, then bring Hydrapple forward to attack.
ENERGY ENGINE - EXAMPLE
Ogerpon aN Meganium Hydrapple
Attach Grass + draw Double Grass Energy Syrup Storm
30 + 30 x field Grass Energy
_—> —>
ooeee —~ x2—- 10 —-330 om
5 Grass cards on our board Grass Energy units
@ Forest of Vitality Same-turn evolution: Basic — Stage 1 — Stage 2
REPLAY 93856647 : SELECTED STEPS FROM ONE TURN
1 2 3 4 5 6
Search Refill Evolve Attach Retreat Attack
Bug Catching Set Lillie's Determination Hydrapple / Meganium Ogerpon's Teal Dance Meganium — Hydrapple 330 damage
Final prizes taken: 6:0
```

### Packing, family batching, and overlapping collection with learning

- Original image: [06-Packing-family-batching-and-overlapping-collection-with-learning.png](graphics/01-strategy-22nd-Place-Transferring-Knowledge-Across-Decks-and-Metagames/06-Packing-family-batching-and-overlapping-collection-with-learning.png)
- Caption / alt text: Packing, family batching, and overlapping collection with learning
- Nearby article context: *Figure 5. Packing reduces padding, family batching groups compatible samples, and the pipeline overlaps collection for window k with learning from window k−1.* During final joint training, median throughput reached **1,961 retained decisions/s**. Our records account for at least **1.266 billion decisions retained for training** across the selected model's lineage; some earlier records are incomplete. For deployment, we kept only Hydrapple's required parameters, leaving **86.3 million**. In an August 17 evaluation of 400 games, complete agent calls averaged **0.140 seconds** using three CPU threads and greedy action selection.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F15429833%2F2064c2d6b1fa9ad758dcb12317eec8ee%2Ffig_05_training.png?generation=1789309390946591&alt=media

**OCR text (best effort):**

```text
FIGURE 05 / POKEMON TCG AI BATTLE
Keeping training busy
Three execution optimizations for a multi-deck PPO system.
A PACK TOKENS B GROUP BY ROUTE
Square = token - color = board position A/B/C = different specialized layers
Padded Packed Decisions before grouping
L | —> HRRERREREREEEE |
Keep position boundaries;
Hatching = unused padding compute only valid tokens. BB
Same route > larger batches
C OVERLAP COLLECTION AND LEARNING Scheduling schematic
Window k is one collection of training decisions; Update k learns from it.
Serial
Learn waiting Update k waiting Update k + 1
sss x
Time >
Overlapped
Collect Collectk +1 Collect k + 2 Collect k + 3
Learn Update k - 1 Update k Update k + 1 Update k + 2
Overlap: collect window k while optimizing window k — 1.
Training decisions Retained decisions/s
1 : 2 66 B recorded across inherited training 1 D 9 6 1/s final-phase median
```

