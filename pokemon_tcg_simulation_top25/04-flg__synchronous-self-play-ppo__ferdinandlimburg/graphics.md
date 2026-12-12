# Graphics index: flg (rank 4)

Method context: Transformer policy trained with synchronous self-play PPO, coverage decks, and matchup-focused evaluation.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1782463123738

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-4th-A-Simple-Learning-Loop-for-a-Complex-Card-Game/01-Cover-image.png)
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

### Model Architecture

- Original image: [02-Model-Architecture.png](graphics/01-strategy-4th-A-Simple-Learning-Loop-for-a-Complex-Card-Game/02-Model-Architecture.png)
- Caption / alt text: Model Architecture
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2Fa4c47f88f2e9b8e1fa025cc7886d56dc%2Fmodel_architecture.png?generation=1789296942509912&alt=media

**OCR text (best effort):**

```text
How the agent represents the game and chooses actions.
G§ One Pokémon in play > one token
CARD IDs & ATTRIBUTES SHARED EMBEDDING LOOKUP
| Current card — a
| Earlier evolution card — HEB ;
ONE POKEMON TOKEN
| Energy card x2 — | a x2
Toes — wncmne (= )—| EEORGOGS0EER
| Owner: self — Gee aoe Add 384 dimensions
| Zone: active —_ a elementwise
| Condition: poisoned _— | i |
HP-damage-Energycounts —_ | Numericencoder |__ r) ry _|
Numeric values + presence mask Linear > GELU => Linear
@ Choosing actions
INPUT TOKENS = 1 token
Our Active Pokémon @
Benched Pokémon eee Transformer — Policy
Cards in hand eceeeee Token sequence Linear projection — softmax
Discarded eee LayerNorm OptionA Gs 62%
Known in prizes ee OptionB a 21%
Known in deck eeee0 AULT) STOP oe 12%
12 heads - bidirectional
Opponent's Active Pokémon @ + OptionCc 8 5%
x4 Eval: select A+ B, then STOP
“ layers
Legal options ee0@ LayerNorm Softmax includes STOP when allowed.
Context ee Feed-forward |! Critic
4 scratch tokens GELU « 1,536 hidden
Linear projection — softmax
OTOP token ° 1 — FFT
Value token @ i
Final LayerNorm Loss 20% Draw5% £4Win75%
Token counts vary with the game state V = P(win) — P(loss) = +0.55
and available choices.
```

### Matchup training and coverage

- Original image: [03-Matchup-training-and-coverage.png](graphics/01-strategy-4th-A-Simple-Learning-Loop-for-a-Complex-Card-Game/03-Matchup-training-and-coverage.png)
- Caption / alt text: Matchup training and coverage
- Nearby article context: The focused policies hold up well despite seeing far less training data. Against N's Zoroark, the focused policy reaches 52.1%, compared with 56.0% for the broader policy. The Slowking and Alakazam comparisons are close to even. Mixed training could hide useful transfer if updates from different matchups interfere. We therefore also pretrain on Alakazam–Mega Lucario ex for different durations, then fine-tune on the Alakazam mirror. This keeps the deck familiar while separating the matchup updates. Longer pretraining gives an early advantage, but the curves largely converge with further mirror training. Together, these experiments suggest that experience in the matchup itself matters much more than the total training budget. ![Graph: Alakazam Pretrain Value](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2F0849e05b38adaee54cfdf77f4490035e%2Falakazam
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2F0cb7dd30b61e5bc777bdd87c0afff3ad%2Fcoverage_and_matchup_training.png?generation=1789310929516496&alt=media

**OCR text (best effort):**

```text
Coverage and Matchup Training
G§ coverage training
Non-coverage Coverage Win rat Non-coverage Coverage Win rat
. samples samples in tars samples samples ntass
Dragapult vs. Dragonite
~100M 0 716% 0 81M 88%
@ Focused vs. mixed training
TRAINING SAMPLES EVALUATION
DECK 1 DECK 2 TRAINING Matchup Other WR
Focused 71.4M 0 52.1%
Dragapult N's Zoroark
Mixed 70.0M 3.03B 56.0%
Focused 73.7M 0 51.5%
Dragapult Slowking
Mixed 72.6M 1.03B 48.5%
Focused 40.1M 0 50.3%
Alakazam Alakazam
Mixed 37.1M 2.80B 49.7%
Panel B: samples count both players’ decisions. Dragapult totals start at the shared checkpoint; Alakazam totals cover all training.
N’s Zoroark uses the frozen initial opponent. Slowking and Alakazam compare focused vs. mixed policies, averaging deck assignments.
WR = win rate; M = million; B = billion.
```

### Graph: Alakazam Pretrain Value

- Original image: [04-Graph-Alakazam-Pretrain-Value.png](graphics/01-strategy-4th-A-Simple-Learning-Loop-for-a-Complex-Card-Game/04-Graph-Alakazam-Pretrain-Value.png)
- Caption / alt text: Graph: Alakazam Pretrain Value
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2F0849e05b38adaee54cfdf77f4490035e%2Falakazam_pt_ft_alternative.png?generation=1789297077752529&alt=media

**OCR text (best effort):**

```text
Pretraining gives only a brief head start
Alakazam vs. Mega Lucario ex — Alakazam mirror
Win rate vs. mirror specialist Fine-tuning 0-20M vs. specialist 20-40M samples
PRETRAIN SAMPLES
50% 49% 0,
A8% 60M 49%
>
46% C ° 40M 48%
0 47% 47%
40% 20M 47%
43%
42% Vv
41%, v
40% U
40%
37%
e e
35% ¥
35%
4M 8M 12M 16M 20M
Fine-tuning samples - Alakazam mirror
```

### Graph: Training progress by Matchups

- Original image: [05-Graph-Training-progress-by-Matchups.png](graphics/01-strategy-4th-A-Simple-Learning-Loop-for-a-Complex-Card-Game/05-Graph-Training-progress-by-Matchups.png)
- Caption / alt text: Graph: Training progress by Matchups
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2F1b7600632692b0dac3afc4cc9bc2a5a5%2Fbisasam_training_progress_by_samples_alternative.png?generation=1789309353104829&alt=media

**OCR text (best effort):**

```text
Training progress across matchups
Rating points
Switch to Dragapult only Slowking behavioural cloning MATCHUP LATEST
6.64B samples 14.78B samples
1,800 Slowking 1,603
fe) M i 1,504
1,600 ! ! gerpon Meganium
> Ogerpon Box 1,382
1,400 ! ae . Dragapult mirror 1,294
1,200 | } = SS — 43 Alakazam 1,294
. , , ‘ Mega Lucario 1,262
1,000 p =——24 — Crustle 1,098
800 Vi“ ! |
600 FD, '
400s : :
0
0 2 4 6 8 10 12 14 16
Training samples (billions)
Evaluated against frozen checkpoints. Ratings are normalised separately by matchup; Slowking is anchored at 1,000 near 15B samples.
```

### LB Results

- Original image: [06-LB-Results.png](graphics/01-strategy-4th-A-Simple-Learning-Loop-for-a-Complex-Card-Game/06-LB-Results.png)
- Caption / alt text: LB Results
- Nearby article context: To put our matchup results in context, we compare leaderboard win rates with human tournament results. Slowking stands out: the demonstrations and specialist training helped turn a weakness into a strength. Ogerpon/Meganium remains the clearest weakness, receiving relatively little training despite appearing frequently on the leaderboard. This pattern is consistent with our experiments on the value of focused matchup experience. ![Submission Matchup Results](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2F34e6945854a0762d317c9309f684aeac%2Fmatchup_results.png?generation=1789307299385826&alt=media)
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2Fa21a9208fd5f837c079ec5d287140a5e%2Fteam_results.png?generation=1789297169831630&alt=media

**OCR text (best effort):**

```text
Team Results
Mean Mean hourly Time in team Best final Best
TEAM BT Tf rank J top 10 T score Tf BT Tf
Luca 1444.7 (1) 1.80 (1) 100.0% (=1) 1398.2 (1) 1467.8 (1)
palsystem 1305.0 (8) 26.66 (12) 96.2% (5) 1297.9 (2) 1382.7 (3)
Unown Gradiant 1344.3 (5) 15.98 (6) 95.8% (=6) 1280.5 (3) 1383.4 (2)
| fig 1369.4 (2) 7.53 (2) 100.0% (=1) 1266.2 (4) 1377.5 (4)
Petit Canard 1360.4 (3) 9.00 (3) 99.6% (3) 1257.4 (5) 1362.2 (6)
KawattaTaido 1335.1 (6) 16.07 (7) 95.8% (=6) 1229.6 (6) 1370.6 (5)
LumenLiquidity 1348.3 (4) 10.63 (4) 97.1% (4) 1226.6 (7) 1353.9 (7)
The leading seven teams, ordered by official final rank. Cells show value (team rank); = marks shared ranks.
Mean BT and hourly rank average both submissions. Final-score ranks are official.
Hourly statistics exclude the first four days. BT = Bradley-Terry.
```

### Submission Matchup Results

- Original image: [07-Submission-Matchup-Results.png](graphics/01-strategy-4th-A-Simple-Learning-Loop-for-a-Complex-Card-Game/07-Submission-Matchup-Results.png)
- Caption / alt text: Submission Matchup Results
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2F34e6945854a0762d317c9309f684aeac%2Fmatchup_results.png?generation=1789307299385826&alt=media

**OCR text (best effort):**

```text
Submission Matchup Results
WIN RATE TRAINING SAMPLES LEADERBOARD

OPPONENT Human LB Millions Share Games Share
Dragapult (mirror) 50% 51% 1,766 15% 969 38.2%
Slowking 41% 68% 1,753 14% 499 19.7%
Ogerpon/Meganium 57% 48% 546 5% 312 12.3%
Crustle 27% 31% 782 6% 180 7.1%
Alakazam 57% 72% 1,025 8% 115 4.5%
Mega Lucario 59% 55% 446 4% 60 2.4%
Box / Raging Bolt 43% 58% 1,055 9% 52 2.0%
Mega Lopunny — 63% 466 4% 8T 0.3%
Festival Lead 68% 71% 470 4% 7T 0.3%
Cynthia’s Garchomp 41% _— 594 5% — —
N’s Zoroark 42% _— 410 3% — —
Marnie’s Grimmsnarl 59% 100% 882 7% 3T 0.1%
Other / Unknown = 84% 1,900 16% 332 13.1%

WR = win rate; LB = leaderboard. All win rates are from Dragapult's perspective; mirror includes all subvariants.

T Fewer than ten leaderboard games. Human mirror WR is 50% by definition. — = not reported.

Human WR: Labs@Limitless - labs.limitlesstcg.com
```

### Deck list and alternatives

- Original image: [08-Deck-list-and-alternatives.png](graphics/01-strategy-4th-A-Simple-Learning-Loop-for-a-Complex-Card-Game/08-Deck-list-and-alternatives.png)
- Caption / alt text: Deck list and alternatives
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2Fd7f78c20a904629a3ed25f92e72d8d43%2Fdeck_comparison.png?generation=1789297254077058&alt=media

**OCR text (best effort):**

```text
Dragapult ex: deck list and alternatives
G§ Submitted deck - Dragapult ex 60 cards
Pokémon 17 cards Items 20 cards Supporters 11 cards Stadiums 3 cards
4 Dreepy 1 Unfair Stamp 3 Boss's Orders 2 Team Rocket's Watchtower
4 Drakloak 4 Buddy-Buddy Poffin 3 Crispin 1 Risky Ruins
3 Dragapult ex 3 Night Stretcher 1 Judge
2 Munkidori 4 Crushing Hammer 4 Lillie’s Determination Energy 9 cards
2 Budew 4 Ultra Ball
1 Fezandipiti ex 4 Poké Pad 3 Basic Fire Energy
4 Meowth ex 4 Basic Psychic Energy
2 Basic Darkness Energy
@ Alternative Decks
Chi-Yu Shaymin Dudunsparce ex
+1 Chi-Yu +1 Shaymin +1 Dunsparce
+1 Basic Fire Energy +1 Handheld Fan +1 Dudunsparce
+1 Handheld Fan +1 Rosa’s Encouragement +1 Dudunsparce ex
+1 Rosa’s Encouragement -~1 Budew +1 Rosa’s Encouragement
-1 Budew -1 Crispin +1 Risky Ruins
-1 Night Stretcher -1 Risky Ruins -1 Budew
-1 Crispin -1 Night Stretcher
-1 Risky Ruins -1 Crispin
Submitted list -2 Team Rocket's Watchtower
MATCHUP Win rate Change in win rate (pp) Change in win rate (pp) Change in win rate (pp)
Dragapult ex 58% -1.4 -2.6 -4.0
Ogerpon/Meganium 57% -4.6 -4.3 -3.6
Alakazam 63% -7.1 -6.8 -7.2
Other 66% -2.5 -2.0 +0.9
Training mix WR 59.2% -0.6 -0.9 -1.2
pp = percentage points; WR = win rate.
```

### Training parameters

- Original image: [09-Training-parameters.png](graphics/01-strategy-4th-A-Simple-Learning-Loop-for-a-Complex-Card-Game/09-Training-parameters.png)
- Caption / alt text: Training parameters
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2360589%2Fb56f78b1f57b3c3815cdf1ac80b84718%2Fhyperparameters.png?generation=1789297630324885&alt=media

**OCR text (best effort):**

```text
Training and Model Hyperparameters

€§ Training @ Model
GPUs PPO epochs Parameters
8 x RTX 5090 1 10.8M
Optimizer PPO clipping threshold (€) Transformer layers
AdamW 0.2 4
Learning rate Entropy coefficient Embedding dimension
1e-4 4e-3 384
Parallel environments Value loss coefficient Attention heads
8 x 128 = 1,024 0.5 12
Rollout length Advantage normalisation Feed-forward dimension
36 steps per environment Yes 1,536
Samples per rollout Teacher KL coefficient Attention
36,864 5e-4 Bidirectional
PPO minibatch size Actor and learner precision Normalisation
8 x 768 = 6,144 samples bfloat16 Pre-LayerNorm
Discount factor (y) EMA decay Activation
1.0 0.995 GELU
GAE parameter (A) EMA update interval Scratch tokens
0.95 Every 10 rollouts 4
Weight decay Maximum gradient norm Value head
0.02 10 Categorical: loss, draw and win
```

