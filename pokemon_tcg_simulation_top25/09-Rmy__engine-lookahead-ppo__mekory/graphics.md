# Graphics index: Rmy (rank 9)

Method context: Engine lookahead transition features with behavioral cloning, value fine-tuning, and PPO.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788435877208

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-Ogerpon-Hydrapple-with-Engine-Lookahead-and-Large-Rollout-PPO/01-Cover-image.png)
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

### Inline image

- Original image: [02-Inline-image.png](graphics/01-strategy-Ogerpon-Hydrapple-with-Engine-Lookahead-and-Large-Rollout-PPO/02-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 1. State encoding, option scoring and separate training heads. The opponent-hand input enters only the oracle critic.* State inputs are grouped into 64 tokens and encoded by a five-layer Transformer with width 384 and six attention heads. Type and position embeddings distinguish zones and slots; padding masks exclude empty hand and revealed-card slots from attention. A shared MLP scores each option using its representation, the first encoded state token and their elementwise product. The count head reads the global state and mean option representation. Its 24 classes cover counts 0–23; masks enforce the prompt's limits, and successive picks exclude previously selected options. Two critics estimate returns during training. The oracle critic also receives an opponent-hand snapshot to reduce uncertainty in its value estimates and give PPO a more informative baseline. This private in
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F31456922%2F392bab07736d060f066a946d19dd1621%2Fmodel_redrawn.png?generation=1789319867030271&alt=media

**OCR text (best effort):**

```text
Pokemon TCG Policy Network
64 state tokens | d=384 | Slayers | 6 attention heads per layer
State processing (game state)
Observed State State Token Embedding Transformer Encoder
Board, hand & card zones Card / attack IDs + static 5 x pre-norm encoder blocks Encoded state Global state
Selection context & global attributes Self-attention + feed-forward tokens X h = X[0]
features Feature projections + type & (64 x 384) (384)
Public history & opponent- position embeddings Action heads (inference)
deck belief \
1
I .
Keys / Values Policy Head
. . : . i}
Option processing (candidate actions) ! | “a; (hye © Kal > ULE a
I : ctuon
: . : . Mask
Candidate Options Option Embedding asked option scores Selection
. Queries Cross-Attention Contextual Choose k, then
OUST LEMP LEU TsCMecTe Shared cara / attack Residual + LayerNorm options 0; Count Head select options
Numeric features + lookahead representations (N x 384) |
rojection ;
ia Selection count: 0-23
1
1
ee
| Training / evaluation branches: omitted from NumPy policy inference 1 I
I i] I
; |
I l
I
Blind Value Oracle Critic Auxiliary Head
Hidden opponent hand [h, oracle embedding] > MLP h > MLP
(card bag + numeric features) h — Linear — V(s)
g Opponent hand - training only Future prizes - optional
\.--- ~~
Card / attack representation = learned ID embedding + projected static features.
```

### Inline image

- Original image: [03-Inline-image.png](graphics/01-strategy-Ogerpon-Hydrapple-with-Engine-Lookahead-and-Large-Rollout-PPO/03-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 2. Left: arena-weighted training win rates using rolling windows of up to 300 games per fixed cloned opponent; scripts, mutants and mirrors are excluded. Right: first/second-player win rates during rollout 48; n combines both orders. Draws count as half a win.* Using 8×RTX 4090, the final PPO run completed 57 updates in 56.3 hours. Its training win rate rose from 52.4% to 83.3% at update 48, after 403 million decisions; updates 45–57 stayed between 80.5% and 83.3%. Turn order remained important against Alakazam: 63.5% going first versus 50.6% second, compared with 83.9% versus 83.7% against Dragapult. ![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F31456922%2F71c405e5cdea99ab540fd9e6663d1cf1%2Ftraining_archetypes.png?generation=1789319832167224&alt=media) *Figure 3. Training win rates against 12 BC archetypes, combining per-list rolling windows.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F31456922%2Faabb06aafe85e4a6869ab194bd318d33%2Freport_training_evidence.png?generation=1789319847225249&alt=media

**OCR text (best effort):**

```text
A Training progress - rollout 8.39M B Rollout diagnostics at update 48

90 -
~ Update 48: 83.3% Dragapult _ ) 83.9 / 83.7
& 403M decisions - 47.4 h (n=16,277)
oO
o 80-
U
wn
5 Oo Hydrapple
o gerpon- 4 80.1/77.8
S (n=7,116) ? /
a
S 70 -
oO
a
me}
3 Mega Lopunny _ 92.1/ 89.8
5 (n=14,314) me 1/89.
=
oO
o
Ed Alakazam
< 4 . @ 63.5 / 50.6

50 - (n=12,466)

e. First gm Second
0 100 200 300 400 500 40 60 80 100
Cumulative training decisions (millions) Score by turn order (%) : first / second
```

### Inline image

- Original image: [04-Inline-image.png](graphics/01-strategy-Ogerpon-Hydrapple-with-Engine-Lookahead-and-Large-Rollout-PPO/04-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 3. Training win rates against 12 BC archetypes, combining per-list rolling windows. All improved from the first recorded rollout to the last; Alakazam remained hardest.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F31456922%2F71c405e5cdea99ab540fd9e6663d1cf1%2Ftraining_archetypes.png?generation=1789319832167224&alt=media

**OCR text (best effort):**

```text
Training win rate against each BC archetype
Final PPO run: updates 1-57. Each panel shows one fixed BC archetype.
Cynthia's Garchomp N's Zoroark M-Kangaskhan box
100% neo aaa ee -—-———'"™"'
75% ~ i 1 i 1 i
82.7% to 97.0% 79.0% to 95.0% 83.0% to 93.9%
0% T T T T ‘ T Tv T T T ‘ T Tv T T T ‘ T
M-Lopunn Ogerpon Grookey-Dipplin
100% - punny | _Ugerp’ | : Yy-DIPp |
75% a a | :
£ 63.7% to 91.8% 64.2% to 88.1% 41.7% to 87.1%
© 0% 7 T T r T 7 T T rt T 7 T T tr T
&
=
> Marnie's Grimmsnarl Dragapult M-Kangaskhan + Crustle
‘= 100% 5 - | - |
a 75% - : yo | |
62.4% to 86.7% 52.1% to 85.8% 25.0% to 79.2%
0% T T T T ‘ T Tv T T T ‘ T Tv T T T ‘ T
Ogerpon-Hydrapple M-Lucario Alakazam
100% - gerp yarapp | - | : |
75% ~ 1 anna 4 :
50% - , : an
42.5% to 79.0% 47.5% to 77.0% 21.4% to 60.3%
0% T T T T ‘ T Tv T T T ‘ T Tv T T T ‘ T
1 15 30 45 57 1 15 30 45 57 1 15 30 45 57
PPO update
Each archetype pools the latest up to 300 games per exact decklist; draws count as half a win.
Scripts, mutated lists and self-play excluded. Dashed line: peak overall training win rate (update 48).
```

### Inline image

- Original image: [05-Inline-image.png](graphics/01-strategy-Ogerpon-Hydrapple-with-Engine-Lookahead-and-Large-Rollout-PPO/05-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 4. “Elo-matched” means rating gap ≤200. Groups with ≥15 games are shown; omitted games remain in the aggregate. “Mirror” includes all Hydrapple lists. Dots show win rates; grey bars show approximate Wilson 95% intervals. Repeated opponents can make the intervals optimistic.* Among games with a rating gap ≤200, I won **53 of 74 games against the identical decklist: 71.6% [60.5–80.6%]**. With identical cards available to both sides, this result supports the policy's ability to use the deck effectively. Although the win rates showed a gap between my BC models and Kaggle opponents, as imitation learning struggles to surpass those it imitates, these models still provided useful opponents for PPO training and a consistent benchmark for tracking the policy's progress. Against Espeon–Sylveon, my win rate was 12.5% over 32 games. Sylveon's Safeguard blocks attack damage from my main ex at
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F31456922%2F808544afe3dd5fbb30e5806cb1f49c86%2Fwriteup_fig4_matchups.png?generation=1789319811459503&alt=media

**OCR text (best effort):**

```text
Elo-matched win rate by opponent build (1,800 games, Wilson 95% Cl)

Dragapult / Jamming Tower (352) -—e—— 55.4%
Ogerpon-Hydrapple (mirror) (218) ue— 60.1%
M-Kangaskhan box / Prime Catcher (217) —-e—— 51.8%
M-Kangaskhan box / Secret Box (176) ——e—_ 44.9%
Alakazam (138) ——e—— 45.7%
Dragapult / TR Watchtower (87) ——eo———— 46.0%
Dragapult / Risky Ruins (84) -——eo——_— 42.9%
Dragapult + Blaziken ex (82) —————_e—_—_—— 42.7%
M-Lopunny (61) —————eo——_ 83.6%
M-Kangaskhan + Teal Mask Ogerpon (58) -_———e—___———_ 67.2%
M-Kangaskhan + Crustle (55) ————_ eo —__— 56.4%
M-Lucario (37) ——— oe —__ 37.8%
Dragapult + Dusknoir (37) ———_ 0 —__ 56.8%
Ogerpon (mono) (32) ———— o—__ 59.4%
Espeon ex + Sylveon (Eevee wall) (32) — oe —_ 12.5%
Latias ex + Meowth ex (29) ————— eo —__. 62.1%
Grookey-Dipplin (28) 0 57.1%
Cornerstone Mask Ogerpon ex (16) OO 75.0%

0% 25% 50% 75% 100%
```

