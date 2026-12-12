# Graphics index: goonew (rank 17)

Method context: A Transformer generalist learned by imitation then PPO, with deck specialists, a frozen-opponent league, and card-text embeddings.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1789312296888

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/01-Cover-image.png)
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

- Original image: [02-Inline-image.png](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/02-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 1: Training pipeline and its connection to deck selection.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2128525%2F1d6982ecf1df9fc3b9545636d40186de%2Ffigpipe.png?generation=1789317818905463&alt=media

**OCR text (best effort):**

```text
° ‘° 5 ee
eo
Pipeline: From Data Collection to Submission
woo a Ladder dynamics feed back into deck choice and the opponent pool
1
1
ee H A
GT Cee
. Deck pool Ladder measurement
Deck collection ¢ 4 : sn
B © Organized as <archetype>/<list> @ Decks recovered for all 8,581 submissions
© Limitless results and deck lists © Two-stage sampling: Li archetype > L2 list © Measure archetype distributions across
recovered from replays © PFSP emphasizes decks we lose to rating bands —
© 8,581 submissions (99.8% of teams © 89,869 transitions
played) |
© 164 archetypes / 3,331 deck lists Imitation learning | Ladder simulator.
, *) © Supervised learning on replay data | Q © Opponent mix: 10% uniform + proximate Gaussian
© Warm start for PPO | © Validation: estimated 938 vs observed 908-939
(>) Daily top-episode replays
© 287,683 episodes across 58 days | & PFSP self-play PPO eo Specialist bank
© Winning seat: observation, © Opponents: frozen checkpoints, F aM * 12 fine-tuned archetypes
options, action rule-based bots, specialists  +0.05 to +0.37 over the generalist on the same list
© Decks sampled via the two-stage PSP
|
|
Weight averaging / ensemble Submission
al © Average of the last 64 snapshots (~24h) yp © 2,530,179 parameters / 10.2 MB
© oranensemble of 4 snapshots, 6 h apart | © Two complementary decks
Ee Se 4 ——E
Runs training and evaluation
= ee :
== 4. Training-side Infrastructure
Engine builds (submission uses the official binary only)
= e cg_fast VecEnv: 1.53M selects/s
an © cg_cuda: full engine on GPU, 2.08M selects/s (RTX 3090)
ea © Determinisim patch: seed the search RNG for reproducible A/B tests
Throughput: larger batches with SDPA, rollout-update overlap, NCCL
```

### Inline image

- Original image: [03-Inline-image.png](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/03-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 2: Shared encoder and output heads; dashed components are training-only.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2128525%2F24954fdeaaf5d02ea0a57dc108d17dee%2Ffigarc.png?generation=1789317838615675&alt=media

**OCR text (best effort):**

```text
Submitted model: PolicyValueNet (d = 192, 3 layers, 2.56M parameters)
Observation (JSON) Observation encoder (encode_obs, rl/features.py) @ Tokens and scalar features
One observation per decision oO Feature groups g1-g12 (+ g13 for Arboliva) S Each token contains 8 ID fields and 28 scalar features
select.option contains the legal moves. A tracker carries gl, g2, and g5 across turns ID fields index lookup tables (1,269 cards; 1,558 attacks)
tae Seer
CLS State tokens <= 128 Action tokens <= 64 | Priv <=48 (training only) |
ae eee ee
Sequence = [CLS] + state tokens + action tokens; priv tokens are appended only during the training-time second pass
foun) Token embedding (d = 192 per token)
ia 8 field embeddings -> id_proj (64 -> 192)
= scalar_proj (28 -> 192) + action positional encoding
Transformer encoder (3 post-norm layers)
Multi-head attention: 4 heads (d_k = 48), explicit Q/K/V/O projections, key-padding mask
Add & LayerNorm -> FFN 192 -> 1536 -> 192 (ReLU) -> Add & LayerNorm
Dropout = 0.0; one shared encoder pass for all heads
h_opt (action positions) + h_cls h_cls (CLS position)
Pointer head (single-select actions) eam Autoregressive decoder (multi-select actions, Fig. 3) Value head (v_obs)
‘ os P
al MLP([h_opt,i ; h_cls]): 384 -> 64 -> 1 e@@me Greedy sequential selection with STOP, up to 16 steps Linear 192 -> 64 -> ReLU -> 64-> 1-> tanh
Illegal moves masked with -1e9; MLP 580 -> 64 -> 1 over frozen encoder outputs Win/loss estimate used as the PPO baseline
choose via argmax / softmax Used at inference Computed but unused at inference
Used at inference
H
a eee ae ae
‘ nl
i Training only: v_priv (second pass) and auxiliary heads (6 predictions) H
1 1
```

### Inline image

- Original image: [04-Inline-image.png](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/04-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 3: Conditional multi-select decoding with a learned STOP.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2128525%2Faedf34c45fe0d9109ed398c616a26228%2Ffigar.png?generation=1789320850990141&alt=media

**OCR text (best effort):**

```text
The Multi-Select Decoder — Greedy Sequential Choice with a Learned STOP
Frozen Inputs (No Re-encoding) Step r= 0, ..., 15 (maximum 16 steps) State Update
In ree representations meta_r = [ r/8, (minCount - r)+/8, (maxCount - r)+/8, 1{r 2 minCount} ] u.{r+1; running mean of the
(Tx ) selected actions' h_opt
h_cls: CLS representation (192) score_j = MLP([h_opt,i; h_cls ; u_r ; meta_r]) = uw0=0
minCount, maxCount 580 > 64 > ReLU > 1
score_STOP = the same MLP, using a learned vector
for the action slot: a_stop € R192 Termination
Masking: already selected or illegal candidates > -1e9 STOP is selected
STOP is legal only when r => minCount CSET Wee CP
no candidates remain
Greedy choice: argmax; selecting STOP ends the sequence
Output: Selected Index Set
the greedily selected set of indices
S z az ea)
Training: under teacher forcing, the same recursion yields the joint log-likelinood used in PPO.
Gradients from this head are detached from the encoder trunk.
At inference time, the same recursion runs greedily.
```

### Inline image

- Original image: [05-Inline-image.svg](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/05-Inline-image.svg)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 4: Parameter allocation by module.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2128525%2Fd473a62aacdbe33400b66c433bc83b62%2Ffig4_parameters.svg?generation=1789317892241737&alt=media

**OCR text:** no readable text detected.

### Inline image

- Original image: [06-Inline-image.png](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/06-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 5: Two-stage PFSP process that first prioritizes difficult Pokémon deck archetypes and then difficult 60-card deck lists within the chosen archetype.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2128525%2F25fa328897f63d4bfb5f82a60c66ee93%2Fpfsp.png?generation=1789319065925991&alt=media

**OCR text (best effort):**

```text
A League Focused on Difficult Opponents
Opponent League Two-Stage PFSP Sampler
' League of Opponents | Stage 1: Archetype PFSP Stage 2: Deck-list PFSP
i ' Prioritize deck archetypes we lose to Within the chosen archetype,
' ' prioritize difficult 60-card deck lists
H s Previous PPO ' <= a =
H checkpoints q Dr It Dragapult ex
' = P ' ¥ ragapultex yall Mg al) » 3 Select a deck list within Dragapult ex
H i ® Alakazam yy 28% G Ustrcridgectexbuild yy) 18%
peri S& Imitation-initialized | |
against | ww! policy H 3 Mega Lucario y ari G@ vist: Rare candy build yy 24%
' | |
PPO >: H > —___—_____» GD iste: counter catcherbuid gg), 78% Sa
Trainin: ' H 65% sre) mpled
eS H 1 \ Hydrapplee BH pine = | Opponent
Agent H Public rule-based | l is Codes) p : a a
H bots H a @ uso:dusesirbld Bl 2 PPO Match
H H & Mkangaskhan/ 22% a a =
' 4 Crustle G ustestech-reay build gy) 27%
‘ | @@e@ Specialists from
Toy ae | @@AW other archetypes | Select an archetype with probability Select a deck list with probability
9 H H proportional to recent losses (PFSP). proportional to recent losses (PFSP).
league of opponents H H
' a Learned opponent policies |
H are weight-frozen H
a Sg et fy ;
from 60-card list selection into one sampler
```

### Inline image

- Original image: [07-Inline-image.svg](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/07-Inline-image.svg)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 6: Nine independently verified specialists out of twelve versus the generalist on identical deck lists; gains from checkpoint aggregation.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2128525%2F478632425e23b50ed1a42326a04f5168%2Ffig5_specialists.svg?generation=1789318084938974&alt=media

**OCR text:** no readable text detected.

### Inline image

- Original image: [08-Inline-image.png](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/08-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 7: Semantic card features, illustrated by training-seen Boss's Orders and held-out Team Rocket's Giovanni.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2128525%2Ffc0b8d75c82736731a77a332f436cd34%2Ffigemb.png?generation=1789318101388162&alt=media

**OCR text (best effort):**

```text
. :
Card-text embeddings — what goes in, and how they are used
Input: one row from the card database, 2 ) Precompute a 242-dimensional vector S 6 i ‘ 3 .
a 4 Inject S into theeffective embedding table
& including effect text for each card ng
Boss's Orders (seen in training) 178 structured features W_eff = W_card + a - sem_proj(S)
Supporter / id 1182 From the engine's card data: kind, color, HP, 7
ar ; —)| weakness, stage, retreat cost, prize value, ability W_card: learned 1,269 x 64 embedding table
‘Switch ind of your opponent ‘S ; flag, attack summary, plus 43 regex-based effect sem_proj: learned 242 > 64 projection
Benched Pokémon to the Active Spot. tags such as gust / heal / item_lock / | ° (sem_alpha): learned scalar gate
retreat_lock / draw ...
The played card, targeted card, and acting card
Team Rocket's Giovanni (held out all index into W_eff
F ( ) 64 text features
Supporter / id 1218 . PAD remains zero; UNK is the mean over all cards
> Ability text and attack text combined; (fallback when the card DB is stale)
“Switch your Active Pokémon with a Benched one. 1-2 gram TF-IDF (min_df = 2),
If you do, switch in 1 of your opponent's then reduced with TruncatedSVD to 64 dimensions
Benched Pokémon to the Active Spot.” \ At submission
: W_eff is precomputed and folded into the table >
S[card] = 178 structured + 64 text = 242 features perolinferenantovertead
4) Similar effect text gives an unseen card a nearby starting row
Shared tags and shared phrases The S space (schematic)
Even for an unseen card,
Boss's Orders Giovanni Dim 2 an unrelated card a nearby point in S implies
effect tag: gust 1 1 Boss's Orders e » a nearby row in W_eff.
“your opponent's Benched Pokémon” ° ° @. " This lets what was learned
“switch in ... to the Active Spot” ° ° © Giovanni (unseen) on other archetypes
“Team Rocket's Pokémon” a fo} Dim1 transfer.
```

### Inline image

- Original image: [09-Inline-image.png](graphics/01-strategy-17th-Place-Solution-Broad-Coverage-Focused-Specialists-Complementary-Decks/09-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 8: Evaluation-round ratings, August 17–31, 2026. Dashed lines mark the final gold cutoff (1130.9) and eighth place (1214.2).*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2128525%2Fe9e75fa1fc8799b5c729aeb545321ee3%2Ffig8_eval_round.png?generation=1789318118592330&alt=media

**OCR text (best effort):**

```text
Evaluation round — rating trajectory (team goonew — final 17th / 6807, gold)
max 1229
1250 - 08/27 03:48Z
e
--\----------------}-----------_----------_--fL----4 i} eo max 1220. }--------- top8 line 1214.2
1200 - i} 08/27 09:51Z
= r } Arboliva 1165
f\
2 1150 - \ i i
=]
© --- ------f¥4 H |_| 0A] | At rr, Sar | .----- Ul _ gold medal line 1130.9
= 4
” {
mangos , i Blaziken Dragapult 1094
min 1065
e 08/30 12:05Z
1050 -
e
min 1033
08/30 09:38Z
1000 - —— Blaziken Dragapult — Arboliva
08/18 08/19 08/20 08/21 08/22 08/23 08/24 08/25 08/26 08/27 08/28 08/29 08/30 08/31
Date (UTC)
Threshold lines are the FINAL leaderboard values: 23rd place 1130.9 (lowest rating that earned gold), 8th place 1214.2.
Reconstructed game-by-game from episode metadata (fetches merged for full 08/20 coverage). 08/17-08/20 is drawn from the hourly rating log. min/max taken over 08/20 onwards
```

