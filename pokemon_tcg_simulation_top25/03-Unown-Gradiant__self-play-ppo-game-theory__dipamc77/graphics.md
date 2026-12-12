# Graphics index: Unown Gradiant (rank 3)

Method context: One 4.4M-parameter self-play policy across roughly 500 decks, with game-theoretic deck selection.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/team-unown-gradiant-solution-all-decks-on-hand

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/01-Cover-image.png)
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

### Overview

- Original image: [02-Overview.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/02-Overview.png)
- Caption / alt text: Overview
- Nearby article context: Quick note on LLM usage disclosure, all competition code was written using Claude models through a single $100 subscription, mostly for coding the ideas on architecture and training. I worked on the competition for approximately 25 days with limited compute, so I didn't spend a lot of time optimizing hyperparameters.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2F86e8ad6722d5b8d334c1b4f2bcf36d94%2F10-solution-overview_light.png?generation=1789315414593246&alt=media

**OCR text (best effort):**

```text
TEAM
PTCG Al Battle Challenge Unkown Gradiant
THE GENERALIST MODEL TRAINING DECK POOL SELF-PLAY PPO PutferLip DECK SELECTION: MODEL THE FIELD
parameters 500 6B steps - one network plays both seats Round-robin ladder + maximize expected win rate
~
o—_ @ Build the opponent mix
QQ0000 Attention |» ae Ee ah, (9) Pe SeatA SeatB Top teams’ recent decks, weighted by frequency
Card tokens layers Action ta Ss ff —N— ESS a= eS ae ee
hoe er fete
256 - 8 heads - legal-action pointer is deck / oe eres) Pees) ey
a
© Mfotracker ‘Archetype balanced deckiist |
Public reveals + remembered observations Dragapult + Jam 26.9% — Hydrapple 16.0% Lucario 10.4% Others 46.7%
og . .
AnRetoany @© Score our decks against that mix <
DECK SOURCES ‘Add decks mid-run PPO update Matchup matrix x fleld shares + expected win rate \
Ehime 8 x RTX 3090 17K steps/s - 4 days “mo
& Scraped ladder games ° Lucario ED 556% |
@ Tournament decklists 4 Hydrapple 548% |
, ' log each Dragaput 1% |
GB Hand-built decks t maa gap 80.6% |
secepted decks cue 50.2% |
: DECK x DECK MATRIX One simisied ld
a :
LLM DECKLAB Win rates from logged self-play games (3) Iterate the best response ‘
> . [ | [ | [ | Shift the field toward Its counters, then score again |
cpa eevee X 4 B BB BH fverydeck Initial mix 42 res +4 H
Generalist agent as Judge weak ponses responses ‘
50 1-3 card swaps pee @ other deck score --
~ Ga Dragapult (base) Hydrapple Other dacks
new decks added om &+— 9 See 8
in the final week insert Test refute a8 a8 © Shortlist + test on the ladder
Accept: beat the target, hold the field Find weaknesses - score candidate decks Compare the final candidates before choosing two
Same trained model + chosen deck - argmax policy - no search
FINAL SUBMISSIONS & CANDIDATES
sueMirreD sueMirreD CANDIDATE CANDIDATE
\—aueeii< Hydrapple ex & ¥ ae Crustle ES aes 44 Dragapult ex Mega Lucario ex
as we
```

### Observation encoding and model architecture

- Original image: [03-Observation-encoding-and-model-architecture.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/03-Observation-encoding-and-model-architecture.png)
- Caption / alt text: Observation encoding and model architecture
- Nearby article context: I spent a few days playing the game for the first time, to understand the cards and game dynamics. So that I could make informed choices on encoding the information in the cards, the abilities, damage, hp and other numbers, game state, and lingering effects. All information on each card on the board is organized to a single token encoding. Since card text is in natural language, I also encoded each card's text with a large text embedding model (OpenAI text-embedding-3-large), and PCA'd them down to a small embedding size, this is concatenated with the token encoding. Avoiding memory in the neural net was deliberate, it usually makes RL training easier and less hyperparameter sensitive, and my instinct was that explicit tracking would be sufficient for Pokémon TCG. Also, a training-only "oracle" critic receives hidden information not available to the policy, to reduce value-estimation var
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2Faec354bdcff2e183fc6c7efe83e54e6e%2F11-model-observation_light.png?generation=1789315123694922&alt=media

**OCR text (best effort):**

```text
Observation Encoding and Model Architecture
GAME STATE OBSERVATION ENCODING ATTENTION TRUNK CHOOSE ALEGAL ACTION
The acting player's view Card identity + state + remembered facts The engine supplies the legal options
GGM  prvomciers
VISIBLE CARDS e p EXAMPLE DECISION
. : : 256 A layers 8 heads FFN S12
Opponent's board > GEke > Pa oo Attack - Phantom Dive
a | eo0000000
| | © opponent > stadum © discard Pray Ura Bal
‘My board 1 ‘Self-attention + FFN.
- See — ‘Attach energy ~ bench
| | 8 RECONSTRUCTED BY THE TRACKER ¥
d a . . . 2 Self-attention + FEN Option Gone
See"
= 160 tokens 3 Self-attention + FFN End turn
a ¥
si Score options decided by policy
E INSIDE ONE TOKEN 4 Self-attention + FFN :
Deck Prizes Discard pees entty wo postions» memoryless Ege Phantom Dive
| ' Seen Site sy samage se READOUT ~ policy + value as Multi-select: one pick at a time
INFO TRACKER a. eo
Stateful bookkeeping outside the network if — ‘Attack math - weakness - effects
Qo Card text embedding
= Publicevents —® Remember ! VALUE HEADS ‘Separate from action selection
| CONTEKTBROADCASTTO EVERY TOKEN
Unseen pool Qo
My decklist minus the cards already seen ' A Biobal state © Blind valve ORACLE CRITIC ‘TRAINING ONLY
Public reveals and identified hand cards g @ ca CenNinEee Cleaner value targets during training
Prizes, effects and locks ! What is being selected, and how many? (witoemnmizannns Hidden information never enters the policy logits
1 a
Hidden information ~ critic only, during training
```

### PPO training

- Original image: [04-PPO-training.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/04-PPO-training.png)
- Caption / alt text: PPO training
- Nearby article context: One surprise was a bug in Pufferlib's native Muon implementation: 1-D parameters such as LayerNorm gains and biases took unbounded momentum steps without weight decay. A run collapsed after roughly 1B steps. Fixing this prevented the same failure in later runs. An important lesson that RL training bugs can take a long time to become obvious. I also added some KL and value loss guards to the steps after this. Since I do not have access to a high amount of compute, optimizing the cost was important to me. The final run used a rented 8×3090 node at about $1.10/hour, reaching roughly 17K SPS. The 6B step run took around four days and cost about $110; total rented compute for the competition was approximately $350. 3090s are the most cost effective for such small model FP32 RL training, although finding available eight-GPU nodes took some searching.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2F0f515d836dd6e1214cb59781c94445fb%2F15-ppo-training_light.png?generation=1789315202064514&alt=media

**OCR text (best effort):**

```text
es
PPO Training PufferLib- native C / CUDA
Self-play rollouts, two value heads, synchronized policy updates EE Ouchi)
@ cottect ser-pLay © RoLLouT/REPLAY BUFFERS © BUILD RETURN TARGETS
8 x 3090 1024 games per GPU 64 steps per rollout Y = 0. 995 IESE
8,192 total in parallel Eight local buffers - refreshed each rollout .
Discount 0.995 good for 60-100 steps per side
@ cpur @ cruz @ cpus @ cpua put a
oPu2 ay ,
ae @ V-trace-style correction + GAE
@ cpus @ cpus @ cpu7 @ cpus GPUs B PufferLib default correction
Sign fips when the acting player changes
8 e ie
——— v
98% self-play 2% random opponent tet > 64 ORACLE VALUE Lower-variance estimates
Random play uses unseen cards not in training pool 65,536 transitions / GPU 524,288 total
Store observations - actions - rewards - terminals Advantages ~ policy Returns ~ value heads
(© Hot-reload decks keep adding during training
+ behavior log-probablities - value estimates
4
i---7 Updated policy + next rollout Sample trajectories
| Each GPU collects and trains a synchronized model copy + training targets
ee eee
© cuardcuppatTe © AccumuLate GRADIENTS © compute Pro Losses
Muon *ertbnstive optimizer 32 768 effective minibatch 4.47 parameters
47M
Momentum 0.95 ’ via gradient accumulation including the oracle critic
256 - 4 layers - 8 heads - FFN 512
2e-3 > 2e-4 ee ONEACH GPU ¥
Cosine learning-rate deca) >
1g) iy oc oc oc oc Visible observations ~ shared attention trunk
Lower LR helped convergence s||\s)|\s\|2 Mean
start eva Ss 4 t 4
ZS gradient . .
> Policy 1 Blind V Oracle V
Microbatches ~ forward / backward accumulate
© Skip optimizer step if +
Clipped policy loss Value loss Value oss *
KL > 0.05 or value_loss > 0.5, a oi hecpu: '
verage gradients across al Is '
Guards added after the Muon colapse | .
GO (renaeetnn quae cy ay Hilden cards orate et only
Tealning only -hidden inputs bypass the pollcy
Y 1-D parameter fix applied
pi PPI FP32 Full precision matters for this small mode! +— Policy + value + entropy losses + backward
LayerNorm gains + blases “EMA momentum + decay
© Checkpoint every =29M steps COLLECT + REPLAY + LEARN > REPEAT
Replay uses the current rollout; microbatch blocks are schematic
```

### 1.8M and 4.4M eval

- Original image: [05-1.8M-and-4.4M-eval.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/05-1.8M-and-4.4M-eval.png)
- Caption / alt text: 1.8M and 4.4M eval
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2Fcd478fb88f985d9aa6eb26b5ece429cc%2F13-model-size_light.png?generation=1789315239753803&alt=media

**OCR text (best effort):**

```text
Model size vs Training steps
Consistent evaluation to compare the models - Five candidate decks played by each checkpoint against 6 opponent decks played by a single checkpoint from an older training run - Evaluated every ~29M steps
— 1.8M parameters (d128)- 3B steps © — 4.4M parameters (d256) - 6B steps - Final Submission
o7
'@ d256-4.4M
oe Se 128 -1.8M
os .
2 oa s
=
oa
02
oa
08 8 22 28 8 38 68
Training steps
128 at 3B steps had reached 1200+ leaderboard elo Lines: 5-point moving average - Dots: Individual evaluations
```

### decklab

- Original image: [06-decklab.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/06-decklab.png)
- Caption / alt text: decklab
- Nearby article context: Looking at the agent’s traces also gave me ideas for manual creations. I ran this only the last week of the competition, and added 50 new decks to the training pool.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2F728e90d27d7e024a5733f32af893f9a3%2F12-decklab-loop_light.png?generation=1789315265236543&alt=media

**OCR text (best effort):**

```text
LLM decklab Asix-stage loop with the self-play deck matrix
Turn weak matchups into new training decks
@ Tarcer © Pray @© propose
Find a strong deck with an exploitable matchup Let the generalist agent reveal what breaks The proposer LLM suggests 1-3 card swaps
Deck x deck results 5 my -READTHETRACES [=o =n] State the mechanism
—> S draws & setup —. oe Set target opponents
yvoveyv v Nee >
a . —-—— Predict the tradeoff
© Actions & timing i
Which opponent exposes a weakness? (5) Gerorsnoaee ~1.Grass Energy +1 Judge
Use the matrix to choose the next target Turn a loss into a specific, testable explanation
50 New decks added to the training pool ea
During the final weeks of the competition
© insert @ test © rerute
Hot-reload accepted decks into the live run. A/B against the parent on the same fixed agent An adversarial reviewer challenges the proposal
EXAMPLE TARGET WIN RATE . ,
B el CD Cardtext
Setstane = Training Parent 340% $5.6 a Does the interaction realy work?
Paws ee + +
Se <— continues vient 30.6% points © Deck legality
eet —_—_ Do the counts and restrictions hold?
—_ “ Improve the target Hold the broader field @ Premise
. " * be wilthe swop adress the weakness?
Live deck pool Accepted variant
Saved Judge experiment targeted gauntlet Reject broken ideas before spending games
```

### Metalab Nash Screenshot

- Original image: [07-Metalab-Nash-Screenshot.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/07-Metalab-Nash-Screenshot.png)
- Caption / alt text: Metalab Nash Screenshot
- Nearby article context: *Screenshot from my UI to iterate on the deck matrix and ladder preferences* The key uncertainty was whether matchups measured with my agent transferred to other teams. Looking at the games after the submission freeze, comparison against the final top 25 teams suggested the **matrix broadly captured matchup structure**. These averages include other teams’ submissions, so the differences can also occur due to worse piloting, yet its close on many of the matchups. ![deck matrix](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2F0f84178104d2e1381b8932f9ac76bcdf%2F16-matrix-transfer_light.png?generation=1789315315834478&alt=media) Every percentage in the participant table is measured from my Hydrapple submission’s perspective. Against Luca, I won 32.7% versus an expected 48.4%; against several lower-ranked Dragapult opponents, I won roughly 65–67% versu
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2F003ab16a8604a9da281b6aaeb6fc90a1%2Fmetalab_nash.png?generation=1789315295838292&alt=media

**OCR text (best effort):**

```text
+viewerr Final-Pick Meta Lab eckmat e>=7500, 5,440,000 episodes - field through farm 2026-08-12+ - 1417 sides @1150+, 398 @1200+
top 08-15  1200+now —«1150+now —*1200+week = L1.—S 2s GRE— Nash callbration off
FIELD MIXER — drag a share, the rest renormalize OUR DECKS VS THIS FIELD — win rate vs the mixed field
ene tcc ~—tcario 2208 Eee 556 195
hydrapple 5% nycrepple 2208 Ey 3 26
Pent) 0H iyerepple 1008 a sass
chen 88% pega 2206 EEE 531-66
Te
sees en 8 cay wor
lakazam 7204 EEE ; :
kangat —— ee
le-kanga 2208 Lh -
slowking om uate kang. 526-97
slowsanga | @ =n, ragapult 2x02 Es 51718
arboliva, a) 15% jamming zz02 Es 51300 19
crustie. 5% —tragaputt 02 EE 506 9-70
crustle-kg ————— 8.6% crustle mist EE 50.2 143
mamie <== = 2.3% rustle 1d07 Eee 601-115
slowsyurem © | @S eee,
hydrapple Id01 —EE 78-125
wea —<———, am
drag-blaz_ _—_—_—]oe]qooo=> 48%
+ kanga is the seltplay bind spot eal plots measured ~20pp stronger against us TWO-SLOT PAIRS — maxot the two ADAPTATION PRESSURE — what beats this field
(018). The calibration toggle applies all measured plot corrections (obs-pred on 228 of
‘our ladder games, shrunk by r/(n+20)) to our rows. 1. hydrapple Id03 + lucario zz04 55.6 ‘alakazam = 517
2. hydrapple 2208 + lucarlo 2204 556 dragjam —= 513
3, meganium 2206 + lucario 2204 ss “erapple = Su
lucario = 510
23. hydrapple Id03 + crustie mist 548
cexploitabily 1.7pp — 0 means no deck beats this field
gold = the report's recommended pair. Value =the beter (equilibrium). These win rates are fielded (so-play
deck’s win rate vs this field (your rank ides on your better picts both sides)
final.
step the field >, SERB
stop: dragapult 18.7-+16,6%, meganium 7.6-+8.7%
stop: dragapult 21.5-+18.7%, hydrapple 18.8-+17.2%%
stop: dragapult 25.8-121.5%, hydrapple 21.1-118.8%%
stop: dragapult 90.0-+25:9%, hydrapple 24.5-421.1%%
```

### deck matrix

- Original image: [08-deck-matrix.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/08-deck-matrix.png)
- Caption / alt text: deck matrix
- Nearby article context: Every percentage in the participant table is measured from my Hydrapple submission’s perspective. Against Luca, I won 32.7% versus an expected 48.4%; against several lower-ranked Dragapult opponents, I won roughly 65–67% versus an expected 48–50%. Results against similarly rated participants were generally closer to predictions, though small game counts makes it less conclusiveness.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2F0f84178104d2e1381b8932f9ac76bcdf%2F16-matrix-transfer_light.png?generation=1789315315834478&alt=media

**OCR text (best effort):**

```text
DECK FAMILIES « ALL TOP-25 AGENTS MY HYDRAPPLE vs PARTICIPANTS
Row beats column - expected upper left / observed lower right (%) Submission 55559155
Gi a a Ce aa aT a gl ma Participant - deck Expected My win rate App Final Elo moawesk
Dragapult ~ 51 51 53 70 42 48 49 46 53
Luca e 32.7%
syérapple | Meganium 54 7 a =a = Go B Wil = = Bee uit tammer 48.4% eee 15.7 1398.2 1338.9
yorapp 9 49 46 41 35 46 55 56 37 53
palsystem 72.7% 63.1% -9.6 1297.9 1259.7
38 40 37 43 72 32 Crustle / Kangaskhan 53/84
Slowking = 5
49 45 27 42 33 78 37 Unown Gradiant 50.0% 1280.5 1251.4
Hydrapple / Meganium
, 40 44 60 47 67 52 80 60 31 A 60.0%
Dragapult / Blaziken a7 59 55 ~ 55 57 50 54 56 57 Segapult J Hammer 44.4% soles +15.6 1266.2 1239.0
37 65 75 53 43 69 37 66 Petit Canard 64.7%
— 62.5% 42.2 1257.4 1226.7
Alakazam 30 65 73 45 53 yr | 51 Slowking 33/51
65 50 33 KawattaTaido 58.8% 69.0% +10.2 1229.6 1237.4
Crustle / Mist 58 54 43 — Slowking 49/71
LumenLiquidity 5 40.0% o
Crustle / K kh 69 63 48 57 _ Dragapult / Blaziken KEBEO 18/45, ess) Cee eRe
rustle / Kangaskhan 52 45 58 50 29 75 Rm 35.3%
y 50.0% " -14.7 1200.0 1168.6
40 29 57 31 36 45 Hydrapple / Meganium 6/17
Mega Kangaskhan _
9 9 51 44 67 | 47 y:,| 43 55 CE BUL ELIS 48.4% 64.7% +16.3 1195.3 1188.4
_ 49 45 28 40 63 64 .
Mega Lucario 54 63 | 44 79 57 ~ aero oe” insparce 44.4% 46.0% +2.4 1186.5 1197.0
i 9
Arboliva. > aS cS he BD — tiamK 50.0% 66.7% +16.7 1186.4 1178.1
47 47 63 49 45 Dragapult / Hammer 14/21
x ve o wo < es 2 s © & Preferred 213tubo 48.4% eam +16.3 1182.8 1172.2
ge ee w we Roa > es es eo & gap
Sy & SF . 2 : Y
& ws > Oo we cS we » * * kdcyberdude 38.5% 52.9% +14.5 1161.5 1198.8
50) oC oe Mega Lucario / Hariyama 9/17
MissingNo. 92.3%
= = =, CO Gap 220 pp . <30 games — Mirror omitted Sionenee 58.8% ae 433.5 1152.9 1146.8
2
A= ot d — d:-W/N= d
| Matrix numbers can also vary due to weaker piloting. observed — expectes ! my wins / decisive games
1-week mean: Aug 25-31, 2026 UTC
```

### Final deck 1: Hydrapple ex / Meganium + Forest of Vitality

- Original image: [09-Final-deck-1-Hydrapple-ex-Meganium-Forest-of-Vitality.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/09-Final-deck-1-Hydrapple-ex-Meganium-Forest-of-Vitality.png)
- Caption / alt text: Final deck 1: Hydrapple ex / Meganium + Forest of Vitality
- Nearby article context: The combination of Hydrapple ex, Teal Mask Ogerpon ex, Meganium and Forest of Vitality produce massive attack and energy additions, making this deck a versatile and aggresive mover. Support pokemon like Fezandipiti ex and Meowth ex help with getting the cards rapidly. Specific cards like Tapu Bulu is good against Crustle, while Judge is a hand disruptor countering draw heavy decks. ![Final deck 2: Crustle + Mist Energy](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2Fd1a918b572c9ec35dcc23725f1683ae8%2Fdeck_crustle_mist.png?generation=1789315355436470&alt=media) I went with Crustle for the Dragapult matchup, blocking damage from ex pokemmon, while Mist Energy protects the attached Pokémon from Phantom Dive’s damage counter placement. This made it an appealing bet against a field heavy on Dragapult. I was less certain about this second pick, choosin
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2F53b3785ca6a990eef9a58b7cb740ff27%2Fdeck_hydrapple_meganium.png?generation=1789315334704528&alt=media

**OCR text (best effort):**

```text
Hydrapple ex / Meganium + Forest of Vitality — final deck 1

Fad TA TN Tops Bis = 1400 ff >= Bayeet NY. If >=" Bayeet TN -10@ = Dain ry) a 200 Tiydrapple@z 2330 0) Frdraple 2 2390 0) =~ Messi TT-160.0 ff = Meg NTT. 160 0

G a Gen I @ — oy". (Pm i cay a CT. Ss Ca Ss <7, ah <7, ah

as SPP eas ea) ae ae De | ibe Wi, PENS Wi, PENS Bee | Se

Seung | Seung | Seung | Seung | Ukra Ball a Ukra Ball a Ukra Ball a Ukra Ball a a |
SS SS SS SS D D

= = = alo ao ao ao Dy ety

© © © XK a) =e AN EN EN —_—. _.
>>. (SEN. SW (GR aera aera aera ig ig 7), 7),

z we | 3 | 2a | 2a | 2s | ce
```

### Final deck 2: Crustle + Mist Energy

- Original image: [10-Final-deck-2-Crustle-Mist-Energy.png](graphics/01-strategy-Solution-writeup---Team-Unown-Gradiant---All-Decks-on-Hand/10-Final-deck-2-Crustle-Mist-Energy.png)
- Caption / alt text: Final deck 2: Crustle + Mist Energy
- Nearby article context: I went with Crustle for the Dragapult matchup, blocking damage from ex pokemmon, while Mist Energy protects the attached Pokémon from Phantom Dive’s damage counter placement. This made it an appealing bet against a field heavy on Dragapult. I was less certain about this second pick, choosing between Crustle and Mega Lucario ex. I had briefly tested both decks on the ladder and both had passed 1200 ELO, but I personally favoured Crustle. **Is the gameplay optimal?** Far from it. On the last day I doubted my latest checkpoints were overfitting on strong opponents and losing more to weaker opponents. **I chose to submit Crustle with a checkpoint trained upto 4.5B steps, as opposed to Hydrapple with 5.8B step checkpoint.** Post freeze analysis revealed this doubt was unfounded, I would have been better off submitting the Crustle deck with the final checkpoint. But the models do have some occ
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F3468635%2Fd1a918b572c9ec35dcc23725f1683ae8%2Fdeck_crustle_mist.png?generation=1789315355436470&alt=media

**OCR text (best effort):**

```text
Crustle + Mist Energy — final deck 2

ey SS (Se SS i wpsapinan 2300 ¢ i wpsapinan 2300 ¢ Se FES 6 ES

Khe)» =). Khe)» =). Khe)» =). Ka AG RE ere Se Sale. y

7 (MO \| MO | | — = Ss = ll 3

fe G2) he, Ge, Ga) se. Gs. Ga se. Gs... Gee. Ga ee. Ga)

VEEN VEN VEN =i =i =i =i IRE, IRE, Lit OE.
ww ww ww J ae I | hes I | ae HT | ae ¥ eA wh: aay)

CaP | i | 1 | Bs | oes Se y) J y) Y)

ee -Sae AS A SNe 7S yaaa” | Tae” ||

ReaD [ED (Ren Re | GN |
```

