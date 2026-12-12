# Graphics index: やる気元気ミワハルキ (rank 8)

Method context: Behavior cloning followed by large-scale PPO self-play and six matchup specialists.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/8th-place-solution-yaruki-genki-miwa-haruki

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/01-Cover-image.png)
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

### Submitted deck

- Original image: [02-Submitted-deck.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/02-Submitted-deck.png)
- Caption / alt text: Submitted deck
- Nearby article context: **Figure 1 | Submitted deck: 19 Pokémon, 32 Trainers, and 9 Energy cards.** Dragapult's 320 HP and lack of Weakness help limit opposing knockouts. Phantom Dive deals 200 damage to the Active Pokémon and distributes 6 damage counters across the Bench. Repeated attacks can take down high-HP Pokémon while accumulating Bench damage, or knock out multiple low-HP Pokémon. These routes to efficient Prize exchanges make target selection and damage-counter allocation central policy decisions. Our support cards serve 3 objectives: disruption, attack support, and comeback routes (Table 1). **Table 1 | Support-card roles.** | Objective | Key cards | Role | |---|---|---| | Deny opposing Prizes | Unfair Stamp, Judge, Crushing Hammer, Budew | Disrupt hands or Energy and restrict Item use. | | Improve Prize-taking | Crispin, Meowth ex, Risky Ruins, Munkidori, Boss's Orders | Maintain attacks, place or m
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F48bc05f24925a5ccc4d1d0e2846e910f%2Ffigure_01_submitted_deck.png?generation=1789319190676045&alt=media

**OCR text (best effort):**

```text
Pokémon : 19
FDrasepitcte 30S, > Drakiak 90 Drees Dunsparce 70%) “Dudunsparce 2140 ® ee
ce ANNE ged ' 3 Sis TO
BA x3 a x4 = =, a | ae x1
Dragapult ex Drakloak Dreepy Dunsparce Dudunsparce Budew
ge ATS ae fs
px Roe 4 ey
Feceremcersee i ee SO
Sea X2 pes x1 =e x1 ee x1
Munkidori Fezandipiti ex Meowth ex Moltres
Trainers - 32
Lillie’s Boss's Orders Crispin Judge Buddy-Buddy Ultra Ball
Determination Poffin
Poké Pad Crushing Hammer Night Stretcher Risky Ruins Unfair Stamp
Energy -9
Ci | Kacommn il a)
x4 x3 x2
Fire Energy Psychic Energy Darkness Energy
```

### Evolution and damage-counter strategy

- Original image: [03-Evolution-and-damage-counter-strategy.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/03-Evolution-and-damage-counter-strategy.png)
- Caption / alt text: Evolution and damage-counter strategy
- Nearby article context: **Figure 2 | Dragapult's attack and support interactions. Card conditions apply, including Darkness Energy for Munkidori.** Crispin helps meet Phantom Dive's Fire–Psychic Energy requirement: Ultra Ball can find Meowth ex, whose Ability searches for Crispin. Together with normal attachment, Crispin can power an unenergized Dragapult in 1 turn (Figure 3). Crushing Hammer removes opposing Energy on a successful coin flip, helping delay attacks and protect Dragapult from one-hit knockouts. ![Attack resources and disruption](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F69395a42463782e584beb7fe7b49ac25%2Ffigure_03_energy_and_disruption.png?generation=1789319239308982&alt=media) **Figure 3 | Search, Energy supply, and disruption, subject to each card's use conditions.** Moltres addresses the Hydrapple ex and Raging Bolt ex matchups that challenged us 
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F5233667207346afd30a0a0d98cacc712%2Ffigure_02_damage_counter_strategy.png?generation=1789319219667446&alt=media

**OCR text (best effort):**

```text
Fee Prarie S Phantom Dive
— ea,
Evolve wy < Evolve len rh ‘i & 200 damage fe) 1 .
Ey. ye Ne pponent's Active “|
-—-—- ea — >» (mea aus —".
{ pe switch
Dreepy Drakloak 5A :
an Dragapult ex 60 damage (6 x 10)
Recon Directive 320 HP /no Weakness
Look at 2; keep 1 i
i. Distribute on the Bench Opponent's Bench
20 damage
To a new opposing Basic
hpi it 20 damage BY ae Up to 30 damage ' ' |
— ‘our Pokémon fells NS
——— Damage counters jas _
= Heal the same amount
Risky Ruins Munkidori Boss's Orders
Non-Darkness Basic enters either Bench Bring a damaged target into the Active Spot
```

### Attack resources and disruption

- Original image: [04-Attack-resources-and-disruption.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/04-Attack-resources-and-disruption.png)
- Caption / alt text: Attack resources and disruption
- Nearby article context: **Figure 3 | Search, Energy supply, and disruption, subject to each card's use conditions.** Moltres addresses the Hydrapple ex and Raging Bolt ex matchups that challenged us on the leaderboard. For 1 Fire Energy, it deals 110 damage to Pokémon ex, or 220 against Fire-weak Teal Mask Ogerpon ex. Taking 2 Prizes while conceding 1 provides a comeback route when Dragapult is being knocked out in 1 attack (Figure 4). ![Moltres damage thresholds and Prize exchanges](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2Fb5d2cab2d0043e33a6aa376f5264257c%2Ffigure_04_moltres_prize_exchange.png?generation=1789319260688159&alt=media) **Figure 4 | Moltres's damage thresholds and Prize exchanges. The attack counts assume the depicted single knockouts.** Evolving Drakloak into Dragapult ex trades Recon Directive's draw for offense. We therefore included 1 Dunsparce an
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F69395a42463782e584beb7fe7b49ac25%2Ffigure_03_energy_and_disruption.png?generation=1789319239308982&alt=media

**OCR text (best effort):**

```text
Ready to attack in one turn
-—— Attach Energy directly
— =r ® Fag een O,
S| Find Pokémon silt « Wee Find Supporter |e h i BS aN wre
a SSeS | = 5 . \
ae po “eo | ————e ‘4
a — /
“= ="
Ultra Ball Meowth ex Crispin 4 y ee -
Dragapult ex
. . Fire + Psychic
Energy to hand — normal attachment
Delay your opponent's next attack
Remove Energy Disrupt the hand Block Items
50%: discard 1 Energy oe Stamp: you 5 cards, Itchy Pollen:
Delay the next attack — opponent 2 cards no Items next turn
— = = Judge: each player 4 cards
Crushing Hammer Unfair Stamp Judge Budew
```

### Moltres damage thresholds and Prize exchanges

- Original image: [05-Moltres-damage-thresholds-and-Prize-exchanges.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/05-Moltres-damage-thresholds-and-Prize-exchanges.png)
- Caption / alt text: Moltres damage thresholds and Prize exchanges
- Nearby article context: **Figure 4 | Moltres's damage thresholds and Prize exchanges. The attack counts assume the depicted single knockouts.** Evolving Drakloak into Dragapult ex trades Recon Directive's draw for offense. We therefore included 1 Dunsparce and 1 Dudunsparce, its evolved form, to maintain access to disruption and attack resources. Run Away Draw draws 3 cards, then shuffles both Pokémon back into the deck. This frees Bench space for attackers or support Pokémon and lets search Items rebuild the draw engine after setup (Figure 5). ![Draw and Bench reuse](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2Fe501d95229b3bc45ec1002196f894a7f%2Ffigure_05_draw_and_bench.png?generation=1789319288682406&alt=media) **Figure 5 | Dudunsparce sustains draw and frees Bench space; support Abilities retain their use conditions.** The subsequent 2026 World Championships contex
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2Fb5d2cab2d0043e33a6aa376f5264257c%2Ffigure_04_moltres_prize_exchange.png?generation=1789319260688159&alt=media

**OCR text (best effort):**

```text
= nb,
ac = ZG
St Fire 110 x 2 = 220 > Knock Out Se
h Fire Weakness - 210 HP (
’ aa
Moltres Teal Mask Ogerpon ex
Give up 1 Prize Take 2 Prizes
110 damage vs. Pokémon ex
sey = ‘Fire Ki ee wim
»—s 4 A: La. EK ®
a =
= Dragapult ex Mega Kangaskhan ex
Moltres 110 + 200 + 10 = 320 > KO 110 + 200 = 310 = 300 HP ~ KO
Phantom Dive + Munkidori / Risky Ruins Phantom Dive
Take 2 Prizes Take 3 Prizes
Prize-race effect
Opponent takes meee +2 Paws 42 SWE 42
2 Prizes per KO Gee 2 total Gms 4 total Qe 6 reached 3 attacks
Insert a Se +2 +1 SE +2 Se +2 4 attacks
1-Prize attacker @mee 2 total 3 total @ee 5 total Gee 6 reached
```

### Draw and Bench reuse

- Original image: [06-Draw-and-Bench-reuse.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/06-Draw-and-Bench-reuse.png)
- Caption / alt text: Draw and Bench reuse
- Nearby article context: **Figure 5 | Dudunsparce sustains draw and frees Bench space; support Abilities retain their use conditions.** The subsequent 2026 World Championships contextualized these choices: champion Andrew Hedrick used 1 Dunsparce, 1 Dudunsparce, and 4 Crushing Hammer, while semifinalist Brent Tonisson included Moltres. Figure 6 compares their lists with ours using the [official decklists](https://www.pokemon.com/us/play-pokemon/worlds/2026/tcg-masters/). ![Comparison with Worlds decklists](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F76f38544cb07900e87fa329ec44c0a7a%2Ffigure_06_worlds_deck_comparison.png?generation=1789319322129790&alt=media) **Figure 6 | Our submission and 2 successful Worlds lists.**
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2Fe501d95229b3bc45ec1002196f894a7f%2Ffigure_05_draw_and_bench.png?generation=1789319288682406&alt=media

**OCR text (best effort):**

```text
-70 #) sneparce 140 #)
F PS = = Search Evolve Run Away Draw | Draw 3 cards
a = ES x. ——— Return Dudunsparce to deck
——— x = =e i Free 1 Bench slot
Buddy-Buddy Poké Pad —_Ultra Ball ae Ean
Poffin a Dunsparce Dudunsparce j
' i
L------------------. Return the Evolution stack and attached cards; search again later. --------------+
re Use the freed Bench slot
— Attack support = Rebuild the hand Next Evolution line
D ins < Munkidori: move counters pe ee ee) = Meowth ex: find a Supporter Dreepy > Drakloak
= Moltres: 110 vs. Pokémon ex Bee | Fezandipiti ex: draw 3 — Dragapult ex
Munkidori = Moltres Meowth ex Fezandipiti ex Dreepy
Pee] Lillie's Determination Night Stretcher le By Fire + Psychic: attack
ai Refresh the hand: 6 cards «Recover 1 Pokémon or Basic A i A Fire: Moltres
= (8 with all 6 Prizes remaining) : Energy from the discard pile Darkness: Munkidori
```

### Comparison with Worlds decklists

- Original image: [07-Comparison-with-Worlds-decklists.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/07-Comparison-with-Worlds-decklists.png)
- Caption / alt text: Comparison with Worlds decklists
- Nearby article context: **Figure 6 | Our submission and 2 successful Worlds lists.**
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F76f38544cb07900e87fa329ec44c0a7a%2Ffigure_06_worlds_deck_comparison.png?generation=1789319322129790&alt=media

**OCR text (best effort):**

```text
Our submission Andrew Hedrick Brent Tonisson
60 cards 2026 Worlds - Champion 2026 Worlds : Top 4
Pokémon - 19 Pokémon - 19 Pokémon - 18
Dragapult ex Drakloal Dreepy Dunsparce | | Dudunsparce Dragapult ex Drakloal Dreepy Dunsparce | | Dudunsparce Dragapultex Drakloa Dreepy Dunsparce | | Dudunsparce
See | Se fe! “Ke | Ws pa Sag) eo
a —se A iu = ——— a = = = Sas " = ————
x2 — x1 ees x1 x1 x2 =—— Es] a] ae x4 i — x1
Budew Munkidori Fezandipiti ex Meowth ex Budew Munkidori Fezandipiti ex Meowth ex Moltres Budew Munkidori Fezandipiti ex Meowth ex
Trainers - 32 Trainers - 32 Trainers - 34
t ¥e$ ts Bae eke) rcs tees AR
Lillie’s Boss's fs Crispin Judge Rosa's Lillie's Boss's i Crispin Judge Rosa's Lillie’s Boss's & Crispin Judge Rosa's
Determination Encouragement Determination Encouragement Determination Encouragement
4 J a " ~ y™ ef i a ‘) RI ~ Pr», fd j ae " 4 ii * ij Pr»,
| | ~ 2) ear. 2) >i ( | ~ ie a > | i | _ | y ia oc} <
iC aS Ss oe @& S| i | Ss ES @ =: | i | ia | 2. |
=O =¢ —@ ee 54 —@ —e = EO ee 4 =< =O <2 BQ ee 4 =
Buddy.Bu vy Ultra Bal Poké Pai rushing Hamme Night Stretcher Buddy Bu ly Ultra Ba Poké Pa ‘rushing Hamme Night Stretcher Buddy Bu ly Ultra Ba Poké Pai rushing Hammer Night Stretcher
Poffin Poffin Poffin
es < 7 Ee ee LIE | oes < Lee |
—o | == a a
Risky Ruins Unfair Stamp Special Red Card Risky Ruins. Unfair Stamp Special Red Card Risky Ruins Unfair Stamp Special Red Card
Energy -9 Energy -9 Energy -8
=F = >
@ @ O
_ - -—— >x3 x3
Fire Energy Psychic Energy Darkness Energy Fire Energy Psychic Energy Darkness Energy FireEnergy Psychic Energy Darkness Energy
```

### figure7a encode

- Original image: [08-figure7a-encode.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/08-figure7a-encode.png)
- Caption / alt text: figure7a encode
- Nearby article context: **Figure 7a | Encode. Matching connector labels denote the same information across panels.** **Compare candidates** (Figure 7b) initializes candidate representations from their source/target card vectors in H, candidate attributes, and context, inspired by AlphaStar's explicit entity and action-argument representations [[1]](https://www.nature.com/articles/s41586-019-1724-z). Candidate representations pass through 3 blocks combining candidate-to-card cross-attention [[2]](https://proceedings.mlr.press/v202/ma23e.html), relation-aware candidate self-attention, and an FFN. Shared sources or targets modify attention weights and messages: attaching the same Fire Energy to Dragapult or Moltres creates 2 candidates sharing a source. ![figure7b compare](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2Fdee23319aa7f553a7a4ae2d8ada74090%2Ffigure_07b_compare_
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F959398436fdf470d3c8d74cf0ba3a970%2Ffigure_07a_encode.png?generation=1789319338268785&alt=media

**OCR text (best effort):**

```text
3.23M parameters Card / pooled / candidate vectors: 128-dim
BB Card features BB Context + state Bl initial candidates I Refined candidates
Encode Policy: game actions + PPO
Observed cards Enhanced cards
Owner X zone
Dragapultex = Moltres Dragapult
— 1) Catto sues
Ow
a: cag . one wner
_« Card embedding (eT . . Self Global summary
es eee | +childmean | pooling me Gee 7] Pooling | i
he — vol MLP hidden 256 MLP hidden 256 MLP hidden S12
oltres
Active Bench Self - bench Coal
Psychic attached COLT I
| Fire
Fie “hand Bo) “en
State and history
Card IDs - HP - zones - attachments Counts - deck - public context
Per-card representations State encoder
output 128
Owner + zone lookup Owner lookup
History GRU
Last 8 own actions - hidden 128
ei z[owner(i), zone(i)] plowner(i)] t
Dragapult Psychic Moltres Fire
wes |" foo) foes) foe a) —r
Card memory H Shared context
```

### figure7b compare

- Original image: [09-figure7b-compare.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/09-figure7b-compare.png)
- Caption / alt text: figure7b compare
- Nearby article context: **Figure 7b | Compare candidates: 3 blocks, 4 attention heads, width 128.** **Select** (Figure 7c) separates cardinality from contents [[3]](https://arxiv.org/abs/1611.08998). The count head uses pre-comparison candidate representations and context to predict k within the current request's bounds. Refined candidate representations determine the contents. An unordered size-k set receives the sum of its candidate scores as its log-score; dynamic programming computes its normalized probability exactly, avoiding enumeration of selection orders for PPO. Ordered selection instead uses a GRU to update the selection state after each chosen candidate, leaving candidate representations fixed. It makes k selections without replacement or a termination token. The policy returns selected IDs; PPO uses the joint count/content log-probability and a value estimate from context and refined candidate repr
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2Fdee23319aa7f553a7a4ae2d8ada74090%2Ffigure_07b_compare_candidates.png?generation=1789319358424956&alt=media

**OCR text (best effort):**

```text
Shared context
Card memory H
Compare candidates Policy: game actions + PPO
Candidate refinement block x3
Cross-Attention 4 heads X 32-dim
cl: Attach Fire to Dragapult Cards in H
— type + features 1 °
re Seg . 1 @i + fete Read card + ()— [|
C) eS Gather H+ MLP Candidates c2 ee °©« @ e - memory
Source Target } = oe Circle area = weight
[_Saterhitoy —]-+( Contextfusion }»[a] =
c2: Attach Fire to Moltres Relation-Aware Self-Attention 4 heads X 32-dim
— type + features Candidates Refined
cl e r ) e
®) — Gather H+MLP . Use candidate () FFN ()
O es Candidates a © ° ° relations ~ ve2562128 | 7
Source Target cl 2 wee Circle area = weight oe
[_saterhitoy —]-+( contextfusion }>[“2]
cl and c2 share the same Fire Energy
c3, C4, °°° More legal candidates [|
Shared context Initial candidates Refined candidates
```

### figure7c select

- Original image: [10-figure7c-select.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/10-figure7c-select.png)
- Caption / alt text: figure7c select
- Nearby article context: **Figure 7c | Select. Shading and attention weights are illustrative.**
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F90e199275cf8730bcc596fc1ce7840f9%2Ffigure_07c_select.png?generation=1789319375316143&alt=media

**OCR text (best effort):**

```text
Shared context
Initial candidates Refined candidates
Select Policy: game actions + PPO
p(k) Current request selects one branch
Count head —> Choose count k ----,
MLP hidden 256 |
| k choices for this request
Y y
ORDERED / SINGLE - GRU sequence UNORDERED : set selection
k picks - no repeats
Initial selection state
°-—___________> Pick next candidate
Select a set of k
Selected
Updated Exact-k distribution - no GRU
selection state
GRU: update state
Vv Vv
Return choices
OoOd GAME ENGINE
0 i O Apply selected choices
PPO training signals
Selection log-prob.
log p(k)
Joint log-probability Value head > V
384 12831
log p(k) + log p(selection | k)
Value loss - advantage baseline
```

### Validation performance during architecture development

- Original image: [11-Validation-performance-during-architecture-development.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/11-Validation-performance-during-architecture-development.png)
- Caption / alt text: Validation performance during architecture development
- Nearby article context: **Figure 8 | Development milestones on the same validation games. Left: joint NLL. Right: candidate top-1 on non-forced single selections, independent of count prediction. Seed aggregation and numerical precision differ; adjacent changes are not isolated causal effects.** **Table 3 | Retained refinements, in plot order.** | Refinement | Change | |---|---| | Read relevant cards | Candidates retrieve observed card information through cross-attention. | | Compare candidates | Self-attention incorporates information from other candidates. | | Mark shared cards | Candidate relationships modify attention weights and messages. | | Distinguish attacks | Add a learned embedding for each attack alongside its numeric ID. | | Track deck and Prize counts | Track how many copies of each card remain in the deck and Prizes, and whether those counts are known exactly. |
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F0672659e5de5ca1cf28570af73640226%2Ffigure_08_architecture_bc_validation.png?generation=1789319391377641&alt=media

**OCR text (best effort):**

```text
Validation performance across adopted refinements
Negative Log-Likelihood (NLL) ¥ top-1 4
0.20 0.185910 97.54% 98%
0.18 730% ©
97%
0.16
0.137405 Not recorded
0.14 95.51% 96%
0.12 94.81%
9X
0.104645 0.101200 95%
0.10
0.081999
94%
0.08 93.49% 0.072713
0.06 93%
Baseline + Read relevant + Compare candidates + Mark shared + Separate embeddings + Track own-deck
observed cards with each other sources and targets for each attack card counts
```

### Generalist training

- Original image: [12-Generalist-training.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/12-Generalist-training.png)
- Caption / alt text: Generalist training
- Nearby article context: **Figure 9 | Generalist training. The displayed deck and current/past opponent mixture illustrate a configuration; these choices varied across training stages.**
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F2f7873b421ad28160a7dd07d8a51b1a3%2Ffigure_09_generalist_training.png?generation=1789319408454279&alt=media

**OCR text (best effort):**

```text
General RL: learn through diverse self-play
1) Initialize with BC 2) Play diverse opponents 3} Learn and repeat
Sample an opponent deck Opponent policy Past checkpoints
a °. 2.
50% By replay frequency __ 3 : $ . e oe $ S
. G \ F Keep repeated records le ogo ogo
:—_ 50% B k Current Past 2 w ©
oh ® By deck type 25% 75%
Uniform type > variant
Publi \ Rule-b 4 ' Sample one mode per update
ublic replays Rule-based agen ee a, save
| We Ee Keep current data Actor-critic PPO
Behavior cloning CNwS 3 pall @rmoaGnET
(BC) I =~ ae = Bee Actor
= SiS el & &
a= Rollouts  W v o Po o Lo
lear 5h ——  cment — 0-S%0 +08 %0
° e}/efje} a — x past ogo critic ogo
B08 1 lel To) feel © Eaes| Nee| {e\ e e \
3 y “oO i} ft J |. — ee Lo oO Oo Ww Updated
licy Or+2
Current policy 6: c > v x policy 6
‘y ‘
ye Ne + Entropy bonus
| y ao. ~~.
Learner - fixed Dragapult deck
Update current policy
```

### Exploration with an entropy bonus

- Original image: [13-Exploration-with-an-entropy-bonus.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/13-Exploration-with-an-entropy-bonus.png)
- Caption / alt text: Exploration with an entropy bonus
- Nearby article context: **Figure 10 | Entropy-bonus annealing. The decreasing coefficient represents the training strategy; landscapes and trajectories are schematic.**
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2Fce0ef2c17d93abab9b30d1e2e5ec32bb%2Ffigure_10_entropy_bonus.png?generation=1789319424061870&alt=media

**OCR text (best effort):**

```text
Entropy regularization during self-play
An entropy bonus encourages the policy to keep trying alternative actions.
Hills: return ¢e* Dots: sampled play —~  \ Curves: probability of play
@ Early learning @ Learning from outcomes © Late learning
Lower return Higher return
No entropy ~~ a a
bonus y mA uv ~
= > >
ee lM 7 Ge
Limited alternatives Early concentration Lower-return play
Stronger bonus Reduce the bonus Weaker bonus
With entropy — y . a J \
bonus Pa “A . . .
— > >
Broader exploration Learn promising choices Concentrate on stronger play
```

### Proficiency across 25 decks

- Caption / alt text: No caption supplied
- Download issue: 400 Client Error: Bad Request for url: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2Fe4622759129ea4aa7901040265990fcc%2Fimage%20(3

**OCR text:** no readable text detected.

### Matchup specialization and policy routing

- Original image: [15-Matchup-specialization-and-policy-routing.png](graphics/01-strategy-8th-Place-Solution-Yaruki-Genki-Miwa-Haruki-Generalist-to-Specialist-PPO/15-Matchup-specialization-and-policy-routing.png)
- Caption / alt text: Matchup specialization and policy routing
- Nearby article context: **Figure 12 | Specialist training and routing, schematically. Deployment uses a default policy and 6 matchup specialists, all playing the submitted Dragapult deck.**
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6624777%2F62ecd47bcafebbfe0556dfd4d99cddb8%2Ffigure_12_specialist_training.png?generation=1789319453651920&alt=media

**OCR text (best effort):**

```text
Matchup specialization and policy routing
Strengthen weak i g A P 8 8 — 6 — 6 — 6 e Train Dragapult
opponent policies first oo fo > PPO OPO OOo OOO | gap
AR ooo 0 Oo 0 OOo 8 Oo against them
When needed - e.g. Slowking vn ° o o o
Opponent policy Trained opponents - fixed checkpoints
1) Specialize for selected matchups 2 } Select a policy at inference
Target matchups Matchup-focused PPO Specialists
Learner - Dragapult deck Observed opponent cards
cd pe Gassl Soe
_ = ooo
Crustle DIES —> | PPO > 2 ase) Example: the Alakazam line
° ce}
‘ °
7 N: vs Crustle {
Matchup recognition
~~? Supported matchup Other / unknown
gor Alakazam Die — | PPO | > ome o8-0 a=
u ‘ ° OOO OO
iy ri fo} ne;
General PS vs Alakazam ogo ogo
olic’ -
p y Matching specialist General policy
Copy weights
Se
ce > 4 One selected policy
= ° wh ° if
= — PPO —?0-- 0
Raging Bolt BES e I]
i Q
vs Raging Bolt
Play the Dragapult deck
```

