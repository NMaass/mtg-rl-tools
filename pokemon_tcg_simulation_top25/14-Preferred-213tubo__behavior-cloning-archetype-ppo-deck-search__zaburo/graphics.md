# Graphics index: Preferred 213tubo (rank 14)

Method context: Behavior cloning, archetype expert league PPO distilled to a generalist, single-deck PPO, then public-information search for guaranteed wins.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1785817601057

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-14th-Place-Solution/01-Cover-image.png)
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

### Figure 1: three-stage pipeline

- Original image: [02-Figure-1-three-stage-pipeline.png](graphics/01-strategy-14th-Place-Solution/02-Figure-1-three-stage-pipeline.png)
- Caption / alt text: Figure 1: three-stage pipeline
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F0156040dd32747165d1fb800c74aebd2%2Ffig01_overview.png?generation=1789327590145378&alt=media

**OCR text (best effort):**

```text
From Replays to Deck Specialists
1) Behavioral Cloning (2) Archetype Expert League Deck Selection 5) Single-Deck Specialization
Sides 16 archetypes * 79 deck lists ~ Top-100 LB archetype shares | & Frozen Stage-2 experts
hd rays Archetyp if] 16 opponent archetypes
1 _™ EB _| Both player perspectives | || A. Archetype-specific PPO = boppenett yp
fe oo Final rating >1050 Lacan Expert po ose | > o> & &...
pscinel hays ss ener | ys Sample i pa Leaderboard metagame | 4 [=] d= = q =
i Replay record (one decision) | (PaVey opponents @r@o@.. | —— ii
all | | SGA, | | Internal matchup evaluation | vs Vs
ereenen eit @ a yst Gercal sens | © 117M generialist from Stage 2B aoe
H H (®) (@) “> @N@)@X@)--: # Same policy on both sides Initialized from
| Legal actions [a] [e] [| ost \d (=) GY Preatavaws ] elale ae 117M generialist
H . 16M experts ——aw ch = eA SS
Chosen action S G PPO update Promote improvements ss ert. | WL fol)
Jos learning B. Soft-label distillation 22 {>
Expertrollouts Full action distributions in S : (117M specialist | 117M specialist
S (rom A) : ee = Two at ae GS PPO update | *) PPO update
(aD) Initialize 1 State ao || jai (a) fe} (7) | wee Dragapult ex-+Shaymin  Slowking
S pict 4 “| & al - Ga Dragana ex | Slowking | |
47) a L i - TTA <I + Shaymin | | Lethal Search Deploy
16M BCpolicy faiencnenaet = ie al Ay | ae NP Gy Dek oly
A Pans aes and deck changes | Bie ea | & Lid haces | (ca ee Ye ——— [>]
inch protection ize race ewe les - .
fo Initialization for 117M specialists : i J State {© cated aD Play
```

### Figure 2: model architecture

- Original image: [03-Figure-2-model-architecture.png](graphics/01-strategy-14th-Place-Solution/03-Figure-2-model-architecture.png)
- Caption / alt text: Figure 2: model architecture
- Nearby article context: A Pokémon TCG state is a set of variable-length collections, so we encode it as typed tokens: game root, players, every Pokémon/hand/discard entity, attachments, active modifiers and effect frames, rule-relevant turn facts, cards the opponent has revealed, and one token per legal option. A per-card **CardProgram encoder** turns each card definition (attacks, abilities, costs) into a semantic vector, which each card token carries. The joint encoder applies global self-attention plus a sparse relation mixer over typed edges (attachment, evolution, source/target). The **action decoder** picks option tokens until STOP, handling decisions like "attack → target → number of counters". The value head reads the root token. Both model sizes share this design: 16 million parameters (d=192, 4 encoder + 2 decoder layers) for BC and archetype experts, and 117 million (d=512, 10 + 3 layers) for the gen
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F7accb8a825d133eb3356d6fd7ea98a84%2Ffig02_model_overview.png?generation=1789327657266889&alt=media

**OCR text (best effort):**

```text
Card-aware Transformer Policy & Value Network
Design hypothesis Inspired by The Bitter Lesson and scaling laws, our policy uses DSL-based card representations, message passing and Transformers
Encode structure. Learn strategy. | toreduce reliance on handcrafted strategic features. We hypothesize that more data, compute and model capacity can improve play.
° ° °
@ Input & Token Design © Joint Transformer | © Action & Value
A. Card knowledge (static) State + legal option tokens Autoregressive policy
Tokens from one card definition one token sed a Encoded memo! Selected prefix
al (@)] (mu) (@) (O] - Le | = goes. alltbangiem lontencoder Seed re
ame state tol 2gal option tokens.
Car efiton Card Attack/ Grey fect” Target mgt (from current decision) (current decision) iGG..o06... GS -.
| engine OSL properties ability cost area condition
Semantic embedding cache Joint encoder Action decoder
Depends only on card definitions 8 117M configuration - d = 512 - 8 heads lycra veessaenitin
| CardProgram Transformer pe a a Pali] _ Emeoderblock =
self-attention + relation mixing (a) (Aj Ky ase) Input token states X € R"*4 | Score legal options + STOP
Card aot Pryy Rect [ae Norm a) Gr a, le eT,
L (attack / ability) ay | - decoder query | encoded legal options
eS Eoaoaqoa_000=—= ( Eattention )( ion Mi: 7) (fr t prefix) | (from encode )
Be Current decision (dynamic) [ees ee een | Rete Me ry ae Al go
| Typed token examples a a GIGBBOAGS eee! rreevoution ca eae — J
Feature | Roo | GAME_ROOT peste @ x10 ‘ append
L @ hoes iter a > ROO | J BSN Host “evohtion layers Selection mask —
| (Gra entity = — —— 4 moa nD fale] IE subject no repeats - selection limits
F HP /damage/ | Cache lookup: Feat 4 Select q
' Zi a
| Fates =. = = 1 Ce) + residual at J YA c
cnweyja/ [Celine of Fete | (ET ricer Sen)
Legal options Given ee .
| Geld soer [ijt (ses, DS = Resa ats Value estimate
ENEIE 0 ee EE) || (eee ee " Game-root representation
f ‘Aso: player / selection roots, deck entries, modifiers, } aL memory "| Vv(s)
Sane ss | ae ence) Weed +> eget
Nt eu G@ GE ; Contextualzed state tokens [| __Contextualzed legal option tokens
```

### Figure 3: BC data volume and diversity by rating filter

- Original image: [04-Figure-3-BC-data-volume-and-diversity-by-rating-filter.png](graphics/01-strategy-14th-Place-Solution/04-Figure-3-BC-data-volume-and-diversity-by-rating-filter.png)
- Caption / alt text: Figure 3: BC data volume and diversity by rating filter
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F89ddaf3a8df0e400e36dc1ddf64dca30%2Ffig03_bc_data.png?generation=1789327724603054&alt=media

**OCR text (best effort):**

```text
a Replay coverage b Archetype diversity
July 7—August 10, 2026 - both perspectives Replay perspectives - same rating filter
=
c 329.1 =>
S x 6 5.34
ra : 5.04
= 4.31 4.39
o ®
® a
2 > 4
% 200 177.1 ®
® &
o. S
a O
ot 92.2 Zo
> 100 5
a ®
= 30.9 = Not
o r 6.2 reported
None 21000 21050 21100 21150 21200 None 21000 21050 21100 21150 21200
Minimum final submission rating Minimum final submission rating
Selected 21050: 53.8% of replay perspectives retained; 14.1M encoded decisions.
Other measured encoded decisions: 21100 7.3M - 21150 2.4M - 21200 0.5M.
Measured separately: 177,057 replay perspectives; 176,879 encoded perspectives.
Diversity uses replay archetype shares; the 21200 share distribution was not supplied.
```

### Figure 4: Stage-3 training against the frozen expert pool and head-to-head ablation

- Original image: [05-Figure-4-Stage-3-training-against-the-frozen-expert-pool-and-head-to-head-ablation.png](graphics/01-strategy-14th-Place-Solution/05-Figure-4-Stage-3-training-against-the-frozen-expert-pool-and-head-to-head-ablation.png)
- Caption / alt text: Figure 4: Stage-3 training against the frozen expert pool and head-to-head ablation
- Nearby article context: Both PPO stages used the same settings: 256 environments × 128 steps per GPU, minibatch 512–1024 per GPU, 4 epochs, clip 0.2, terminal reward ±1 only (γ = 1, λ = 0.99), opponents act greedily, and the opponent's turns are skipped as one macro transition. We used the following settings to stabilize training: - **Reference KL (0.005) to the last-best policy**, which is replaced only when a 1,600-game evaluation (100 per archetype) improves macro win rate by more than 3 pp. - **Target-KL early stopping (0.01)** per update. - **Low learning rates (Slowking 1e-5; Shaymin 5e-6, AdamW, warm-up + cosine)** to limit the size of PPO updates. Global batch size also mattered. We tuned per-GPU batches to maximize throughput within memory limits, then increased the global batch through more GPUs or gradient accumulation. With other settings fixed, a 4x batch improved both learning stability and macro 
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F44be8bfda3fb36345ebb225f2a48bcaa%2Ffig14_stage3.png?generation=1789327791284215&alt=media

**OCR text (best effort):**

```text
Learning and single-deck specialization
a Learning against the frozen expert pool
785 : Dragapult ex + Shaymin : 79.3
80 . .! 64 V100s - pretrained Dragapult specialist : oe ee"
ga ig
~ 75.3 ——_—_.—" . : 76.4
£& 70 a :
© = : :
S69 So | Slowking
° . 32 V100s - initialized from generalist
= 0 : Submitted : Submitted
47.6 : 650 : 1,600
40 : :
0 500 1000 1500 2000
PPO updates
16 archetypes, equally weighted; 32,768 rollout steps per GPU per update.
Learning rates: Slowking 1e-5; Shaymin 5e-6. Dashed: beyond the submitted checkpoint.
Shaymin's last evaluation is at 600 updates; its submitted checkpoint is at 650.
Head-to-head on identical decks
Both models play the named deck. Bars show the first-named model's score.
b Dragapult ex + Shaymin c Slowking
Expert vs. BC ESN 68.5 94.2
274-126-0 |! 377-23-0 |
Generalist vs. CNN 54.2 NE: (92.2
217-183-0 | 367-29-4 ;
Generalist vs. Expert [BH | 41.0 ee | 41.1
164-236-0 |} 163-234-3 }
Specialist vs. Generalist [NE 74.2 Fc rl 82.4
297-103-0 329-70-1
Specialist vs. Expert [NE 65.2 a 70.5
261-139-0 | 280-116-4 |
Specialist vs.3C NE: = = 76.5 | 98.9
306-94-0 | 395—4-1 |
0 50 100 0 50 100
Game score (%) Game score (%)
Each comparison: 400 games / 200 seat-swapped seed pairs; error bars: approximate 95% Cl.
Score = (wins + 0.5 x draws) / games; greedy policies without lethal search.
BC / Expert: 16M; Generalist / Specialist: 117M. Below bars: wins—losses—draws.
```

### Figure 5: PPO learning with the baseline batch size (green) and a 4x larger batch (orange)

- Original image: [06-Figure-5-PPO-learning-with-the-baseline-batch-size-green-and-a-4x-larger-batch-orange.png](graphics/01-strategy-14th-Place-Solution/06-Figure-5-PPO-learning-with-the-baseline-batch-size-green-and-a-4x-larger-batch-orange.png)
- Caption / alt text: Figure 5: PPO learning with the baseline batch size (green) and a 4x larger batch (orange)
- Nearby article context: On V100s (no FlashAttention 2 or bf16) we trained with xFormers attention, fp16 and Liger fused RMSNorm/SwiGLU kernels, which make a 117M PPO update step 1.4× faster with 28% less peak memory. Profiling-driven changes to the PPO loop gave 2.2× end-to-end throughput on one V100 for an early prototype.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F10df7b528796bfe899edbd555319d09a%2Ffig15_batchsize_comp.png?generation=1789327836104211&alt=media

**OCR text (best effort):**

```text
eval/learning_vs_opponent/win_rate_macro © Fu:
J eee
oe 4 at [oi
| | eee
n/a
“ Z|
a 7} | | ft tt
[Tt yf

0 200~«OOS~*~«ROS*«OSSC«OOOSC«OSC« a
```

### Figure 6: lethal checker flow and offline verification

- Original image: [07-Figure-6-lethal-checker-flow-and-offline-verification.png](graphics/01-strategy-14th-Place-Solution/07-Figure-6-lethal-checker-flow-and-offline-verification.png)
- Caption / alt text: Figure 6: lethal checker flow and offline verification
- Nearby article context: Before every non-forced decision on our turn, a native search looks for a **guaranteed** win (all prizes, or the opponent's board wiped) using public information only. Hidden cards are opaque symbols, coin flips and the opponent's replies are treated as worst case, and the budget is 1,000 ms / 250k states / depth 96. The search needs no value function because it only checks whether a win is guaranteed. When it finds a proof, the agent takes the next certified action; otherwise the policy plays as usual. We chose it over value-guided search after one-ply re-ranking with the value head lowered win rate. We re-ran the exact shipped library on all 230,024 own decisions of the evaluation period. Whenever the checker found a proof, the recorded action matched the next certified action **100%**. This decision-level agreement did not ensure completion of every winning sequence: the checker recom
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2Fd427dc07712a087a76c7d585fd768bdf%2Ffig04_lethal.png?generation=1789327860558169&alt=media

**OCR text (best effort):**

```text
a Lethal proof search
Non-forced decisions on our turn
Verified proof
Public-information search Play certified action
Observation Unknown cards stay opaque
Legal options Worst-case coins and replies
1s - 250k states - depth 96 No verified proof
Transformer policy
Forced moves bypass search. Certificates are re-verified before use.
Mean search time when proven: Dragapult + Shaymin 20 ms; Slowking 142 ms.
b Same-turn conversion
Offli : 2,822 final- issi : i t te.
ffline replay: 2,822 final-submission games; earlier cohorts are separate Won / turns
<3 prizes remaining
5 submissions
250 ms search budget
1000 ms search budget
1000 ms search budget
0 25 50 75 100
Same-turn conversion (%)
Converted = won on the same turn a proof was found. Multiple turns may come from one game.
Checkpoints and opponent pools differ; these cohorts do not measure a causal search effect.
```

### Figure 7: two certified lethal lines from the evaluation period

- Original image: [08-Figure-7-two-certified-lethal-lines-from-the-evaluation-period.png](graphics/01-strategy-14th-Place-Solution/08-Figure-7-two-certified-lethal-lines-from-the-evaluation-period.png)
- Caption / alt text: Figure 7: two certified lethal lines from the evaluation period
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2Ff5d93e08716628454bb3384196d45eae%2Ffig13_lethal_example.png?generation=1789327882967582&alt=media

**OCR text (best effort):**

```text
Example A: Dragapult + Shaymin, certified same-turn win Example B: Slowking, 6 prizes left, full 8-step line
Episode 94957666, turn 13. Own prizes left 6, opponent 3. Proof: 5 ms, 20 Episode 95153802, turn 4. Own prizes left 6, opponent 6. Proof: 100 ms, 114
states, 20-step line (first 10 steps shown). Recorded actions matched the states. Recorded actions matched the certified line step by step.
certified actions whenever a proof was available.
1. Main: [15] ability Munkidori #112 1. Main: [9] evolve Slowpoke #162 into Slowking #163
2. RemoveDamageCounter: [0] card Dragapult ex #121 2. Main: [5] attach Telepath Psychic Energy #19 to Slowking #163
3. RemoveDamageCounterCount: [2] number 3 3. Main: [3] ability Academy at Night #1248
4. DamageCounter: [4] card Dragapult ex #121 4. ToDeck: [5] card Telepath Psychic Energy #19
5. ToHand: [0] card unknown-card -> [1] card unknown-card 5. Main: [4] retreat
6. Main: [8] attach Basic {D} Energy #7 to Meowth ex #1071 6. Switch: [3] card Slowking #163
7. Main: [1] play Boss's Orders #1182 7. Main: [4] attack Super Psy Bolt #214
8. Switch: [1] card Meowth ex #1071 8. ToHand: [0] card unknown-card
9. Main: [5] retreat
10. DiscardEnergy: [0] energy on Meowth ex #1071
```

### Figure 8: leaderboard metagame vs. opponents actually faced

- Original image: [09-Figure-8-leaderboard-metagame-vs.-opponents-actually-faced.png](graphics/01-strategy-14th-Place-Solution/09-Figure-8-leaderboard-metagame-vs.-opponents-actually-faced.png)
- Caption / alt text: Figure 8: leaderboard metagame vs. opponents actually faced
- Nearby article context: Based on this estimated metagame, we submitted two decks: Dragapult ex and Slowking. Slowking was the more straightforward pick — it holds favorable matchups against most of the top archetypes, including Dragapult ex itself, making it a natural fit for a rating-based leaderboard dominated by those decks. Dragapult ex required more tuning. We picked it because it has no severely unfavorable matchup except Crustle, and it wins consistently against decks like Alakazam and Marnie's Grimmsnarl ex. Among top-ranked Dragapult ex decks, the Crushing Hammer variant was dominant, so we also adopted the Crushing Hammer build to avoid being at a disadvantage in the mirror. (We also tested a Dusknoir + Dragapult ex build, but it could not achieve a positive win rate against the Crushing Hammer variant.) One remaining weakness was the Slowking matchup — as our own choice of Slowking suggests, we expec
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2Fd4a191b84b19bc579afa887d320e5a77%2Ffig06_meta.png?generation=1789327909004814&alt=media

**OCR text (best effort):**

```text
a Before the deadline b Evaluation opponents
Top-100 LB team—deck pairs 2,822 games - 17-31 Aug
Dragapult ex TS 29.0 eC te
Hydrapple ex [TT 16.0 NN ‘5-2
Slowking NN 12.0 Da ‘9-6
Mega Lopunny ex [I 10.0 Mjs.0
Alakazam (9.0 a 84
Marnie's Grimmsnarl ex [I 9.0 1.2
Mega Lucario ex [ij 4.0 m3.
Festival Lead [ij 4.0 13
Crustle [ij 3.0 yy 4.0
Ogerpon fj 2.0 mu 47
Other / unclassified [fj 2.0 yyy 7.4
0 10 20 30 0 10 20 30
Share (%) Share (%)
Evaluation variants (% of all games)
Dragapult ex: 28.24 - Dragapult ex + Shaymin: 3.15
Slowking + M-Kangaskhan: 10.91 - Slowking + Clefairy ex: 8.68
Alakazam: 3.44 - Alakazam + Shaymin: 4.93
2026 - LB: 16 Aug, ranked by submission score; evaluation: 17-31 Aug.
Tech variants combined; Other retains families below 2% in both pools and unclassified games.
```

### Figure 9: one-card swap test

- Original image: [10-Figure-9-one-card-swap-test.png](graphics/01-strategy-14th-Place-Solution/10-Figure-9-one-card-swap-test.png)
- Caption / alt text: Figure 9: one-card swap test
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2Fa723c3db84ec3efaa8d4ba19542ee098%2Ffig07_shaymin_swap.png?generation=1789327936821561&alt=media

**OCR text (best effort):**

```text
Standard list —Crushing Hammer —Ultra Ball +Shaymin
= (no Shaymin) = +Shaymin = (submitted)
a One-card swap
80
65.5 63.5
60 S25 55.5
_ 51.5 $2.5 49.9
xf = —_ lhl ALD WW ep ypnn nnn ~ TTT FEB —— a
L
w 40
=
=
20 | 7.0
0 L
~& oN @ s+ Aw i. s+ st s+ 9
RS Ro RS e* Ss S & RG ae 0° >
ww No Se) Re) > 8 Sg & < $ on)
Ne) re oO ke) ¥ iS) ey Ss SS & <
i) Re ss sw ~~ -) & SR Y ¥
ss » ws RS VV & ©
& ot o? x NZ
& »
O
Q
Same 117M generalist on both sides - 200 games per opponent and variant
Submitted — standard list: Slowking +18.0 pp; all 10 decks +1.05 pp.
Win rate = wins / games, including draws in the denominator.
```

### Dragapult ex + Shaymin decklist

- Original image: [11-Dragapult-ex-Shaymin-decklist.png](graphics/01-strategy-14th-Place-Solution/11-Dragapult-ex-Shaymin-decklist.png)
- Caption / alt text: Dragapult ex + Shaymin decklist
- Nearby article context: **Slowking** (Mega Kangaskhan build, 60 cards). ![Slowking decklist](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F0a4d0f0898897058f1add4da2a6d6a1c%2Fdeck2_slowking.png?generation=1789327972938867&alt=media)
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F566dd205b777cce9ec8dbc0def7fd68e%2Fdeck1_dragapult_shaymin.png?generation=1789327955236884&alt=media

**OCR text (best effort):**

```text
“=Dreepy »70@ 9 Drakloak Y 90@ (pee Dragapukee F260 4 ple ota ~1108 — EG Fezandipitiex 7.210 | Gemltonuted a0") — Ea .20e

| rare Cg — =, iit) seal iaeee 5 le nee Sy). A es ayers
SE VENE | Te ye Ne : ie > | RK: \ SS | eo Pr ite rae

i Ye a FZ } i ge Vee 6: ow vi as we
‘, a rp ‘other card on the bottom of your deck. eS a “we | of your Pokémon to | of your opponent's Pokémoc Serpent yc st ies m " sn 1 Flip che Srp i han ie forse cone | Poktmon. (Pokémon @X. Pokémon K etc. have Rule Boxes.)
eo Dragon Headbutt 70 jane oa ‘ je” Mind Bend ag Boos Cruel Arrow i= ee Tua ‘ ol ** ‘Smash Kick 30

x 4 1D:119 | x 4 1D:120 x 1 1D:140 |

item, - TRAINER) | item, - TRAINER) (irom, — TRAINER) (ai:0m, — TRAINER) (oicom, — TRAINER (fice a xcs nein TRAINER) (a: —- TRAINSR)
Buddy-Buddy Poffin Crushing Hammer Ultra Ball Poké Pad Night Stretcher Unfair Stamp: Lillie’s Determination Boss’s Orders Corbeaw

3  : Se - —_ Ela ER 3 S En | Z(H. e p +8 t— > =

oa. ~ RNAS Ee a} || @ (se > = Bese

Ei | Seer a ba 7 F

q aE Aq H YE HE Al

x 4 1D:10869 x 4 1D:11209 x 3 1D:1121]} x 4 1D:11529 x 2 1D:1097]} x 1 1D:1080} x 4 1D:1227}} x 3 1D:1182

Suen y TRAINER) - TRAINER) (o5v2000t~ mag TRAINER) (p52: may TRAINER (nosic Kreraeg ENERGY) (oosic Kner KumGNERG) (oBeslc 60st ates Qe ENERG%)

Crispin Judge Dawn Jamming Tower Basic & Energy @® Basic © Energy © Basic @ Energy ry

x 3 1D:1198 x 1 1D:12139} x 1 1D:1231}}x 2 1D:1246) x 4 1D:2 — x 2 ID:7
```

### Slowking decklist

- Original image: [12-Slowking-decklist.png](graphics/01-strategy-14th-Place-Solution/12-Slowking-decklist.png)
- Caption / alt text: Slowking decklist
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F0a4d0f0898897058f1add4da2a6d6a1c%2Fdeck2_slowking.png?generation=1789327972938867&alt=media

**OCR text (best effort):**

```text
pesos ~80© Ax %.120© ‘eeckyurem 1300 a 30) (= Latiasae a) - ane dure 21808 — AL
a | | Saeece ie. i. AMT w AY eee oy ICG
v i q d Wy A] oy, Ps a : - ee | —— \ « an
™ ¥r bai SE al evs Sf ed ee | Pare, xen | Vee fe th
aaeaienial socindeataneiiaaihdi >. eas | ETE y FLT —— — pre ne
@* Seek Inspiratic at F p| ee Nie r) I: 80 3 Ts 130
gee vo [mame eaesehinatlse TT nanacrecontol 2008) | gg re + Tron Jxecercamtersa Peas Fntade STM 7 fee e a cu sving 250) 1 tenes
x 2 1D:144 | x 2 1D:184 } x 1 1D:115 | x 1 1D:224
a Eezandlpit ex 210) ai ee eo: Night stretcher —_ UtraBal | Poké Pad |) Te |!) Prime Catcher
PARA \ dome Va wor CA 7 SS ae ee) |= ar ee EG it~ 9)
N . eH | iy = Ree _ ar —~a E E ak . ER: cy &§ a =]
C08 alt arora, fh OD oy | Sateen | ee | HE i N
x1 1D:140 | x 4 1D:1097§ x 4 1D:1121 x 4 1D:1152§ x 3 1D:1146§ x 1 1D:1123} x 1 I1D:1088
— Se a a a = rr ne eer = nn ees
fgStadiurn, wii TRAINER) \(45up 7000 ye TRAINGR)) \(45u220%t? neyo TRAINERY) \(451PP07te iy TRAINER) \(4517705! 0 sy Cue TRAINGR:) | Special 02rd yiga. ENERGY) | B28! 20 Diy eneRGy)
Academy at Night Ciphermaniac’s Codebrealnes Lillie’s Determination Colress’s Tenacity Hilda Telepathic © Energy © | Basic © Energy ©
: i oe ee Et oore! | Be ayes! ERY Vy
meg! an. >), (FN cig ie tue i ee Y/ \
x 4 1D:1248]}x 4 1D:1188] x 4 1D:12279} x 1 1D:1194}x 1 1D:12259} x 4 1D:19 |
```

### Figure 10: complementary matchups

- Original image: [13-Figure-10-complementary-matchups.png](graphics/01-strategy-14th-Place-Solution/13-Figure-10-complementary-matchups.png)
- Caption / alt text: Figure 10: complementary matchups
- Nearby article context: Among 60 submissions from the final top-30 teams, our Dragapult has the family's best Slowking + Kangaskhan result (88% vs. a pooled 60%) and our Slowking the best Hydrapple result (66% vs. 55%); both are average or below in mirrors and against Crustle (Figure 11). ![Figure 11: comparison with same-archetype top-30 submissions](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F8318de77bcce7dc7d7f37cc07c9386d7%2Ffig11_peers.png?generation=1789328015164314&alt=media) Win rates going first vs. second were 58.0% / 56.4% for Dragapult and 58.5% / 53.5% for Slowking (both agents choose to go first when allowed, like 98% of leaderboard agents). Time: median 88 s / 69 s of 600 s, max decision 23 s, one timeout in 2,822 games. Daily win rates ranged from 52% to 66%.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F6480414324a05d54cf369411b8d4a29c%2Ffig10_complementary.png?generation=1789327994002594&alt=media

**OCR text (best effort):**

```text
@ Dragapult ex + Shaymin ® Slowking
n n
a Complementary matchups Dragapult Slowking
Slowking + M-Kangaskhan 49.0 = @ 88.5 165 143
Ogerpon 23.5 u—______|_e 59.4 64 68
Alakazam + Shaymin 38.3 oo 65.8 79 60
Alakazam 55.9 u————e 73.7 38 59
Slowking + Clefairy ex 39.8 nie 54.5 132 113
Dragapult ex + Shaymin 36.8 od 39.2 | 51 38
Dragapult ex 46.2 os 54.4 400 397
1
Mega Lopunny ex | 64.9 e———_m 77.6 37 49
Hydrapple ex 50.0 ¢——1 65.4 230 217
Mega Lucario ex ! 65.9 e————_m 81.8 44 44
Crustle 40.8 o—\—s 57.8 49 64
Sylveon 13.8 ee 70.8 29 24
0 25 50 75 100
Win rate (%)
Evaluation games - 17-31 Aug 2026 - rows with >40 games combined and both agents present
Win rate = wins / games, including draws in the denominator. Agents had different match schedules.
```

### Figure 11: comparison with same-archetype top-30 submissions

- Original image: [14-Figure-11-comparison-with-same-archetype-top-30-submissions.png](graphics/01-strategy-14th-Place-Solution/14-Figure-11-comparison-with-same-archetype-top-30-submissions.png)
- Caption / alt text: Figure 11: comparison with same-archetype top-30 submissions
- Nearby article context: Win rates going first vs. second were 58.0% / 56.4% for Dragapult and 58.5% / 53.5% for Slowking (both agents choose to go first when allowed, like 98% of leaderboard agents). Time: median 88 s / 69 s of 600 s, max decision 23 s, one timeout in 2,822 games. Daily win rates ranged from 52% to 66%.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F8318de77bcce7dc7d7f37cc07c9386d7%2Ffig11_peers.png?generation=1789328015164314&alt=media

**OCR text (best effort):**

```text
a Dragapult ex + Shaymin b Slowking
20 other same-family submissions 15 other same-family submissions
100 88.8 Mm Ours 100 fm Ours
: li Pooled peers i Pooled peers
93.7 78.6
se 7s se 66.1 _
D> 59.5 59.4 = ~ 69.7
g 54.5 65.0 54.9 554 7.4
9 51.4 503 9 =, —
50 - -W=---s2 3 - ---- i ----=- ® 50 -- “e- ---------54.9)7 555 Socsaaaa
: = ox) Fe 9 39.5 49.3 36.0
é 40.8 &
30) ¢ 23.5
: ; I !
0 0
OO @, S GC fF st xX o om a et s
KE Margy KP KK eS SEK SE
SF WAS A BO NS SR ce) S) SR s RNAS) OY R95
SP OOO LS eS sr OR Soh SF oe ?
we of Ww Ss RS) gS MoO , KS
> x @ >
¥ SS SS
x x
n Ours 165 132 64 38 230 400 49 n Ours 217 49 38 397 143 68
nPeers 2,234 2,478 1,044 611 3,656 7,006 1,522 n Peers 3,152 929 792 5,816 1,953 697
Game score = (wins + 0.5 x draws) / games. Peer scores pool all recorded games.
Same-family peers from top-30 teams; selected matchups with different opponents and match times.
```

### Figure 12: prize-lead curves and game length

- Original image: [15-Figure-12-prize-lead-curves-and-game-length.png](graphics/01-strategy-14th-Place-Solution/15-Figure-12-prize-lead-curves-and-game-length.png)
- Caption / alt text: Figure 12: prize-lead curves and game length
- Nearby article context: Slowking builds its lead by turn 6, Dragapult only after turn 8. Dragapult lost by decking out in 56 of its 611 losses (9%), almost all against the stall decks Sylveon (25) and Crustle (22), at a median 33 turns. Slowking's most common losing state is one own prize remaining, and it converts only 46% of games that are tied at turn 8 versus Dragapult's 63%.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F6958652%2F8e845508c0905a8a9426fa02c0b37b1f%2Ffig12_dynamics.png?generation=1789328034251809&alt=media

**OCR text (best effort):**

```text
—— Dragapult ex + Shaymin —— Slowking -—— Win -—-— Loss
a Prize progression b Dragapult + Shaymin
Games still in progress - n = 60 per point Game length - non-wins include draws
350 Ee Win
° Non-win
300
xe)
5 1 250 56 deck-out losses
wn 4 0,
N @ 200 y Z 9.2% of all 611 losses
a a Vy Z Sylveon 25 - Crustle 22
S 0 . o 150 Z Vy Median: 33 turns
® N ~N Ce ¢ - Z Z%
Ss NO UN es Lec $e Z Y,
SC y 100 Z Z
: _ 50 g Y y
a i WY
L)
0 5 10 15 20 <8 9-12 13-16 17-20 21-30 231
Turn Game length (turns)
Prize curves are grouped by final outcome; the set of surviving games changes with turn.
```

