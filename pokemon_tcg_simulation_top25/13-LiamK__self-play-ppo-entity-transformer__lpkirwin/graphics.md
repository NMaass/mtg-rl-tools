# Graphics index: LiamK (rank 13)

Method context: A 2.7M-parameter entity Transformer trained by pure self-play PPO, using one generalist across decks.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/liamk-ptcg-strategy-writeup

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/01-Cover-image.png)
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

- Original image: [02-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/02-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 1: model architecture.* The 2.7M-parameter model serves as both PPO actor and critic. It produces a state value, a categorical distribution over selection count, and option logits. The last two combine to determine the agent’s action. Model inputs are parsed from the engine’s JSON observation and enriched from two sources: * Static card/attack attributes loaded from the game engine. * Two (per-player) trackers remember known-but-hidden game state: each player’s own deck, revealed opponent cards, and a rolling buffer of 32 recent events. The encoded state is egocentric: the acting player is ‘self’ and the other player is the opponent (allowing the model to learn from both seats). A key design choice was the fixed 120-card array. I experimented with separate arrays for different card zones (deck, bench, etc.), but their heavily-variable sizes wasted computation on padded tokens. Th
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2Fed780b3db5408d2fabb26e23a340e92a%2Fmodel-architecture-diagram.png?generation=1789019365802057&alt=media

**OCR text (best effort):**

```text
State [1 token, width 375 — 192]
eeeee Turn/action count, once-per-turn flags, card counts Va lue/count heads
& in zones, current stadium, selection context (card, Only read the state token, not
effect, ...) the rest of the entities
156 x 192 Action decode
mw Summary [3 tokens, width 192] a 156x192 Value head Sample/choose K from the
© Normalized sums of three sets of tokens: options, ey es 4 Uy, x V(s), mover's count head, then do ordered
= own cards, known opponent cards YM point of view Plackett-Luce draws without
HY replacement from the
ce Yi, Self option logits
Bisite o Cards [120 tokens, width 165 — 192] Yi at. Count head
Immutable card/attack attributes, zone, role, owner, Ys p(K), K=0...192 .
Encoded in-play features (HP, damage, energy, status, ...), Wd 4 pre-norm layers, Chosen actions
PTCG game obs state placeholders for unknown opponent cards | | Y 6 heads, MLP ratio = 2
a 32 x 192 4
Raw JSON f th .
aw w= rome engine's Events [32 tokens, width 281 — 192] .
encoded into tensors. Perspective E ntity trun k OnaES
is egocentric (always from the Event type, owner, card, target, zone transition, Self -_ ? Option logits
mover's point of view) attack, HP/coin/status outcome, event ordering All entities go through four attn.
attn. layers of self-attention.
. . Learned embeddings distinguish 1 pre-norm layer, Cross-attention outputs
Options [S192 tokens, width 546 — 192] 2 pre-norm layers, different token types Q = options, and options are
Coy oO) Type, area, scalars, source/dest. cards, attack, card 6 heads, MLP ratio = 2 K = V = entities concatenated and
ID fallback. Unused tokens are padded/masked projected with an MLP
Card/event trackers Tokens Event pre-processing Cross-attention
Keep lists of own cards, Features are projected to a common token width before The event tokens go through two Option tokens attend to the
known opponent cards, and . . . wae .
ling buffer of tl the transformer trunk. Many categoricals use learned layers of causal self-attention (past contextualized entities (options
a rolling burrer of event logs embeddings. Options are variable length (1-192) events do not attend to future events) do not attend to each other)
```

### Inline image

- Original image: [03-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/03-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: Learned embeddings are used for categorical features. The tokens travel through a set of multi-head attention blocks: * Events pass through **2 causal self-attention layers**, preventing past events from observing future ones. This helps in situations where event order matters (e.g. if you place a card on top of your deck and then shuffle it, the placement event is invalidated). * State, summary, card, and event tokens (the ‘entity’ tokens) then share **4 self-attention layers**, allowing each token to use the full game state. The value and count heads read the updated global state token. * The options then query the entities in a **single cross-attention layer** to produce option logits. Cross-attention felt natural, as it answers the key question the agent faces each step: “given everything we know about the game state, which option is best?”. It also avoids option self-attention, whic
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F50122d7c8e76ded11a44c879b2653929%2Ftoken-types.png?generation=1789058667177460&alt=media

**OCR text (best effort):**

```text
Token type Contents (not exhaustive)

1 global state Turn/action count, once-per-turn flags, zone
counts, current stadium, selection context

3 summary Normalised sums of other tokens: own cards,
known opponent cards, available options

120 cards Static card/attack attributes, zone, role, owner,
and in-play HP, damage, energy and status;
placeholders for unknown opponent cards

32 events Type, owner, card, target, zone transition, attack,
HP/coin/status outcome, ordering

$192 options Type, zone, scalars, pointers to source and

(variable) destination cards, attack used
```

### Inline image

- Original image: [04-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/04-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 2: the training process.* I found these tactics helpful to break through training plateaus: * **Use mirror matches** for up to 20% of games (same deck on both sides). Otherwise, new decks often lost >95% of their initial matches and gained no useful training signal. * **Temporarily boost entropy for focus decks**. Slowking, for example, requires key setup moves that the model was not exploring. In these cases I would boost the entropy coefficient by ~10x, then anneal it back to its base level. This boost *only* applied to focus decks, not the broad distribution. * **Cap episode length** to combat stalling. Venusaur had problems with non-terminating episodes: it can make unlimited energy-shuffling moves, so can avoid losing by never finishing its turn. I capped episode length at 300 and gave the win to whichever player had taken *fewer* actions before the cap. Below is a chart I w
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2Fd719b4ddf361601a856f24d0f025805e%2Ftraining-process-diagram.png?generation=1789019344716229&alt=media

**OCR text (best effort):**

```text
; Internal and external sources
Deck performance in used in training
improvement over time
. . CPU workers Shared buffer
Meta Kaggle + API calls Training distribution is 7 — ~~ - Collection: fort = 1..32-----,
collect decks used in the half 'focus' decks (1-4 f
competition, especially decks) and half a broad | O— CPU workers step envs —[> | .
decks played by high- distribution of expected | : 0 ; Evaluation
ranking teams and decks opponents (~300 decks) | GPU learner acts 1 Learner plays ~18K
that frequently beat my ; SSosooSoSeo eee ese eesesoo5 oF episodes vs. teacher
past submissions Focus decks chosen ~ —- Update: 1 epoch. minibatch 1.024 - — using decks drawn from
based on observed / ees aN , a the training distribution. ClaboveO |——® Promote learner to teacher
Limitless weaknesses: tough I e Calculate signed GAE and PPO loss |
Decks that perf d archetype matchups or | ¢ Compute teacher option/count logits + value | Episodes scheduled in Cl contains O |——?® Keep learner + teacher
nllh “ pene external-vs-internal | e Calculate PPO objective: PPO loss + value '! 2x2 blocks with decks
ae nex — performance gaps. | loss + teacher anchor + entropy boost ; and seats swapped to Cl below 0 —- Discard learner
ourmaments |» Shuffle — minibatches — backprop — Adam ; reduce noise. Calculate
. . 8 block-weighted 95%
Builder experiments Si ------------------’ oe ee i.
confidence interval.
Using LLMs and the Results used
model's value function P = 24 workers to inform future
to create new decks B = 72 envs per worker The goal of evaluation was to determine curricula
T = 32 steps per update whether the model had improved as a pilot
Focus decks could optionally have One update: PxBxT = 55,296 transitions of meron’ oes woe Sieoten nis
their entropy loss boosted and then Throughput: ~5,000 steps (~30 episodes) per second use of the broader deck distribution.
annealed over the training cycle,
encouraging the model to explore
```

### Inline image

- Original image: [05-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/05-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 3: external vs. internal strength.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F66ae5f29bf37b658e791742aaa59838e%2Finternal-external-deck-strength.png?generation=1789019273228690&alt=media

**OCR text (best effort):**

```text
External ceiling versus internal policy strength
DegeAiSHP internal percentile
o igh external strength / undertrained
1 | indertrained gap
ther
a a x. nf O 0s
: = og § oe ae °
. OB oo g nw Oe OM
B - 5p Ga Oo O © o¢ °
E Oo C4 0.2
e Oo é o
t Oo
a
5° Oo ~02
:
o
o
External p99 strength
```

### Inline image

- Original image: [06-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/06-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 4: deck archetypes (color = energy mix).* I used these visualizations to explore archetype strengths/weaknesses using both internal and external performance data. Below, bubbles are color-coded based on an Alakazam deck’s expected win rate against every other archetype. The Alakazam cluster is on the far right (win-rate 50% by definition). Dragapult decks are at the bottom, colored red because Alakazam does poorly against Dragapult. Grass decks are on the left, in green because Alakazam reliably beats them. ![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F4fd6f69245bb7ece709821eaeac3cbbc%2Fdeck-space-akzm-win-rate.png?generation=1789019249994635&alt=media) *Figure 5: deck archetypes (color = Alakazam's expected win-rate).* Based on analyses like this, I submitted two decks for the final evaluation period: 1. A **Dragapult** deck with Ch
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F8f60a947dab03f60530f73aae6aad1f8%2Fdeck-space-color.png?generation=1789019257580118&alt=media

**OCR text (best effort):**

```text
mix-014 geometry - Energy mix
°° @
Meg AD crusie
; w
e
Teal ig@
°
e
10 e a) ass ex
@? e Mega Strmie ex, Mega Frosiassex @
~ e oad a. e e Fennd esac
8 Team Race Herts Tem Raa SS of e
3 e Oymtia's Garchomp e's roserde
zg Maga iQ Hasyare . e
Bo ce lg — . 0
: * e x
N's Zoroar a e
eg He
-10
-30 -20 -10 0 10 20 30
Edit-distance MDS 1
+ decks ©) focal deck
```

### Inline image

- Original image: [07-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/07-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 5: deck archetypes (color = Alakazam's expected win-rate).* Based on analyses like this, I submitted two decks for the final evaluation period: 1. A **Dragapult** deck with Chi-Yu. 1. Given the volatility of the leaderboard, I wanted one conservative pick: a consistently-strong previous submission. 2. The metagame was trending towards Dragapult; not unexpected, since Dragapult was so dominant in [in-person tournaments](https://limitlesstcg.com/decks?time=all&type=all&format=TEF-POR&region=all&division=all). 3. This Chi-Yu variant tested better locally against the Grass/Slowpoke decks also gaining ground on the leaderboard. Chi-Yu adds a Fire-vs-Grass advantage and can remove key stadiums like Academy at Night. Versus more common Dragapult decks used in the competition, this deck included TR's Watchtower to disrupt opponents' Dudunsparce engines. 2. An **Alakazam** deck. 1. A tact
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F4fd6f69245bb7ece709821eaeac3cbbc%2Fdeck-space-akzm-win-rate.png?generation=1789019249994635&alt=media

**OCR text (best effort):**

```text
mix-014 geometry - Selected archetype vs each archetype
focal/candidate
win rate
. @ CD) as
~ ®
© ~
Teal Mas L
“6
10 ° ses ae son
a Team Rockat = wo ax on, e
: iaboor@Tin ry )
z © wy = a cine e
a lant Mega Lu: Hariyama e e 50%
3 0 Mega Kangoo ing Bo x 5
fi SO)
e e ® @
woes “SS oe)
-10 -
SU
40%
. Cn
35%
-30 -20 -10 ° 10 20 30
Edit-distance MDS 1
* unsupported - supported ©) focal deck
```

### Inline image

- Original image: [08-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/08-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: **Alakazam deck:** ![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F42606d973780ae077a0ec706f0e85a34%2FAkzm.png?generation=1789019231640133&alt=media)
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F5d652d1667b8a39bd364d0be395e7017%2FPult.png?generation=1789019214253630&alt=media

**OCR text (best effort):**

```text
Dex, ARM |S Fezandipitiex #.210C ss MeowthG? s/w 170 * I aie Chi-Yu 2110@ fh ieee Munkidori 2110® fy Drakloak 290@ ff sieDreepy ~70@ ff ie Budew 308
pe . v= — Z Wea ae (ox = ~ . 7
Vesa, NAG pty. NF ya A re | . | a ee sige @
we Ok, Nw \ VAALED Al: Fin Ree ey ae OC) aw
La Qe ee Te > <*/e 1 a Se x) ee AE WP. I \ a)
ee 25 Se cS), | 7] Ree a igs nt gs| ! : ere,
f2ane femme, ea ie ae. | cease | He ere, [po um * sates
ME roth ——— = x Pier — ——— a. + eg c=. = Dice manna Ou Eee aenrtion apn LD cance atest ena “Beware eee ca
7 — TTS) (as EFS) (FS ETS) Fs EFS) (Fs iaitINEE) sciamaitINEE) scLamaanitAINEE)
p Buddy-Buddy Poffin Night Stretcher Crushing Hammer Ultra Ball Poké Pad Boss's Orders ‘cove Xerosic’s Machinations
\ E ao, Bl i a A id a eo (ewe F ] 4S <j 7
scdanltBAINER) sama BAINER) ETS) TS) aS) (ae SD) a) ae ae)
Crispin Judge Lillie’s Determination Jamming Tower Team Rocket's Watchtower Basic & Energy @ ff Basic © Energy @ Ff Basic @ Energy ry
bY ©. ZA Ate i ag \
```

### Inline image

- Original image: [09-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/09-Inline-image.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F42606d973780ae077a0ec706f0e85a34%2FAkzm.png?generation=1789019231640133&alt=media

**OCR text (best effort):**

```text
pec Makazam 140 Biruteett tte Ong  Dudunsparce 140 *)| fh y= Kadabra 80 = Dunsparce ~70 *)| i geeecAbra "500 “ TRAINER,
(& oventl = ASS (3 BE ed (dy a cami ay Rare Candy
Se toa SSO oe 16 pan CA5
Pon VN | ee ee | as Ce
aa Caen as F i, —~ Di a 9-7 <5 3 a aX. ey
AY a ag ee } co aS Ee ‘
gecmeecerremennecas: ll eee mageteareenete Gecemenmmtmcccstmss I etwas mimrere| BB trdng races 2), | =e
ae SN COCO cul 4 BOS iy o Ble sy 30 BO ta 2 cei noeg ie
Poker for exh | te Yampa | E =
TE i a oC
ie oa | = =
Ph | ae > 4 > 7 : M 4 won
Hilda Dawn Battle Cage Basic © Energy E) Enriching Energy CB Telepathic © Energy ©
ain Oe ta a ie 4 Ky \
— ag fi ; (nx =| F ° q .
Nes ba & IY,
```

### Inline image

- Original image: [10-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/10-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: Below is a time series of each submission's score. ![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F26ecfa4a48f70a5c1cb58547d23c1c95%2Frating-trajectories.png?generation=1789019182387177&alt=media) *Figure 6: leaderboard score per submission.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F7daa27b13620b95f25b159b9550c3862%2Fsubmission-table.png?generation=1789019127356480&alt=media

**OCR text (best effort):**

```text
fete "| nscrson | Oe |_sekweneoe | Fe | soe [sone | se
ID (model version) played score score

[2o26-06-12 | 38468070 | fi-r10-1082000 | ai boaescsdee [__Alkezem/Dudunsparce | 69 [1122 tos_| 1121 |
[2026.00-18 | ssaasen0 | fi117-0097000 | gk_12Fbacas68 | Mega Lucario ex/SoFock/ Heriama | a8 | v0ae | 1038 | 999 _|
```

### Inline image

- Original image: [11-Inline-image.png](graphics/01-strategy-Liam-K---PTCG-strategy-writeup/11-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: *Figure 6: leaderboard score per submission.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1030546%2F26ecfa4a48f70a5c1cb58547d23c1c95%2Frating-trajectories.png?generation=1789019182387177&alt=media

**OCR text (best effort):**

```text
Every submitted deck's rating over its life
1250
1200 '
&
2
&
©
fs 1050
1000
=== Dragapult ex / Munkidori === Team Rocket's Spidops / Team Rocket's Mimikyu
m= Alakazafn / Dudunsparce === Mega Lucario ex / Solrock / Hariyama (variant 1)
950 === Dudunsparce / Mega Lopufny ex === Mega Lucario ex / Solrock / Hariyama (variant 2)
=—= Munkidori / Marnie's Grinjmsnarl ex === Slowking / Mega Kangaskhan ex
=== Teal Mask Ogerpon ex / Hydrapple ex === Mega Starmie ex / Mega Froslass ex / Cinderace
900 === |Viega Kangaskhan ex / Crustle
S IS) yy i) ry) > a \ a SS) yy
ot 7 os 7 wr awe awe wr aw awe wer awe we
sie er ot Sie Sig Sig Sig sig sr wr ot
Episode time (UTC)
```

