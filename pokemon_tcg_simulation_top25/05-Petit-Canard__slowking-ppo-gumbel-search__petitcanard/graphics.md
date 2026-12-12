# Graphics index: Petit Canard (rank 5)

Method context: Slowking deck with self-play PPO, matchup training, and Gumbel-based test-time search.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787069823045

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-The-Deck-Is-Half-the-Game/01-Cover-image.png)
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

- Original image: [02-Inline-image.png](graphics/01-strategy-The-Deck-Is-Half-the-Game/02-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: ***
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21645846%2Fe2ea818408fbab50e7b13672e33f5836%2Ff2_architecture.png?generation=1787582352687556&alt=media

**OCR text (best effort):**

```text
OKEMON TCG AI BATTLE
@ Encoding a card every card, anywhere eo The whole net 5,584,268 parameters
card_emb(id) - 96 rs) card_static(id) - 88 MY BOARD - THEIR BOARD MY HAND OTHER CARD ZONES ADDITIONAL INFORMATION
learned frozen — HP - type - weakness - attacks 18 slots - Active + 8 bench each Kcards both discards - revealed_piles - deck_top - stadium context embacarcoasking
board_scalars - deck_energy
slot_enc card_enc card_enc
B- x18, same weights A-xK A-same weights
+segment_emb - board | hand
card_enc - 256
os multi-head attention + feed-forward
18 board tokens + K hand tokens, one sequence
B | Encoding a board slot all18 slots, both seats |
card_enc card_enc card_enc slot_scalars
the card - 256 its evolution - 256 its tools, mean-pooled - 256 54 board_tok - 18 hand_tok - K
CONCATENATE — 2702 NUMBERS DESCRIBING RIGHT NOW
slot_enc - 256 pooled board - 768 pooled hand - 256 my discard - 256 their discard - 256 revealed_piles - 192
deck_top - 288 stadium - 256 board_scalars - 54 deck_energy «24 context_emb - 96 card_enc(card_asking) - 256

oe Glossary _emb learned - _static frozen - _scalars live numbers v

name dim whatitis

card_emb 96 learned, one row per card; off-pool cards share one UNKNOWN row

card_static 88 frozenprinted facts — HP, type, weakness, retreat, both attacks

attack_static 18 frozen facts of the oneattack an option names

evolution —  frozenindex table: a card — the strongest thing it can become

context_emb 96 whatis being asked — "discard for cost", "pick a target" ... state . ] 092 ONE ROW PER LEGAL OPTION

opt_type_emb 96 thekind of action — play, attack, ability, retreat ... 18 kinds

opt_scalars 8 this one option — its number ("draw 2" vs "draw 5"), its condition

stop_query 890 onelearned vector: the "take no more" row of a multi-pick

pick_state 258 mid multi-pick — what! have already taken, pooled, and how many value MLP policy MLP

slot_scalars 54 one Pokémonin play — HP, energy, status, tool, Active, whose side .

board_scalars 54 theturn— prizes, zone counts, has my supporter been played ...

deck_energy 24 energy stillin my deck and prizes, by type ee ee

4 1
segment_emb 96x2 twolearned vectors: one tags a board token, one tags a hand token Ve [ 1 Wl 6 r ioe 1L__fonestoprow stop_query_ __,
“i, ’

revealed_piles 192 adeck search's candidates, and the "look at the top N" pile @ @ ic!

deck_top 288 the 3 cards we knowsit ontop of our deck, in order — for Slowking am | winning one softmax over every option, and over stop

card_asking 256 thecard whose effect is making us choose right now

Simplified: the real encoder is finer-grained than this diagram.
```

### Inline image

- Original image: [03-Inline-image.png](graphics/01-strategy-The-Deck-Is-Half-the-Game/03-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: ***
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21645846%2F1739ed4d931cd16f876de415c0e84d86%2Ff3_pool.png?generation=1787582361575797&alt=media

**OCR text (best effort):**

```text
”
POKEMON TCG AI BATTLE
Common tier 12 archetypes - 67.5% of training seats rR } Rare tier 14 archetypes - 21% of training seats
ARCHETYPE FIELD SHARE WIN RATE LB* WIN RATE GAMES WHY ITISIN THIS TIER ARCHETYPE FIELD SHARE WIN RATE LB* WINRATE GAMES WHYITISINTHIS TIER
Slowking 1.27% 72.6% 82.7% 75 winrate=65%, =>50 games Dragapult ex / Dudunsparce 1.37% 62.9% 75.4% 57 near-twin of abigger common
Mega Lopunny ex / Mega Froslass ex / Dudunsparce 6.77% 64.4% 69.5% 338 share>5% Hydrapple ex / Meganium / Noctowl 0.04% 61.2% 78.1% 32 near-twin of a bigger common
Dipplin / Thwackey / Seaking 0.49% 63.3% 74.3% 74 winrate 265%, =50 games Dragapult ex / Blaziken ex 0.77% 56.6% 61.1% 470 share>0.25%
Mega Lucario ex / Hariyama 2.74% 63.3% 66.3% 1046 winrate>65%,=>50 games Raging Bolt ex 1.23% 56.1% 60.1% 579 share>0.25%
Dragapult ex 4.19% 62.7% 73.2% 82 winrate>65%,>=50 games Mega Lopunny ex / Dudunsparce 4.62% 56.0% 60.2% 532 share=0.25%
Hydrapple ex / Meganium 1.54% 61.9% 77.8% 36 lowerbound>60% Dragapult ex / Dusknoir 0.10% 55.9% 67.1% 76 near-twin of a bigger common
N’s Zoroark ex 0.27% 59.1% 66.1% 189 winrate>65%, >50 games Dipplin / Thwackey 2.40% 50.0% 54.8% 404 share>0.25%
Alakazam / Dudunsparce 14.52% 56.6% 100.0% 5 share=z5% Cynthia's Garchomp ex 2.50% 48.7% 52.4% 716 share=0.25%
Okidogi / Barbaracle 0.24% 55.3% 68.5% 54 winrate=65%, =50 games Mega Lopunny ex / Dudunsparce / Lillie's Clefairy ex 1.04% 47.2% 53.7% 229 share20.25%
Crustle 7.69% 54.5% 60.2% 294 share=5% Ogerpon Toolbox 0.64% 46.8% 60.0% 55 share20.25%
Marnie's Grimmsnarl ex 35.06% 54.0% 61.8% 157 sharez5% Arboliva ex /Meganium 0.54% 45.4% 53.4% 148 share=0.25%
Teal Mask Ogerpon ex 6.02% 52.4% 72.0% 25 share=5% Team Rocket's Spidops 1.29% 44.6% 51.5% 196 share>0.25%
Mega Lucario ex 0.25% 43.8% 100.0% 3 share>0.25%
Mega Venusaur ex / Meganium 0.63% 42.5% 46.5% 585 share=0.25%
@ Human tier 22 archetypes - 10% of training seats @ Fringe tier 3 decklists - 1.5% of training seats
The 22 tournament archetypes listed for the engine's format on limitlessteg.com (TEF-POR, variants shown, cut-ranked). For each one we take the decklist The tiers above read a recent window, so archetypes that fell out of the meta vanish from the pool. We can still meet them, so each fringe slot adds back the
closest to that archetype's centroid, one list per archetype. most-played list carrying the card the pool no longer covers.
DECKLIST ADDED WHAT IT BRINGS BACK
Archaludon ex Cinderace + Archaludon ex
Hop's Trevenant / Dudunsparce Hop archetype
Alakazam / Dudunsparce Neutralization Zone
Measured on Kaggle replay episodes over 2026-08-01 — 2026-08-10.
*Wilson 95% lower bound.
```

### Inline image

- Original image: [04-Inline-image.png](graphics/01-strategy-The-Deck-Is-Half-the-Game/04-Inline-image.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21645846%2F640a314f364d287b7e4463f054694972%2Ff1_pipeline.png?generation=1787582341582452&alt=media

**OCR text (best effort):**

```text
POKEMON TCG AI BATTLE
wv BEHAVIOURAL CLONING 2 ] ARCHETYPE POOL 3 ] LEAGUE PPO 4 } FINE-TUNE FOR ONE DECK 5 |] FINE-TUNE FOR EACH OPPONENT 6] SEARCH AT TEST TIME
100k gradient steps 51 archetypes 3M games 2M games 12 x 200k games Gumbel MCTS - 16 sims / decision
Clone high-Elo human play from the Merge Kaggle replays with tournament The main agent trains against a growing archive of its own Specialise the main ona single deck, against Fork the deck expert into 12 matchup Spend a 16-simulation budget per decision
Kaggle replay dump into one compact lists, then sample each archetype by how snapshots plus two exploiters that hunt its weaknesses. an exploiter that still plays every deck. specialists, each drilled against one archetype to sharpen the network's policy before it
policy-value network. much of the meta it really commands. group. commits to amove.
REPLAY DATASET DECK SOURCES TRAINING LOOP « EXPERT LOOP SPECIALISATION SEQUENTIAL HALVING
main mK '
s
~ .
.
MAIN ‘ EXPERT EXPERT EXPERT
Kaggle limitlesstcg ‘ Q enacoctenty EXPLOITER
replays top-8 cuts ‘ ‘ plays every deck
4 s
274,675 Ia) 0 . cagie © ;
Kaggle episodes ia) QO 1 exploiter 4 1 © © © © © F,
1 ' 1 \
days with median Elo > 1000 O O ia) mo. 4 ‘ 1 Fl
1 1 1
" % 4 oO t * H & 12 matchup specialists
1 0 1 1
J . 288 @ @
1 iH ' 1
1 ' ' 1
POLICY-VALUE NETWORK Vv Vv » ¥
each exploiter plays only
O one archetype group
oO ARCHIVE ARCHIVE each round drops the weakest
O e@ Tt ARCHETYPES SAMPLED half and re-searches the rest
O @ Vv common 12 67.5% © © © © AT PLAY TIME
O Oo ———_—____= Seenacore card that names IMPROVED POLICY
© © © the opponent's archetype?
rare 14 21% - m' =softmax(/ogits + 0(Q))
a= > matchup expert
tuned against that group
human 22 10% - - 1
5.58 M parameters < Qa) = — = vaw
No | > deck expert N w
© © © the stage-4 fallback
fringe 3 1.5% averaged over N determinized worlds
e
—> battles against = publishes a snapshot = joins the archive, then resets onto the current main [| main agent [| exploiter [| expert /specialist (|) archived snapshot
```

### Inline image

- Original image: [05-Inline-image.png](graphics/01-strategy-The-Deck-Is-Half-the-Game/05-Inline-image.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21645846%2F5b437b4b01a2b4f443b55b6563823a85%2FScreenshot%202026-09-02%20at%2023.00.57.png?generation=1788382902999278&alt=media

**OCR text (best effort):**

```text
gem Slowpoke 80@ Bh Stlowking £120 OX e300 * Kyurem 21309 LatiasSz A210 = Clefairye2_ 21902 Cem) | Fezandipitiex F207
= ‘a—F = = ~@ (2 a, a aa ee ZI ‘a U
3} : || ae DN wie Vs é | ties 4 ay a” \ p> Be y
£ - wlth P “ §Q . 7 Ve 1G 3 Y “ ~*~ user \ if) 4 ‘Ss ~~ we
Ba cS ee 3 + . =. oe & f SS FS tie
* as , Se . Ww 04 ¥ I, A a ee wd
fie oA | ae Py OT <2 aS —_ y nA ui a aS
+— ee a eT A a ———— = es I
» 6 ae a ee “ a 000 psf Md ODD © Velrot A ate “ a °- Full Hoon Rendo > i a - 00 twa te
Eanes a Pine = co eee fe... = 5D. of en ng .... Sees a nee re
--— ——— s ——_ aN a
ee los 1 la or. “QO Ie SI Sa a 36"
\\ P = | Rte ll S i Curr, I fs oJ oy
EA | = “aL: r PrAn ‘os peer aa “7 wet caw WN
. 2 on atti s Z a PN Ws a
aah 3 Tastrem 80 a Tartrem 0 4
she Kiss
oe @ + 9 © Gutsy Swing 230 a =
| i E E
Unea Ball . — Nighe Stretcher == eee Patch = ‘ Lucky Helmet — Academy at Night = Basic e Energy “ = ) Falepatise ° en _ ~~
« ~* ol \
~ ~ wc 4 \
Sy 2 =— 7 a ia ~ / Tae }})
, i$ a
_ L Pao a in © by
xX
Ss LZ
a .& : =-.. om =. / i & 4a: ... ie Bs. See — , — P
= ‘Sy
rf N
i),
A,
```

### Inline image

- Original image: [06-Inline-image.png](graphics/01-strategy-The-Deck-Is-Half-the-Game/06-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: **The bad end is narrow.** - **Alakazam, 19.2%: the one true hard counter.** An even prize race, but its single-Energy attacker comes online far faster than our setup, and *Shaymin* shuts off our bench sniping. - **The grass band, 38–46%.** High-HP attackers we cannot one-shot, plus a Tera Ogerpon untouchable on the bench, closing the sniping line. - **Archaludon, ~50%.** Out of one-shot range at 300 HP, and *Assemble Alloy* re-powers it every turn: they repeat a simple loop while we must play near-perfectly. ***
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F21645846%2Fad1868a1957d3a6f5fcc5f48cb0f0a34%2Ff4_matchups.png?generation=1787582370764999&alt=media

**OCR text (best effort):**

```text
a
fe | POKEMONTCG AIBATTLE | MATCHUP PROFILE [2]
‘ Win rate by opponent archetype common rare human @ fringe 51 archetypes - 972,763 games - overall 58.0%
Measured during phase 4 — fine-tune for one deck, with no search; the opponents were forked from the phase-3 generalist and progressively specialised into main exploiters against Slowking.
Treat these as indicative rather than absolute: Slowking trained against the whole field at once, andits opponents started from the generalist rather than from nets already fine-tuned as experts — clearest symptom is row 34, the mirror, at 66.5% instead of 50%
Rows 1, 15 and 32 are the same archetype: the common list runs the tech hard counter Shaymin, the fringe and human lists do not.

# OPPONENT ARCHETYPE TIER GAMES WINRATE
Alakazam / Dudunsparce 19.2%
Ogerpon Meganium 38.0%
Arboliva ex / Meganium 40.1%
Hydrapple ex /Meganium 42.2%
Hydrapple ex 42.5%
Hydrapple ex / Meganium / Noctowl 46.3%
Mega Lopunny ex / Dudunsparce 48.4%
N’s Zoroark ex 49.2%
Archaludon ex 50.5%
Lopunny Dudunsparce 51.2%
Ogerpon Toolbox 52.2%
Teal Mask Ogerpon ex 53.3%
Crustle 53.5%
Raging Bolt ex 54.0%
Alakazam / Dudunsparce 54.1%
N's Zoroark ex 55.0%
Mega Lopunny ex / Mega Froslass ex / Dudunsparce 56.5%
Dragapult ex 56.8%
Mega Lopunny ex / Dudunsparce / Lillie's Clefairy ex 57.1%
Okidogi / Barbaracle 57.4%
Dragapult ex / Dusknoir 57.7%
Crustle Mysterious Rock Inn 58.2%
Raging Bolt Ogerpon 58.4%
Dragapult ex / Dudunsparce 58.7%
Dragapult ex / Blaziken ex 59.4%
Dragapult ex 59.7%
Cynthia's Garchomp ex 60.8%
Mega Venusaur ex / Meganium 62.3%
Festival Lead 63.2%
Dragapult Dusknoir 64.2%
Dragapult Dudunsparce 64.3%
Alakazam Dudunsparce 65.5%
Marnie's Grimmsnarl ex 65.7%
Slowking 66.5%
Team Rocket's Spidops 66.9%
Ogerpon Box 67.4%
Dragapult Blaziken 67.8%
Cynthia's Garchomp ex 67.9%
Clefairy Ogerpon 70.2%
Dipplin / Thwackey / Seaking 70.5%
Rocket's Mewtwo ex 72.2%
Slowking Seek Inspiration 73.7%
Starmie Dusknoir 74.4%
Dipplin / Thwackey 74.5%
Starmie Froslass 76.0%
Lucario Hariyama 81.4%
Hop's Trevenant / Dudunsparce 83.2%
Mega Lucario ex / Hariyama 83.5%
Rocket's Honchkrow 84.8%
Mega Lucario ex 90.2%
Tera Box 92.9%
```

