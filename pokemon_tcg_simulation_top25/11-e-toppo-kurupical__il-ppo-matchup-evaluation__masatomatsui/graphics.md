# Graphics index: e-toppo + kurupical (rank 11)

Method context: Public-replay imitation learning supported diverse local opponents; shared training infrastructure produced PPO agents, and opponent-frequency-weighted matchup tests selected Slowking and Bronzong.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1787475504077

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/01-Cover-image.png)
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

### Figure 1

- Original image: [02-Figure-1.svg](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/02-Figure-1.svg)
- Caption / alt text: Figure 1
- Nearby article context: *Figure 1: Daily deck shares in Daily Top Episodes, June 16–August 16, 2026, smoothed with a centered 3-day moving average. Shared scale; orange: submissions. Slowking’s final-day 11% is unsmoothed.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2Fae655758f31a109f980674349ef4dc98%2Ffig1_archetype_facets.svg?generation=1789003813918488&alt=media

**OCR text:** no readable text detected.

### Figure 2

- Original image: [03-Figure-2.svg](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/03-Figure-2.svg)
- Caption / alt text: Figure 2
- Nearby article context: *Figure 2: Shared IL, separate RL, evaluation of unmodified submissions, and selection by metagame-weighted win rate.*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2Fdeec40b47d077798d6ae684b072e8521%2Ffig2_pipeline_plain_labels.svg?generation=1789003837379837&alt=media

**OCR text:** no readable text detected.

### Figure 3

- Original image: [04-Figure-3.svg](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/04-Figure-3.svg)
- Caption / alt text: Figure 3
- Nearby article context: *Figure 3: Raw matchup win rates; 200 games per seat. Metagame weights renormalized over displayed opponents.* Figure 3 uses raw measurements. Conservatively adjusting win rates downward against clearly underperforming evaluation opponents also left candidate rankings unchanged. We updated expected win rates on the penultimate day and selected the top two. We trained and evaluated popular decks identically. Metagame-weighted expected win rates were 77.8% for Slowking and 68.7% for Bronzong, exceeding Dragapult's 58.0% and all remaining candidates. Increasing the share of each candidate's worst matchup alone by 20 percentage points did not reverse this ranking. We underestimated Slowking's share most, by 8.9 percentage points. Bronzong sometimes lost unfavorable matchups common at lower ratings and remained at 700–900 one day after submission. Nevertheless, matchup evaluation indicated st
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2Fe5c444f91caf5c49339f1c6e5f1b31d8%2Ffig3_draft8.svg?generation=1789003878969320&alt=media

**OCR text:** no readable text detected.

### Table 1

- Original image: [05-Table-1.svg](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/05-Table-1.svg)
- Caption / alt text: Table 1
- Nearby article context: *Table 1: Estimates versus observations; n denotes observed games.* Predicted and observed win-rate tendencies often agreed. However, Slowking won 51.6% against Alakazam, versus an estimated 85.5%. Our evaluation Alakazam had neither trained against Slowking nor learned counterplay using Shaymin, so we regarded 85.5% as an optimistic estimate. Slowking won 33% against Alakazam rated at least 1100 and 71% below that level. Of 64 higher-rated matches, 58 were concentrated in three submissions. This bias toward opponents using Shaymin effectively depressed the overall win rate. In reviewed logs, Bronzong counterplay was not prominent; many matchup results were close to estimates. Hydrapple was an exception (62.3% vs. 32.7%), which we mainly attributed to our weak evaluation Hydrapple. The Hydrapple deck does not depend entirely on evolution: its Basic Pokémon Ogerpon also attacks. We had th
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2F4769b1e67b14227f9f1728eb8050b5ba%2Ftable1_validation_draft8_en.svg?generation=1789003892491168&alt=media

**OCR text:** no readable text detected.

### Figure 4

- Original image: [06-Figure-4.svg](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/06-Figure-4.svg)
- Caption / alt text: Figure 4
- Nearby article context: *Figure 4: Post-deadline rating trajectories.* Initially, Slowking had few users, so we expected little impact from mirrors or countermeasures. Its surge immediately before the deadline invalidated that assumption (Figure 1). Conservatively revising estimates for more mirrors and counterplay-induced losses still left its ranking unchanged, so we retained it.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2F647360c7d6d0bb26d8fea13a72213a79%2Ffig4_rating.svg?generation=1789003905623874&alt=media

**OCR text:** no readable text detected.

### Figure 5

- Original image: [07-Figure-5.svg](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/07-Figure-5.svg)
- Caption / alt text: Figure 5
- Nearby article context: *Figure 5: (a) Shared and deck-specialist architecture; (b) autoregressive selection with reused candidate features.* We selected an approximately 12M-parameter Transformer to balance evaluation win rate and inference speed. Training began with BC on the Section 2 data for basic play, followed by PPO self-play to specialize each candidate. Opponents were sampled uniformly across K-means decklist clusters. Later, we added past models and strong team-developed agents to prevent opponent-specific overfitting. Slowking trained for approximately 100 million games; Bronzong for approximately four million. Selected late, Bronzong had less training time but inherited shared card and board representations instead of learning from scratch. It nevertheless won more often than it lost against high-rated opponents (Section 3.1). We added targeted tactical search to compensate for situational or lengt
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2F342cad9f575cdd993711837b2fa3a757%2Ffig5ab_model_paper.svg?generation=1789004058497046&alt=media

**OCR text:** no readable text detected.

### Table 2

- Original image: [08-Table-2.svg](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/08-Table-2.svg)
- Caption / alt text: Table 2
- Nearby article context: *Table 2: Submitted decks’ roles and metagame-weighted expected win rates.* No deck is universally favored, so we prioritized metagame-weighted expected win rate over avoiding unfavorable matchups. Submitting the top-ranked deck twice risks both slots if metagame estimates are wrong; different roles diversify that risk. Figure 6 and attached CSVs show 60-card decklists. ![Figure 6](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2F6f36317ce7f9ca61aaaf1fda8545ac51%2Ffig6_decklists_highres.jpg?generation=1789004368026830&alt=media) *Figure 6: Final 60-card decklists: Slowking (left), Bronzong (right).*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2F1ea7fc822725bfc87f8f04cf2271742c%2Ftable2_decks_en.svg?generation=1789004094034190&alt=media

**OCR text:** no readable text detected.

### Figure 6

- Original image: [09-Figure-6.jpg](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/09-Figure-6.jpg)
- Caption / alt text: Figure 6
- Nearby article context: *Figure 6: Final 60-card decklists: Slowking (left), Bronzong (right).*
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2F6f36317ce7f9ca61aaaf1fda8545ac51%2Ffig6_decklists_highres.jpg?generation=1789004368026830&alt=media

**OCR text (best effort):**

```text
Contain yD cee Ol 21206 ge Krwem =106 Lae me Lae me ot Oe Lee BOO | em trwting = =120@ | pe Hrnting = ne tee 20 peer Broneee =80@ yer Brenewr 808 pier Brenner BOG per Berry 2108 pee Brensang 0G pee Breneeng we [Ga —— one -000) Panter we
as ”y 4 cone a! A) Chic = ult eo] Yl) Yh me aoe ne hos (2 i? i? i LF -\U> nee 2 Lyn ee 4 Tee, te “
a> - ae So ¥ - 4 7 . 4 y 4 r ¥ .. r k& Oty & Oty oe oe se. a. 5 © b . ay » . as . . Jin ® . ‘ in é . ‘ ’ gee
a = vy = * = > “y = > = af — ~ a ~~ : : = ee

=~ So 6 eee ene | Ake || "hin tl | tated || "hen sc ae ae iz : i i 2 ig : 2 = a a —™
Soacmees = peebetee seer jer = jjes ume = jjes uae miles ua Oat ae |! "See ae ape Sar a cae Sar re) ee ee «Sad, at fee sre .
— : 4 SS a ee aoe | i _— | —_— =| —_— = —_ a | SoS = — aye ras a —_ ras 4 —_ = a — = a 'a— ee a _—_ = a “= = ee a =~ "== =
Cer 5 he — x] ge wire ao 1408 a> soe Se Se ee eS 2. Ee: Feng: ; oe feng: oe ware ware a: vr i an SP: on e: = aman sS= smenmm
eit Ea El ER oto tt | eX Se ae ea eae) ke
rel een pores Nerormee | Pcot Ol mecet OF] | See | ee” | See Pee : So ee Ae red so = sm = | Sees | ee | _. \W===
ie: hertynn | AS eee EE ee at Saas sco mio ee is meme is ~~ ER ~.. = ee cree -P Ys til
f 4 d y a a ] . a x | . . = z= =z : = | 4 a 4 y '

~ tn | — a — — | ; : _ — — _— ‘ ‘ . .
—— a ee ee | | | Cn | at Ss | “ ———— a <———_ ae, Pa. .250 on ———4 Pan. a= 4 nn ae, [ae 4 re
be J im . +) aed | ta | ‘ y — » : :
— -— — SS SS ae ——— a SS SS ee OE CO) CO) Co

5 ' ONE ES OE EA oe A ol | 3 eer | is ; APN AREA Of |
5) ae . iw) ? , . ase ~ “hi AN ~ Ss . : M4KSe r ath Fe r Hh a r am Fi . AN _ wa ~ ee . 5 ~ ; . ~ .
Se EE LL eS SSS _. ___.
——— OT I | | T| ns ie v7 a vi Bem @ bre "Oil bem 6 tomes © Sa vien Oo ors Bee O tmres y ny Otog r Tim r Ti r ny Cty x
```

### Table 3

- Original image: [10-Table-3.svg](graphics/01-strategy-Betting-on-Decks-We-Could-Measure/10-Table-3.svg)
- Caption / alt text: Table 3
- Nearby article context: *Table 3: Evolution Jammer setup and conditional win rates; 200 games per seat. Setup: turn 1 going second, turn 2 going first. Non-setup results combine seats.* We deliberately included a secondary plan for matchups where Evolution Jammer was ineffective or setup failed. Froslass's Freezing Shroud accumulated damage counters on Pokémon with Abilities, while Munkidori moved damage counters and inflicted Confusion with Mind Bend. The deck retained a 15–20% win rate against Basic Box, where Evolution Jammer provided little value, showing that the deck still had a secondary, albeit unfavorable, route to victory. We examined dependence on opponents' unfamiliarity with Bronzong counterplay. Bronzong accounted for less than 0.1% of matches throughout the competition (Figure 1). Opponents had therefore likely not learned Evolution Jammer counterplay. However, we did not assume every team would 
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F1958238%2Fe82be606ab926ca130ef78b15b5cde62%2Ftable3_jammer_en.svg?generation=1789004287841581&alt=media

**OCR text:** no readable text detected.

