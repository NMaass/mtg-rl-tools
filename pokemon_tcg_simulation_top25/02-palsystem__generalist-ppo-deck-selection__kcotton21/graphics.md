# Graphics index: palsystem (rank 2)

Method context: Broad PPO across 3,341 decks, matchup-aware deck selection, then specialist PPO.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1788449799640

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-2nd-Place-in-Simulation-From-3-341-Decks-to-One-Specialist/01-Cover-image.png)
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

- Original image: [02-Inline-image.png](graphics/01-strategy-2nd-Place-in-Simulation-From-3-341-Decks-to-One-Specialist/02-Inline-image.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2064220%2F81b237693eedbe12749973ee983be312%2Ffigure_1_workflow.png?generation=1789313899475644&alt=media

**OCR text (best effort):**

```text
1. Build deck pool 2. Phase 1 PPO 3. Deck selection 4. Phase 2 PPO
* All public Kaggle episodes Generalist training * Use the Phase 1 policy Specialization
¢ Extract 60-card deck lists * One policy across 3,341 decks © Steere Gamclteeies SxS ¢ Learner uses selected deck
. . . . ’ top leaderboard decks . a
* Deduplicate identical lists ° Self-play fi ftch * Generalist + specialist opponents
-play from scratc —
Aare ==] Selected deck
: A
nar fees Moga Kangaskhan ex +4.2B env steps
3,341 distinct decks about 12B env steps = /Crustle ; ; P
iis Submitted specialist
© PPO training Card images © Pokémon / Nintendo / Creatures / GAME FREAK; source: Limitless TCG.
Figure 1. Broad-to-specialist workflow.
```

### Inline image

- Original image: [03-Inline-image.png](graphics/01-strategy-2nd-Place-in-Simulation-From-3-341-Decks-to-One-Specialist/03-Inline-image.png)
- Caption / alt text: No caption supplied
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2064220%2F39fb9cd1c87a6b886c64ee53da6a4470%2Ffigure_2_policy_architecture.png?generation=1789313912276355&alt=media

**OCR text (best effort):**

```text
Policy Architecture
One shared actor scores a changing set of legal options - 2.4M parameters
1 - POLICY FORWARD PASS
Player-visible state State Transformer Player-visible state Deck representation
entities representation ce
self-attention over entities : initial list - unseen cards
incl. own hand - history pooled state entities
EXAMPLE LEGAL OPTIONS SIMULATED RESULT FUSED OPTION TOKEN
Attach Energy option - state - deck - transition
Option-set Transformer
all current options
1
1
v
2+ HOW EACH TRANSITION SUMMARY IS BUILT
Expand one available option as a worked example
Available options A. Bounded breadth-first simulation B. Record what changed Cc. Summarize all branch results
Attach Energy Outcomes Numeric outcomes and changes
choose’ damage « healing - KOs : Prizes mean - minimum - maximum - std. dev.
Execute attack target 60 damage
End turn md Public-state changes id
cards - Energy - Active - Bench Boolean flags
depth < 3 - < 64 steps public choices branch ae
Use an attack Sees
[ vecanateck | [~ Search status ‘
worked example Stop at opponent turn, game end, unknown complete - terminal - boundary Onetaneiionicumimnan
Repechtonereryreptont information, or a search limit.
Figure 2. Transition features for jointly scoring legal options.
```

### Inline image

- Original image: [04-Inline-image.png](graphics/01-strategy-2nd-Place-in-Simulation-From-3-341-Decks-to-One-Specialist/04-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: Over the first 8 billion steps, depth 3 with the follow-up check performed better through most of training. Its cross-deck win rate averaged about two percentage points higher across evaluation checkpoints and peaked at 57.1%, compared with 55.8% for depth 1.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2064220%2F94a7d1fbe1d2650bfa0af434f2b244e3%2Ffigure_3_transition_feature_comparison.png?generation=1789313928236086&alt=media

**OCR text (best effort):**

```text
Cross-deck performance during Phase 1 training
8 decks, each tested against 2 others - 256 games per matchup
=== Depth 1 —— Depth 3 + follow-up
70%
60%
~ = aa Siren eS
S 50% FON SS
® an?
8 a
c 40% — v7
g o
8 30% a,
a
no
§ 20%
~,
10%
0%
0 2 4 6 8
Phase 1 environment steps (billions)
Figure 3. Cross-deck comparison: depth 1 versus depth 3 with a follow-up check.
```

### Inline image

- Original image: [05-Inline-image.png](graphics/01-strategy-2nd-Place-in-Simulation-From-3-341-Decks-to-One-Specialist/05-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: Second, we compared local and public win rates for our submitted Crustle specialist against 20 distinct opponent deck lists, ranked by the highest submission Elo achieved with each list. The local evaluation used 256 games per deck against the fixed final Phase 1 generalist. The correlation was stronger (Spearman ρ = 0.75), but local evaluation generally overestimated public win rates. ![](https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2064220%2F0d64a414fb83271393373a5fb8e095be%2Ffigure_5_crustle_local_vs_public.png?generation=1789313951218243&alt=media) The positive correlations suggest that local evaluation captured useful matchup trends despite differences between the local and submitted policies. This supports using the generalist to shortlist candidate decks against a target field.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2064220%2F3d54dffdb51645df30e6bf09fa6eea65%2Ffigure_4_generalist_local_vs_public.png?generation=1789313941665168&alt=media

**OCR text (best effort):**

```text
Phase 1 matchups: local vs. public win rate
10 groups by local win rate - Top 200 teams - Both Elo 2 1,100 - Elo difference < 50
Spearman p = 0.30 (898 deck pairings, not 10 groups) - Bars: 95% confidence intervals
80%
70%
SZ 60%
£ :
£
= 50% aR he
2
2
F 40%
30%
20%
0% 20% 40% 60% 80% 100%
Local win rate (%)
Figure 4. Public win rate by Phase 1 local win rate.
```

### Inline image

- Original image: [06-Inline-image.png](graphics/01-strategy-2nd-Place-in-Simulation-From-3-341-Decks-to-One-Specialist/06-Inline-image.png)
- Caption / alt text: No caption supplied
- Nearby article context: The positive correlations suggest that local evaluation captured useful matchup trends despite differences between the local and submitted policies. This supports using the generalist to shortlist candidate decks against a target field.
- Original source URL: https://www.googleapis.com/download/storage/v1/b/kaggle-user-content/o/inbox%2F2064220%2F0d64a414fb83271393373a5fb8e095be%2Ffigure_5_crustle_local_vs_public.png?generation=1789313951218243&alt=media

**OCR text (best effort):**

```text
Crustle matchups: local vs. public win rate
20 opponent deck lists ranked by Elo; numbers match the table
Spearman p = 0.75; bars: 95% Wilson confidence intervals
Opponent decks
100% : 7 Team using this deck Archetype Final Elo
8:6 @ Luca Dragapult ex 1398.2
Mz | @ Luca Dragapult ex 1291.1
}? i 3 Unown Gradiant Hydrapple/Ogerpon 1280.5
80% uo | @ fg Dragapult ex 1266.1
a © © Petit Canard Slowking 1257.3
“ —@ 6 KawattaTaido Slowking 1229.5
_ a 1® AN! @ LumenLiquidity Dragapult ex 1226.6
Ss 60% ; \¢ | | | © Unown Gradiant Crustle 1226.4
2 “ 9 I O PeRTRE TINIE Dragapult ex 1214.2
c a ’ | le- @® Azat Akhtyamov Dragapult ex 1195.3
= “ “ “Bg | 11) e-toppo + kurupical Bronzong/Froslass 1194.8
35 40% a | @® Majkel1337 Alakazam 1186.4
© a | ® Liamk Dragapult ex 1186.3
—®— | 14) Preferred 213tubo Dragapult ex 1182.7
Y “ @® FRA (ntuminoob) Slowking 1178.0
Lo ° 16) James Cox & Henry Chao Raging Bolt/Ogerpon 1167.0
20% Yo 1 ® | 17) e-toppo + kurupical Slowking 1166.0
o @® goonew Arboliva/Ogerpon 1164.6
UC “ —o— ® Klein Houmani Sylveon 1162.4
0% “ ‘ (20) @kdcyberdude Mega Lucario ex 1161.5
0% 20% 40% 60% 80% 100% 20 deck lists; colors indicate archetype
Local win rate (%)
Figure 5. Local versus public specialist win rates against 20 opponent deck lists.
```

