# Graphics index: Luca (rank 1)

Method context: Four-stage self-play PPO with a Transformer policy and staged deck specialization.

Source article: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1784257142000

### Cover image

- Original image: [01-Cover-image.png](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/01-Cover-image.png)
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

### Figure 1. One engine step.

- Original image: [02-Figure-1.-One-engine-step.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/02-Figure-1.-One-engine-step.svg)
- Caption / alt text: Figure 1. One engine step.
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/fig01_engine_interface.svg

**OCR text:** no readable text detected.

### Table 1. Features of the global token.

- Original image: [03-Table-1.-Features-of-the-global-token.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/03-Table-1.-Features-of-the-global-token.svg)
- Caption / alt text: Table 1. Features of the global token.
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab01_global_features.svg

**OCR text:** no readable text detected.

### Table 2. Features of an object token.

- Original image: [04-Table-2.-Features-of-an-object-token.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/04-Table-2.-Features-of-an-object-token.svg)
- Caption / alt text: Table 2. Features of an object token.
- Nearby article context: Object tokens represent cards or legal options and have various types. Own and opponent card tokens summarize each distinct card in our deck or seen or inferred from the opponent. In-play tokens represent individual Pokémon in the Active Spot or on the Bench, plus the Stadium. Context tokens represent the card named by the current request, while effect tokens represent the source card of the resolving effect. Option tokens represent legal choices. Different token types activate different feature groups, with the others set to zero, as shown in Table 3. ![Table 3. Token types and active feature groups.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab03_token_feature_groups.svg) Option tokens can involve cards, sometimes more than 1. Which card supplies each group of card-related features depends on the scenario, as summarized in Table 4 below. E
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab02_object_features.svg

**OCR text:** no readable text detected.

### Table 3. Token types and active feature groups.

- Original image: [05-Table-3.-Token-types-and-active-feature-groups.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/05-Table-3.-Token-types-and-active-feature-groups.svg)
- Caption / alt text: Table 3. Token types and active feature groups.
- Nearby article context: Option tokens can involve cards, sometimes more than 1. Which card supplies each group of card-related features depends on the scenario, as summarized in Table 4 below. Equivalent options with the same effect, such as choosing between 2 interchangeable copies of the same card in hand, are merged into 1 option token while retaining their multiplicity. ![Table 4. Card references used by option tokens.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab04_option_card_references.svg) Table 5 lists the maximum number of tokens of each type supported by this representation. ![Table 5. Token limits.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab05_token_limits.svg) **Autoregressive (AR) selection** picks cards one at a time when multiple cards are requested, with STOP available once the minimum is met. Attach
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab03_token_feature_groups.svg

**OCR text:** no readable text detected.

### Table 4. Card references used by option tokens.

- Original image: [06-Table-4.-Card-references-used-by-option-tokens.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/06-Table-4.-Card-references-used-by-option-tokens.svg)
- Caption / alt text: Table 4. Card references used by option tokens.
- Nearby article context: Table 5 lists the maximum number of tokens of each type supported by this representation. ![Table 5. Token limits.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab05_token_limits.svg) **Autoregressive (AR) selection** picks cards one at a time when multiple cards are requested, with STOP available once the minimum is met. Attachment and evolution are also split into 2 picks, such as choosing an Energy and then the Pokémon to attach it to. These picks return multiple option indices for a multi-card selection or 1 index for a card–target pair, with inputs updated after each pick.
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab04_option_card_references.svg

**OCR text:** no readable text detected.

### Table 5. Token limits.

- Original image: [07-Table-5.-Token-limits.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/07-Table-5.-Token-limits.svg)
- Caption / alt text: Table 5. Token limits.
- Nearby article context: **Autoregressive (AR) selection** picks cards one at a time when multiple cards are requested, with STOP available once the minimum is met. Attachment and evolution are also split into 2 picks, such as choosing an Energy and then the Pokémon to attach it to. These picks return multiple option indices for a multi-card selection or 1 index for a card–target pair, with inputs updated after each pick.
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab05_token_limits.svg

**OCR text:** no readable text detected.

### Figure 2. Model architecture.

- Original image: [08-Figure-2.-Model-architecture.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/08-Figure-2.-Model-architecture.svg)
- Caption / alt text: Figure 2. Model architecture.
- Nearby article context: ![Table 6. Model size and computation by component.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab06_model_costs.svg)
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/fig02_model_architecture.svg

**OCR text:** no readable text detected.

### Table 6. Model size and computation by component.

- Original image: [09-Table-6.-Model-size-and-computation-by-component.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/09-Table-6.-Model-size-and-computation-by-component.svg)
- Caption / alt text: Table 6. Model size and computation by component.
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab06_model_costs.svg

**OCR text:** no readable text detected.

### Table 7. PPO training parameters.

- Original image: [10-Table-7.-PPO-training-parameters.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/10-Table-7.-PPO-training-parameters.svg)
- Caption / alt text: Table 7. PPO training parameters.
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab07_ppo_parameters.svg

**OCR text:** no readable text detected.

### Table 8. Training-pool archetype statistics.

- Original image: [11-Table-8.-Training-pool-archetype-statistics.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/11-Table-8.-Training-pool-archetype-statistics.svg)
- Caption / alt text: Table 8. Training-pool archetype statistics.
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab08_archetype_statistics.svg

**OCR text:** no readable text detected.

### Table 9. Final arena ranking by mean win rate.

- Original image: [12-Table-9.-Final-arena-ranking-by-mean-win-rate.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/12-Table-9.-Final-arena-ranking-by-mean-win-rate.svg)
- Caption / alt text: Table 9. Final arena ranking by mean win rate.
- Nearby article context: ![Table 10. Final arena matchups among a0–a15.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab10_arena_matchups.svg)
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab09_arena_ranking.svg

**OCR text:** no readable text detected.

### Table 10. Final arena matchups among a0–a15.

- Original image: [13-Table-10.-Final-arena-matchups-among-a0-a15.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/13-Table-10.-Final-arena-matchups-among-a0-a15.svg)
- Caption / alt text: Table 10. Final arena matchups among a0–a15.
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab10_arena_matchups.svg

**OCR text:** no readable text detected.

### Table 11. Arena ranking before Stages 3 and 4.

- Original image: [14-Table-11.-Arena-ranking-before-Stages-3-and-4.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/14-Table-11.-Arena-ranking-before-Stages-3-and-4.svg)
- Caption / alt text: Table 11. Arena ranking before Stages 3 and 4.
- Nearby article context: ![Table 12. Arena matchups before Stages 3 and 4.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab12_selection_matchups.svg) Internal round robins identified strong decks within a3 and a7 (Tables 13a–13b), followed by cross-archetype matches between their top 10 decks (Table 13c), with 512 games per pair. ![Table 13a. Dragapult internal results: top 15 and submitted decks.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13a_dragapult_internal.svg) ![Table 13b. Hydrapple internal results: top 15 and submitted deck.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13b_hydrapple_internal.svg) ![Table 13c. Dragapult–Hydrapple matchups (* submitted decks).](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13c_cross_archety
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab11_selection_ranking.svg

**OCR text:** no readable text detected.

### Table 12. Arena matchups before Stages 3 and 4.

- Original image: [15-Table-12.-Arena-matchups-before-Stages-3-and-4.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/15-Table-12.-Arena-matchups-before-Stages-3-and-4.svg)
- Caption / alt text: Table 12. Arena matchups before Stages 3 and 4.
- Nearby article context: Internal round robins identified strong decks within a3 and a7 (Tables 13a–13b), followed by cross-archetype matches between their top 10 decks (Table 13c), with 512 games per pair. ![Table 13a. Dragapult internal results: top 15 and submitted decks.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13a_dragapult_internal.svg) ![Table 13b. Hydrapple internal results: top 15 and submitted deck.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13b_hydrapple_internal.svg) ![Table 13c. Dragapult–Hydrapple matchups (* submitted decks).](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13c_cross_archetype_matchups.svg) Variants changing fewer than 4 cards were tested from the top 2 a3 decks and the leading a7 deck based on strategy analysis, common card combinations an
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab12_selection_matchups.svg

**OCR text:** no readable text detected.

### Table 13a. Dragapult internal results: top 15 and submitted decks.

- Original image: [16-Table-13a.-Dragapult-internal-results-top-15-and-submitted-decks.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/16-Table-13a.-Dragapult-internal-results-top-15-and-submitted-decks.svg)
- Caption / alt text: Table 13a. Dragapult internal results: top 15 and submitted decks.
- Nearby article context: ![Table 13b. Hydrapple internal results: top 15 and submitted deck.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13b_hydrapple_internal.svg) ![Table 13c. Dragapult–Hydrapple matchups (* submitted decks).](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13c_cross_archetype_matchups.svg) Variants changing fewer than 4 cards were tested from the top 2 a3 decks and the leading a7 deck based on strategy analysis, common card combinations and counter matchups, aiming to reduce their weaknesses while preserving internal and cross-archetype performance. This produced the Stage 4 decks shown in Table 14. ![Table 14. Stage 4 decks and card replacements.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab14_deck_replacements.svg) After card replacement and Stage 4 train
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13a_dragapult_internal.svg

**OCR text:** no readable text detected.

### Table 13b. Hydrapple internal results: top 15 and submitted deck.

- Original image: [17-Table-13b.-Hydrapple-internal-results-top-15-and-submitted-deck.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/17-Table-13b.-Hydrapple-internal-results-top-15-and-submitted-deck.svg)
- Caption / alt text: Table 13b. Hydrapple internal results: top 15 and submitted deck.
- Nearby article context: ![Table 13c. Dragapult–Hydrapple matchups (* submitted decks).](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13c_cross_archetype_matchups.svg) Variants changing fewer than 4 cards were tested from the top 2 a3 decks and the leading a7 deck based on strategy analysis, common card combinations and counter matchups, aiming to reduce their weaknesses while preserving internal and cross-archetype performance. This produced the Stage 4 decks shown in Table 14. ![Table 14. Stage 4 decks and card replacements.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab14_deck_replacements.svg) After card replacement and Stage 4 training, `f38fb5` reached 95.7% against a2 and `f04db8` reached 43.4% against Alakazam. With the same Stage 2 model, `917977` retained similar performance to its parent: 53.7% against a3 and 5
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13b_hydrapple_internal.svg

**OCR text:** no readable text detected.

### Table 13c. Dragapult–Hydrapple matchups (* submitted decks).

- Original image: [18-Table-13c.-Dragapult-Hydrapple-matchups-submitted-decks.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/18-Table-13c.-Dragapult-Hydrapple-matchups-submitted-decks.svg)
- Caption / alt text: Table 13c. Dragapult–Hydrapple matchups (* submitted decks).
- Nearby article context: Variants changing fewer than 4 cards were tested from the top 2 a3 decks and the leading a7 deck based on strategy analysis, common card combinations and counter matchups, aiming to reduce their weaknesses while preserving internal and cross-archetype performance. This produced the Stage 4 decks shown in Table 14. ![Table 14. Stage 4 decks and card replacements.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab14_deck_replacements.svg) After card replacement and Stage 4 training, `f38fb5` reached 95.7% against a2 and `f04db8` reached 43.4% against Alakazam. With the same Stage 2 model, `917977` retained similar performance to its parent: 53.7% against a3 and 58.7% against a7. It turns out that Chi-Yu’s Jamming Tower combo benefited from a simulator-specific Knock Out timing discrepancy, confirmed by the hosts.<sup>4</sup>
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab13c_cross_archetype_matchups.svg

**OCR text:** no readable text detected.

### Table 14. Stage 4 decks and card replacements.

- Original image: [19-Table-14.-Stage-4-decks-and-card-replacements.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/19-Table-14.-Stage-4-decks-and-card-replacements.svg)
- Caption / alt text: Table 14. Stage 4 decks and card replacements.
- Nearby article context: After card replacement and Stage 4 training, `f38fb5` reached 95.7% against a2 and `f04db8` reached 43.4% against Alakazam. With the same Stage 2 model, `917977` retained similar performance to its parent: 53.7% against a3 and 58.7% against a7. It turns out that Chi-Yu’s Jamming Tower combo benefited from a simulator-specific Knock Out timing discrepancy, confirmed by the hosts.<sup>4</sup>
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab14_deck_replacements.svg

**OCR text:** no readable text detected.

### Table 15. Training history of the final candidates.

- Original image: [20-Table-15.-Training-history-of-the-final-candidates.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/20-Table-15.-Training-history-of-the-final-candidates.svg)
- Caption / alt text: Table 15. Training history of the final candidates.
- Nearby article context: Three Stage 4 single-deck models were prepared for final-day submission. Actions are sampled during training, while inference selects the highest-scoring legal option (argmax). ![Table 16. Complete lists of the 3 candidate decks.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab16_candidate_decklists.svg) The initial choices were `f38fb5` and `f04db8`. As Alakazam appeared among top teams while a2 was rarely observed, `917977` replaced `f04db8` for stronger expected Dragapult matchups. ---
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab15_training_history.svg

**OCR text:** no readable text detected.

### Table 16. Complete lists of the 3 candidate decks.

- Original image: [21-Table-16.-Complete-lists-of-the-3-candidate-decks.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/21-Table-16.-Complete-lists-of-the-3-candidate-decks.svg)
- Caption / alt text: Table 16. Complete lists of the 3 candidate decks.
- Nearby article context: The initial choices were `f38fb5` and `f04db8`. As Alakazam appeared among top teams while a2 was rarely observed, `917977` replaced `f04db8` for stronger expected Dragapult matchups. ---
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab16_candidate_decklists.svg

**OCR text:** no readable text detected.

### Table 17. Win rates against the final top 15/30/50.

- Original image: [22-Table-17.-Win-rates-against-the-final-top-15-30-50.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/22-Table-17.-Win-rates-against-the-final-top-15-30-50.svg)
- Caption / alt text: Table 17. Win rates against the final top 15/30/50.
- Nearby article context: Tables 18 and 19 show the 2 submissions' match records against top submissions during the evaluation phase. Both had an advantage against most opposing submissions. Although most counter relationships identified in the local arena were also observed during the evaluation phase, both submissions won only about 50% against top Slowking decks. This approximately reflects the earlier arena analysis of the a3–a12 matchup, where the same a3 deck won 50.8% with a Stage 2 player. A Stage 4 player improved this to 70.3%, but that advantage did not persist as opponents developed stronger models for playing a12 decks. ![Table 18. f38fb5 vs top 30 opponents by final Elo.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab18_f38fb5_opponents.svg) ![Table 19. 917977 vs top 30 opponents by final Elo.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tc
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab17_evaluation_win_rates.svg

**OCR text:** no readable text detected.

### Table 18. f38fb5 vs top 30 opponents by final Elo.

- Original image: [23-Table-18.-f38fb5-vs-top-30-opponents-by-final-Elo.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/23-Table-18.-f38fb5-vs-top-30-opponents-by-final-Elo.svg)
- Caption / alt text: Table 18. f38fb5 vs top 30 opponents by final Elo.
- Nearby article context: ![Table 19. 917977 vs top 30 opponents by final Elo.](https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab19_917977_opponents.svg) Around 100 games per opponent are too few for a reliable win-rate estimate. At least 500 games per opponent are needed. With so few games per opponent, I was fortunate to survive the resulting volatility in the Elo ratings and take my Pokémon to the podium with me. 🎉
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab18_f38fb5_opponents.svg

**OCR text:** no readable text detected.

### Table 19. 917977 vs top 30 opponents by final Elo.

- Original image: [24-Table-19.-917977-vs-top-30-opponents-by-final-Elo.svg](graphics/01-strategy-Aim-to-Be-a-Pokémon-Master/24-Table-19.-917977-vs-top-30-opponents-by-final-Elo.svg)
- Caption / alt text: Table 19. 917977 vs top 30 opponents by final Elo.
- Nearby article context: Around 100 games per opponent are too few for a reliable win-rate estimate. At least 500 games per opponent are needed. With so few games per opponent, I was fortunate to survive the resulting volatility in the Elo ratings and take my Pokémon to the podium with me. 🎉
- Original source URL: https://raw.githubusercontent.com/yijieyuan/kaggle-pokemon-tcg/main/strategy-track/figs/tab19_917977_opponents.svg

**OCR text:** no readable text detected.

