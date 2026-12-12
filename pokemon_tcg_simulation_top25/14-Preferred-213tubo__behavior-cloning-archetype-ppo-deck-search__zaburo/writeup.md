# # 14th Place Solution

BC -> Archetype Experts -> Deck Specialists, with a Provable Lethal Search

- Leaderboard placement in this archive: **14** (Preferred 213tubo)
- Article authors: 213tubo, saharan, KaizaburoChubachi, knshnb
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/new-writeup-1785817601057
- Kaggle write-up license: MIT

---

## 1. Summary

Our final submission finished **14th of 6,807 teams (LB score 1182.7)**. We combined deck-specific Transformer policies with a public-information search for guaranteed wins within the current turn. The team score is the better of two agents, so we submitted **Dragapult ex + Shaymin** and **Slowking** for their different matchup strengths.

We trained the policies through behavioral cloning (BC) on high-rated replays, an archetype expert league trained with PPO and distilled into a generalist, and single-deck PPO. The generalist supported deck selection and one-card swap tests; the specialists played the submitted decks. The search overrides the policy whenever it finds a guaranteed win.

Results come from training logs, simulations, Meta Kaggle, and evaluation-period replays (08-17 to 08-31): our 2,822 games and games from other top-30 teams.

![Figure 1: three-stage pipeline](graphics/01-strategy-14th-Place-Solution/02-Figure-1-three-stage-pipeline.png)

## 2. Model

![Figure 2: model architecture](graphics/01-strategy-14th-Place-Solution/03-Figure-2-model-architecture.png)

A Pokémon TCG state is a set of variable-length collections, so we encode it as typed tokens: game root, players, every Pokémon/hand/discard entity, attachments, active modifiers and effect frames, rule-relevant turn facts, cards the opponent has revealed, and one token per legal option. A per-card **CardProgram encoder** turns each card definition (attacks, abilities, costs) into a semantic vector, which each card token carries.

The joint encoder applies global self-attention plus a sparse relation mixer over typed edges (attachment, evolution, source/target). The **action decoder** picks option tokens until STOP, handling decisions like "attack → target → number of counters". The value head reads the root token. Both model sizes share this design: 16 million parameters (d=192, 4 encoder + 2 decoder layers) for BC and archetype experts, and 117 million (d=512, 10 + 3 layers) for the generalist and specialists. For deployment, precomputed card embeddings replace the CardProgram encoder, leaving 82M parameters in a 151 MiB fp16 checkpoint. CPU inference takes 0.3 s per decision.

## 3. Training pipeline

### 3.1 Stage 1: Behavioral cloning on rated replays

We encoded 35 days of public replays (07-07 to 08-10) from both players' perspectives and kept a perspective only if that submission's **final** rating was ≥ 1050. We used final ratings because the daily dataset already selects high-scoring games. Filtering on the same rating again would favor lucky streaks; final ratings also include results from strong agents that ran briefly.

The threshold trades volume against quality (Figure 3): ≥ 1050 keeps 54% of the 329k perspectives in the window, encoding to 14.1M decisions from 124k games and 210 distinct decks; ≥ 1100 halves the data for a small diversity gain. Our 16M BC runs on this data (one seeded the experts) reach 77% exact-action accuracy on held-out games after two epochs; 34–128M models reach 78%. We introduced the large model through distillation (Section 3.2).

![Figure 3: BC data volume and diversity by rating filter](graphics/01-strategy-14th-Place-Solution/04-Figure-3-BC-data-volume-and-diversity-by-rating-filter.png)

### 3.2 Stage 2: Archetype expert league

A single policy trained on all decks must reconcile conflicting play styles, so we trained **one 16M expert per archetype** (16 archetypes covering 79 leaderboard decks), all initialized from the BC policy. Each expert plays PPO rollouts against the *frozen serving policies* of the league, with promotions tracked through an immutable registry and a serving policy retained for each archetype. In parallel, a **117M generalist** is distilled from the experts' full candidate distributions (soft labels), giving one large model for deck evaluation and Stage-3 initialization.

### 3.3 Stage 3: Single-deck specialists

For each submitted deck we fixed the list and continued PPO against the frozen Stage-2 experts, with a fixed "anchor" evaluation of 100 games against each of the 16 experts every 100 updates (Figure 4). Slowking started from the generalist and climbed from 48% to 76% macro win rate against the pool in 1,600 updates on 32 V100s; the Dragapult + Shaymin list started from a 117M specialist already trained on the standard Dragapult list and gained 3 pp in 650 updates on 64 V100s.

On both submitted decks, specialists beat the generalist and the corresponding archetype expert in same-deck matches (400 games per comparison, no checker; draws counted as half a win). Against the generalist, specialists scored 74% on Dragapult + Shaymin and 82% on Slowking. The generalist scored 41% against the corresponding archetype expert on both decks. Figure 4 gives the remaining comparisons.

![Figure 4: Stage-3 training against the frozen expert pool and head-to-head ablation](graphics/01-strategy-14th-Place-Solution/05-Figure-4-Stage-3-training-against-the-frozen-expert-pool-and-head-to-head-ablation.png)

Both PPO stages used the same settings: 256 environments × 128 steps per GPU, minibatch 512–1024 per GPU, 4 epochs, clip 0.2, terminal reward ±1 only (γ = 1, λ = 0.99), opponents act greedily, and the opponent's turns are skipped as one macro transition. We used the following settings to stabilize training:

- **Reference KL (0.005) to the last-best policy**, which is replaced only when a 1,600-game evaluation (100 per archetype) improves macro win rate by more than 3 pp.
- **Target-KL early stopping (0.01)** per update.
- **Low learning rates (Slowking 1e-5; Shaymin 5e-6, AdamW, warm-up + cosine)** to limit the size of PPO updates.

Global batch size also mattered. We tuned per-GPU batches to maximize throughput within memory limits, then increased the global batch through more GPUs or gradient accumulation. With other settings fixed, a 4x batch improved both learning stability and macro win rate: about 89% versus 82% for the baseline under the same evaluation (Figure 5, orange curve).

![Figure 5: PPO learning with the baseline batch size (green) and a 4x larger batch (orange)](graphics/01-strategy-14th-Place-Solution/06-Figure-5-PPO-learning-with-the-baseline-batch-size-green-and-a-4x-larger-batch-orange.png)

On V100s (no FlashAttention 2 or bf16) we trained with xFormers attention, fp16 and Liger fused RMSNorm/SwiGLU kernels, which make a 117M PPO update step 1.4× faster with 28% less peak memory. Profiling-driven changes to the PPO loop gave 2.2× end-to-end throughput on one V100 for an early prototype.

## 4. Lethal checker

![Figure 6: lethal checker flow and offline verification](graphics/01-strategy-14th-Place-Solution/07-Figure-6-lethal-checker-flow-and-offline-verification.png)

Before every non-forced decision on our turn, a native search looks for a **guaranteed** win (all prizes, or the opponent's board wiped) using public information only. Hidden cards are opaque symbols, coin flips and the opponent's replies are treated as worst case, and the budget is 1,000 ms / 250k states / depth 96. The search needs no value function because it only checks whether a win is guaranteed. When it finds a proof, the agent takes the next certified action; otherwise the policy plays as usual. We chose it over value-guided search after one-ply re-ranking with the value head lowered win rate.

We re-ran the exact shipped library on all 230,024 own decisions of the evaluation period. Whenever the checker found a proof, the recorded action matched the next certified action **100%**. This decision-level agreement did not ensure completion of every winning sequence: the checker recomputed proofs at each decision and could lose information between observations.

Dragapult converted **807 of 807** provable lethal turns in the same turn; Slowking converted 708 of 734. All 26 misses followed Academy at Night: the next observation lost the known top-deck ordering, so the checker dropped the proof and returned control to the policy. We plan to carry proofs across decisions. Earlier policy-only submissions converted 94.5%, but different checkpoints and games prevent isolating the checker's contribution.

Running the same prover on our opponents' turns shows what it removes. Opponents missed 105 of 1,200 provable lethals (8.8%), and 20 of those games became our comeback wins. Top-10 teams missed 6.9% (33 of 475), including the winner Luca (2 of 19) and Azat Akhtyamov (8 of 58), and four of these misses cost them the game against us. Several top teams missed none, so the checker is a floor strong agents reach rather than a unique edge.

![Figure 7: two certified lethal lines from the evaluation period](graphics/01-strategy-14th-Place-Solution/08-Figure-7-two-certified-lethal-lines-from-the-evaluation-period.png)

## 5. Deck selection and tuning

### 5.1 Measuring decks with one policy

Since the LB score is rating-based, the expected score depends heavily on the distribution of opponents' decks. We therefore estimated the metagame from actual LB data. While some teams might submit a deck from a different archetype right before the deadline, we expected such switches to be rare — and indeed, the pre-deadline metagame and the distribution of opponents we actually faced during the evaluation period turned out to be quite similar (see Figure 8).

![Figure 8: leaderboard metagame vs. opponents actually faced](graphics/01-strategy-14th-Place-Solution/09-Figure-8-leaderboard-metagame-vs.-opponents-actually-faced.png)

Based on this estimated metagame, we submitted two decks: Dragapult ex and Slowking. Slowking was the more straightforward pick — it holds favorable matchups against most of the top archetypes, including Dragapult ex itself, making it a natural fit for a rating-based leaderboard dominated by those decks.

Dragapult ex required more tuning. We picked it because it has no severely unfavorable matchup except Crustle, and it wins consistently against decks like Alakazam and Marnie's Grimmsnarl ex. Among top-ranked Dragapult ex decks, the Crushing Hammer variant was dominant, so we also adopted the Crushing Hammer build to avoid being at a disadvantage in the mirror. (We also tested a Dusknoir + Dragapult ex build, but it could not achieve a positive win rate against the Crushing Hammer variant.) One remaining weakness was the Slowking matchup — as our own choice of Slowking suggests, we expected it to be common at the top of the LB, and Trifrost can OHKO many of our Pokémon, leaving us without an edge. To address this, we added Shaymin, as described later.

### 5.2 One-card tuning: Shaymin in, Ultra Ball out

Slowking copies Trifrost with Seek Inspiration; Shaymin protects our Benched non-rule-box Pokémon from its attack damage. With the generalist on both sides (Figure 9), replacing one Ultra Ball with Shaymin raised Dragapult's observed win rate against Slowking from 47.5% to 65.5%. Its overall win rate across ten decks rose from 48.8% to 49.85%, while results against Crustle and Hydrapple fell 7.5 and 5 pp. Replacing one Crushing Hammer with Shaymin instead reduced the overall win rate by 1.4 pp relative to the original list.

![Figure 9: one-card swap test](graphics/01-strategy-14th-Place-Solution/10-Figure-9-one-card-swap-test.png)

### 5.3 The two lists

**Dragapult ex + Shaymin** (Crushing Hammer build, 60 cards).

![Dragapult ex + Shaymin decklist](graphics/01-strategy-14th-Place-Solution/11-Dragapult-ex-Shaymin-decklist.png)

**Slowking** (Mega Kangaskhan build, 60 cards).

![Slowking decklist](graphics/01-strategy-14th-Place-Solution/12-Slowking-decklist.png)

## 6. Evaluation-period results

Dragapult wins 88% against Slowking + Kangaskhan and 59% against Ogerpon, where Slowking scores 49% and 24%; Slowking wins 65% against Hydrapple and 71% against Sylveon, where Dragapult scores 50% and 14% (Figure 10). At least one agent exceeded 50% against every major archetype except Dragapult + Shaymin mirrors. Because the team score is the better of two independently rated agents, the pair is a hedge: whichever archetype the metagame shifted toward, one agent kept a favorable profile instead of the team depending on a single matchup.

![Figure 10: complementary matchups](graphics/01-strategy-14th-Place-Solution/13-Figure-10-complementary-matchups.png)

Among 60 submissions from the final top-30 teams, our Dragapult has the family's best Slowking + Kangaskhan result (88% vs. a pooled 60%) and our Slowking the best Hydrapple result (66% vs. 55%); both are average or below in mirrors and against Crustle (Figure 11).

![Figure 11: comparison with same-archetype top-30 submissions](graphics/01-strategy-14th-Place-Solution/14-Figure-11-comparison-with-same-archetype-top-30-submissions.png)

Win rates going first vs. second were 58.0% / 56.4% for Dragapult and 58.5% / 53.5% for Slowking (both agents choose to go first when allowed, like 98% of leaderboard agents). Time: median 88 s / 69 s of 600 s, max decision 23 s, one timeout in 2,822 games. Daily win rates ranged from 52% to 66%.

## 7. Where the remaining losses come from

![Figure 12: prize-lead curves and game length](graphics/01-strategy-14th-Place-Solution/15-Figure-12-prize-lead-curves-and-game-length.png)

Slowking builds its lead by turn 6, Dragapult only after turn 8. Dragapult lost by decking out in 56 of its 611 losses (9%), almost all against the stall decks Sylveon (25) and Crustle (22), at a median 33 turns. Slowking's most common losing state is one own prize remaining, and it converts only 46% of games that are tied at turn 8 versus Dragapult's 63%.

## 8. Conclusion

On the submitted decks, specialists outperformed the generalist and archetype experts. The generalist supported specialist training and deck tests, which led to the Shaymin swap. Replay analysis identified Dragapult's deck-outs against stall and Slowking's dropped lethal proofs as remaining problems. Our next steps are to test deck-size tracking and proof carry-over and measure whether they recover those losses.
