# Learn, Adapt, Explain: A High-Speed Population-Based AI System for Pokémon TCG

Small, fast Transformers learn Pokémon TCG through population-based RL, with expert-guided deck design and large-scale matchup evaluation.

- Leaderboard placement in this archive: **24** (Boss's Orders Are All You Need)
- Article authors: charmq, ymg_aq, アルモンド, Kazuki Kumegawa
- Kaggle source: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy/writeups/learn-adapt-explain-population-based-ai-system
- Kaggle write-up license: MIT

---

### Summary  
  
Our team, Boss's Orders Are All You Need, **placed 24th** in Kaggle Pokémon TCG AI Battle's Simulation Track with Slowking and Hydrapple ex as our final decks. The challenge was to develop play that handles changing opponents, rather than one favorable matchup or ideal opening, from limited demonstrations and compute.  
  
Our solution runs a small, **approximately 1M-parameter Transformer** quickly and invests that speed in diverse experience and iteration. GBDT distillation initializes learning; population-based PPO adapts play; evaluation across 320 agents and approximately 2.2 million matches, alongside human inspection, informs further development. The novelty is not inventing individual algorithms, but connecting learning, evaluation, and deck design into a reusable cycle (Fig. 1).  
  
### 1. Addressing Limited Data with Staged Teaching  
  
Directly training a Transformer on approximately 100–1,000 leaderboard or human replays fitted recorded actions but performed poorly against other agents. We instead built a **GBDT** teacher from state–action features. Explicit HP, Energy, attack, knockout, and search-target features let an ensemble of decision trees rank legal candidates. This converts limited expert play into a policy capable of generating games.  
  
Development records placed GBDT teachers approximately 200 internal rating points below final PPO models. Compared with starting from direct replay learning, reaching an initial reinforcement-learning milestone took **approximately 50–80% less time**, depending on the deck. These are development estimates, not evidence of general superiority from controlled comparisons across multiple seeds.  
  
The teacher generates 15,000–30,000 games with different opening hands, player orders, opponents, and trajectories. We **distill** its selections and terminal outcomes into Transformer Policy and Value heads. Reinforcement learning addresses inherited teacher weaknesses. Strong rule-based policies can supply supplementary supervision through the same pipeline. We split data by game and check agreement between training and C++ inference in features, card vocabulary, and action selection.  
  
The important expansion is into **newly visited states**, not repetition of the original replays. GBDT supplies structured decisions from limited data; the Transformer transfers that knowledge into a fast policy that gradients can update. PPO then improves this starting point against actual outcomes rather than agreement with the teacher.  
  
### 2. Designing a Small Model Around Game Decisions  
  
The Transformer has **980,916 parameters**, width 128, six blocks, and four attention heads. Global state, both boards, our resources, legal candidates, and a stopping token form a sequence of up to 120 tokens. Including candidates alongside board information lets the model compare moves against opposing HP, remaining Prizes, and the next attacker (Fig. 2).  
  
**Policy** points to legal candidates and conditions each additional selection on previous choices. Value predicts a position-value distribution primarily for reinforcement learning. Opponents' hidden hands and decks are excluded. Our deck and Prize contents are estimated from the initial list and observed cards, incorporating information revealed by searches. This distinguishes observable facts from estimates when handling incomplete information.  
  
Candidate features include damage, knockouts, Prizes, and resource changes calculable from public information. These encode local rule consequences, not simulated hidden futures. Multiple selection excludes already chosen candidates and forbids stopping before the minimum selection count. Submission inference chooses the highest-scoring valid candidate. **Matching outputs to legal actions** lets the same small model handle attacks, searches, and resource selections.  
  
### 3. Addressing Opening and Matchup Bias with Diverse Experience  
  
After distillation, **PPO/GAE** improves the policy from terminal wins, draws, and losses, without rewarding particular combos. Opponents comprise approximately 20–40 agent types representing major decks, rather than copies of one model. Leaderboard prevalence, internal strength, and difficult matchups determine allocation of 5,000 games per cycle. Random hands and Prizes are addressed by improving average outcomes across many games (Fig. 3).  
  
GAE connects outcomes better or worse than Value predicted to learning from earlier actions. PPO **constrains changes between old and updated policies**, limiting abrupt shifts from limited experience. Together, they move the learning criterion from matching a teacher toward preserving resources, developing the board, and ultimately winning.  
  
Typical base training spans 300–2,500 cycles, or 1.5–12.5 million games. Extended lineages reached approximately 3,000 cycles and experience equivalent to **1.5 billion positions**. This measures generated experience, not equal optimizer exposure to every position.  
  
Without recurrent memory or explicit long-horizon search, the policy acquired sequences such as **Ultra Ball → Meowth ex → Lillie's Determination**. This illustrates the value of connecting current actions to terminal outcomes. Learned coordination, however, is different from constructing long-term plans in arbitrary situations.  
  
We derive **six or seven matchup Experts** from a general base, each receiving approximately 300 additional cycles emphasizing important opponents. Revealed key cards select the policy: Abra, Kadabra, and Alakazam identify the Alakazam family, for example. Unknown matchups or insufficient information use the base. Routing selects independently trained checkpoints instead of running every Expert per decision. We do not assume perfect identification of hybrid decks (Fig. 4).  
  
This is checkpoint specialization, not mixing Experts inside individual layers. Shared setup, search, and resource-management skills become the starting point for matchup-specific attack order and card preservation. PPO opponent weights determine what the model experiences, whereas evaluation weights described below correct bias from similar variants. **Training priorities** and measurement corrections serve distinct purposes.  
  
### 4. Supporting the Small-Model Choice with Runtime Evidence  
  
Choosing approximately 1M parameters prioritized repeated development of multiple decks and Experts over increasing one model's size. Inference completes inside C++. **OpenBLAS** handles attention projections and feed-forward matrix products; AVX2/FMA accelerates attention dot products, normalization, activations, and small output layers. Unused tokens are excluded.  
  
With identical weights and inputs, 32-token inference took 0.978 ms on one CPU worker and one thread, versus 14.930 ms for scalar execution: **approximately 15 times faster**. At 112 tokens, inference took 3.981 ms. Integrating game progression, features, inference, and recording in C++ enabled collection of 5,000 matches in approximately 50–60 seconds on 32 vCPU or 30–40 seconds on 64 vCPU. Updates take another 10–15 seconds on one GPU. This reduces experience-collection costs; it does not mean that all training runs on CPUs alone.  
  
On a 16-core CPU, the arena achieved 84.04 matches/sec and **10,866 steps/sec** with 32 workers, including features and training records. These measurements support repeated development of multiple decks. Speed itself does not prove playing strength, nor establish approximately 1M as a universally optimal size.  
  
### 5. Separating Strength, Matchups, and Uncertainty  
  
Internal evaluation reached **320 agents and approximately 2.2 million matches**. We retain pairwise wins, draws, losses, errors, and match counts, fitting a Bayesian Bradley–Terry model for strength and uncertainty. Matchmaking prioritizes closely matched, uncertain, or sparsely measured opponents, refitting after each batch and collecting up to 5,000 games (Fig. 5).  
  
Numerous variants of one family can make performance against that family dominate the aggregate score. We **reduce contributions from agents with similar matchup profiles** and cluster related profiles into families. Raw outcomes remain available, allowing analysis of whether strengths and weaknesses persist across several related policies rather than only a few representatives.  
  
We use rankings to locate candidates, **matchup tables** to identify where performance changes, and replays to inspect the underlying decisions. This separates broad improvement from a narrow advantage against one particular opponent family and keeps deck compatibility visible, instead of treating every loss as evidence that the model simply needs additional reinforcement learning.  
  
After 5,000 games, typical uncertainty was **approximately 5–6 rating points as a standard deviation**. Roughly twice that width guides interpretation, conditional on the evaluation pool and model assumptions. We combine rankings with matchup tables, because one score cannot fully describe A beating B, B beating C, and C beating A. The 320 agents are not 320 independent strategies, and this evaluation does not reproduce the entire human metagame.  
  
Draws contribute half a win to each side; unresolved games are retained but excluded from fitting. We **do not equate internal scores with leaderboard ratings** and return from unfavorable table entries to replays. Large match counts support evaluation, but cannot alone establish strength across every opening or unseen matchup.  
  
These results answer different questions. The Simulation Track placement is the competitive outcome; faster initialization through GBDT is a development observation; inference comparisons measure computational effects with identical inputs. Diverse opponents and base-policy fallback are robustness-oriented design choices. Small internal rating uncertainty **does not guarantee generalization to unknown environments**.  
  
### 6. Aligning Construction and Policy in Two Decks  
  
Experts proposed lists using leaderboard trends and internal matchup tables, evaluating card changes as separate agents. We distinguished **playing errors from structural disadvantages**, considering opening consistency, severe weaknesses, mirrors, and counter cards. Access to Ultra Ball and Meowth ex setup support mattered because reducing games lost without developing a board was important alongside the ceiling of an ideal opening.  
  
One final deck, **[Slowking](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55546891)**, changes winning routes through attacks copied by “Seek Inspiration.” Kyurem's “Trifrost” can knock out three low-HP Pokémon simultaneously, combining Prize acquisition with board disruption. Remaining Prizes and Bench protection change its value. A revealed Shaymin requires reconsidering that route and choosing another copied attack against a high-HP opponent or a central board piece. Flexible construction demands matchup-dependent attack choices and resource management (Fig. 6).  
  
The other final deck, **[Hydrapple ex](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=55547200)**, combines Grass Energy supply from Ogerpon ex, amplification from Meganium, and Hydrapple ex's “Syrup Storm.” Ogerpon ex also serves as a secondary attacker. Energy placement, evolution order, Bench capacity, and resources lost upon knockout must be coordinated to win the Prize race through damage and durability. More Fire opponents can undermine that durability through Weakness. We did not assume learning would erase structural disadvantages, selecting Slowking's flexibility and Hydrapple ex's damage and resilience as our final approaches (Fig. 7).  
  
For both decks, including the right cards does not dictate the right move. **Construction supplies possible winning routes**; the policy learns which route to pursue and which resources to preserve on the current board. Additional Expert training adjusts these priorities to a matchup without changing the deck.  
  
Keeping card changes as separate agents also preserves which construction was evaluated. Losses from insufficient Energy supply motivate **reconsidering the list**; losses from misallocating available resources motivate policy changes. Combining matchup tables with replays helped distinguish when to train more from when to change what the agent plays.  
  
We introduced [Hop's Phantump](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=53921102) and [Comfey and Brambleghast deck-out](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/leaderboard?submissionId=54534213) as the competition's first examples of these concepts (Figs. 8–9). Other participants used Comfey-based deck-out; novelty lies in these combinations and winning plans. Deck exhaustion creates competition beyond taking Prizes. Similar lists became more common, without proving that our submissions caused their adoption.  
  
### 7. Making Decisions Traceable and the Approach Reusable  
  
Human experts **inspect replays in a UI** and save comments on important positions. Returning this evidence to supervision, features, opponent allocation, and deck design is what Explain means here. Coding Agents support implementation and audits through training templates; model outputs are not explanations by themselves. Merging into main triggers GitHub Actions and Cloud Run evaluation, generally reaching the website within approximately 20 minutes (Figs. 10–11).  
  
Our [detailed Kaggle writeup](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/writeups/24th-solution-a-population-based-rl-ecosystem) documents architecture, training, benchmarks, and evaluation. We also released [ptcg-population-rl](https://github.com/ymgaq/ptcg-population-rl) under Apache-2.0, **covering the complete pipeline** from C++ matches through GBDT, distillation, PPO, and evaluation. This sample supports four official decks, but excludes trained weights, replays, matchup Experts, and large-scale operation; the external engine is obtained separately. It enables inspection and extension of the approach rather than duplicating the complete competition system.  
  
Future applications include **scenario analysis for new cards or rules** and spectator support combining Value trajectories with candidate moves. Human-metagame prediction and automated commentary are not established results. Interpreting value distributions as win probabilities or confidence also requires calibration.  
  
### Conclusion  
  
Staged teaching addresses limited data; populations and Experts address changing matchups; **small models and fast inference** address iteration costs. Decks supply winning routes, policies learn their use, and evaluation with human inspection guides improvement. This integration supported our 24th-place solution and a reusable development foundation.
