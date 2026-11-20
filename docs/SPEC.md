# System Specification — Local Full-Fidelity MTG RL

This document specifies the active architecture, engine interface, training algorithm, evaluation tools, and verified benchmarks in `mtg-rl-tools`.

---

## 1. Core Design Principles

1. **XMage Owns Rules & Legality:** All games execute inside a real XMage JVM via `CabtBridge` (`python/magic_cabt/protocol.py`). Models never enumerate a static card/action vocabulary; they dynamically score whatever legal option list XMage supplies at each decision and fail closed on unsupported callbacks.
2. **Perspective Safety:** Policies, entity encoders, game memory, and causal factors only ever observe the acting player's public state plus their own hand and explicitly revealed opponent hand cards (`revealedHand`) — never hidden opponent hand or library contents.
3. **Full-Fidelity Play Across Arbitrary Decks:** One compact (~630K-parameter) model runs zero-shot on arbitrary Standard, Modern, or custom decks by embedding real card oracle text directly from XMage's `all_card_data` RPC.

---

## 2. Architecture Specification

### 2.1 Semantic Card Oracle-Text Embeddings (`python/magic_cabt/rl/card_embeddings.py`)
- **`CardEmbeddingStore`:** Pulls full card metadata (`name`, `manaCost`, `manaValue`, `types`, `subtypes`, `power`, `toughness`, `loyalty`, `rulesText`) directly from XMage's `{"command": "all_card_data"}` once per unseen deck.
- **Backend:** Frozen `sentence-transformers/all-MiniLM-L6-v2` (384-dim, persisted in SQLite at `~/.magic-cabt/card-embeddings.sqlite3` and cached O(1) in RAM as contiguous `np.float32` vectors; deterministic `hash` fallback for dependency-free unit tests).
- **Parsed Static Keywords:** Extracts 12 combat/ability keywords at ingestion time (`flying`, `first strike`, `double strike`, `deathtouch`, `trample`, `lifelink`, `haste`, `vigilance`, `reach`, `flash`, `hexproof`/`ward`, `indestructible`) with reminder-text stripping to avoid false positives.
- **Checkpoint Portability:** Cached card metadata and vectors are serialized inside `.pt` checkpoints (`cardStore` payload) so saved checkpoints run cleanly anywhere.

### 2.2 Dual-Stream Entity Set-Transformer V2 (`python/magic_cabt/rl/entity_encoder.py`)
- **7 Visible Zones (up to `max_entities=64`):** Stack (highest priority) → Battlefield (non-lands first, then lands) → Own hand → Opponent `revealedHand` → Own graveyard (up to 8) → Opponent graveyard (up to 6) → Exile (up to 4).
- **Per-Entity Features (`384 + 30 = 414` dims):** 384-dim MiniLM oracle embedding + 30 structural features (8 zone one-hots, own/tapped/P/T/MV, 5 card types, counters, attachment/aura flag, in-combat flag, 9 mapped keyword flags).
- **Global & Turn-History Features (`40` dims):** Turn, life totals, zone counts, active/phase/stack flags, 6 SCM causal factors, prompt type/bounds, plus 8 opponent-memory / graveyard summary features (`GameMemory`).
- **Dual-Stream Projection:** Splits hidden capacity 50/50 between dense 384-dim oracle embeddings and low-dim structural features so text embeddings never drown out action types, combat stats, or ownership.
- **Permutation-Invariant Self-Attention + Option Cross-Attention + Pointer Binding:**
  - 2-layer Pre-Norm `TransformerEncoder` over all entities → `MultiheadAttention` pooling into `h_state`.
  - Dynamic legal options (`[384-dim semantic vector | 20 option flags]`) cross-attend over encoded entities (`opt_ctx`).
  - **Explicit Pointer Binding:** Maps `objectId → entity_idx` and directly gathers `e_enc[target_idx]` and `e_enc[source_idx]` into the option fusion (`[q_opt, opt_ctx, target_ent, source_ent, h_state] → actor_mlp`), allowing the policy to distinguish identical permanents by tapped/combat/counter state.
- **Full Prompt-Type Coverage:** Single-choice (`Categorical`), optional single-choice (`Categorical + CHOOSE_NONE`), attackers/blockers (`Independent Bernoulli`), and forced multi-select (`Plackett-Luce` without replacement).
- **Backward Compatibility:** Automatically detects and loads legacy V1 entity checkpoints (`globalFeatureDim=32, entityExtraDim=15, pointerBinding=False`) and legacy hashed MLP checkpoints (`CausalOptionActorCritic`).

### 2.3 Causal Credit Assignment — CGFA-PPO (`python/magic_cabt/rl/causal_reward.py`, `ppo.py`)
Implements the 4-layer Strategic Causal Model and Appendix E CGFA-PPO from `MTG-Causal-RL` (`arXiv:2605.06066`):
- **6 `WinProb` Causal Factors:** `card_adv`, `board_press`, `tempo`, `life_buffer`, `threat_density`, `removal_avail`.
- **Three Selectable Modes:** `terminal` (sparse win/loss control), `causal_potential` (annealed Ng-et-al. SCM potential shaping), and `causal_factored` (full CGFA-PPO: per-factor value heads $V_k(s)$, per-factor backward GAE $A_k$, learnable softmax mixture weights $w_k$, bounded state-conditional residual gate $g(s)$, and differentiable Pearson intervention-calibration loss vs. Pearl-style SCM $\epsilon_k$).
- **Horizon & Loop Hygiene:**
  - Arena-style `trivial_prompt_selection`: skips forced 1-option prompts and mana-only `PRIORITY` windows (~90% noise reduction).
  - Colored-first `auto_pay_mana_selection` with `PROMPT_SPECIAL_MANA` (Convoke/Phyrexian) support, self-tap guard, and per-state cancelled-action blacklisting.
  - KL-anchor annealing (`--kl-coef` → `--kl-min-coef`) and cosine LR decay (`--lr` → `--lr-min`) so RL starts stable from BC warmup and then breaks past the `HeuristicAgent` ceiling.

### 2.4 Parallel Rollouts & PFSP Elo League (`parallel_rollout.py`, `league.py`, `train_ppo.py`)
- **`ParallelRolloutPool`:** Manages `N` persistent XMage JVMs via `ThreadPoolExecutor` with queue-based dynamic work-stealing, automatic JVM crash/OOM recovery, fail-closed `ENGINE_TIMEOUT` handling, and automatic single-threaded PyTorch rollout inference (preventing OpenMP oversubscription while keeping batched PPO updates multi-threaded or on Apple Silicon `--update-device mps`).
- **`LeaguePool` (`--opponent league`):** Prioritized Fictitious Self-Play (PFSP) calibrated to `heuristic = 1000 Elo` and `random = 600 Elo`, prioritizing challenging snapshots near ~50% win rate (`w = (1 - wr)^1.5 * max(0.15, wr) + 0.08`).
- **Resume / Fine-Tuning:** `--resume <checkpoint.pt>` reloads weights and cached card embeddings for continued training or rapid adaptation to custom decks.

### 2.5 Lookahead Search, Blind Evaluation Wizard & Local Play UX
- **Lookahead Search (`search:<checkpoint.pt>`, `search_agent.py`):** Reranks top-K policy options using the trained `intervention_head` causal deltas weighted by learned `factor_weights()`, with optional exact XMage `branch_replay` multi-ply lookahead (`select_with_replay_search`).
- **Curated Tactical Situations & Blind Top-5 Evaluation Wizard (`situations.py`, `eval_wizard.py`):**
  - 20 curated, perspective-safe MTG testcases across 4 tiers (`easy`, `medium`, `hard`, `expert`) — zero random `PASS_PRIORITY` sampling.
  - **Blind Evaluation Wizard (`magic-cabt-eval-wizard`):** Computes the model's top-5 distinct legal plays, **shuffles their order**, hides all ranks/probabilities/ground truth, asks for the human's blind pick, and scores Top-1/Top-2/Top-3 agreement, MRR, and per-tier disagreements.
- **Local Play & Spectator Video (`local_battle.py`, `render_video.py`):** Interactive Arena-style terminal play (`--human`, optional `--coach <ckpt.pt>`, `--record-replay`) and deck-vs-deck battle runner with 1280×720 HD MP4 rendering (`--watch --render-video`).

---

## 3. Verified Live Benchmarks (Apple M1 Pro, XMage Full Fidelity)

| Model / Run | Params | Eval Matchup (Unseen Seeds, `max_turns=25`) | Score | W–L–D (Stalls) |
| --- | ---: | --- | ---: | --- |
| Hashed MLP (`iter8`, 320 ep, CGFA-PPO) | 240K | Red vs Dimir vs `heuristic` (20g) | 57.5–62.5% | 9–11W / 6L / 3–5D (0) |
| Entity V1 + MiniLM (160 ep) | 595K | Head-to-head vs Hashed MLP `iter8` (20g) | **70.0%** | 13W–5L–2D (0) |
| Entity V1 + MiniLM (160 ep) | 595K | Zero-shot 2015 Modern Twin vs Pod vs `heuristic` (12g) | **66.7%** | 7W–3L–2D (1) |
| **Entity V2 + Pointer + PFSP League (240 ep)** | **630K** | **Red vs Dimir vs `heuristic` (20g)** | **70.0%** | **13W–5L–2D (0)** |
| **Entity V2 + Pointer + PFSP League (240 ep)** | **630K** | **Head-to-head vs Entity V1 (12g)** | **66.7%** | **6W–2L–4D (0)** |
| **Entity V2 + Pointer + PFSP League (240 ep)** | **630K** | Zero-shot 2015 Modern Twin vs Pod vs `heuristic` (12g) | 45.8% | 3W–4L–5D (2) |

Benchmark decks live in `examples/causal_benchmark/` (all 5 Standard decks from `arXiv:2605.06066`) and `examples/modern_2015/` (pre-ban Jan 2015 UR Splinter Twin & Birthing Pod).
