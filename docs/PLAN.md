# Current Plan & To-Dos

Active roadmap for pushing local full-fidelity XMage RL play from ~70% vs. `heuristic` on deck-local matchups toward strong, general play across weird/custom formats and complex combo decks.

---

## Priority 1 — Human-in-the-Loop Blind Evaluation & Targeted Fine-Tuning
- [ ] Run the **Blind Top-5 Evaluation Wizard** (`magic-cabt-eval-wizard`) across Easy → Expert situations and custom deck spots to collect human judgment vs. model rankings.
- [ ] Add an export/fine-tune bridge that turns Blind Wizard disagreements and recorded `--human` games (`local_battle --record-replay`) into direct supervised/DPO fine-tuning batches on top of `--resume`.
- [ ] Close the four concrete tactical blind spots already exposed by the 20-situation suite:
  1. **0-land / 1-land mulligans** (`easy_05_mulligan_zero_lander`) — inject balanced mulligan examples into warmup or mulligan reward shaping.
  2. **Combat restraint** (`medium_03_combat_restraint_wall`) — break `HeuristicAgent`'s "always attack" bias during BC/RL.
  3. **Lethal face burn priority** (`expert_03_lethal_face_burn`) — reward direct lethal targeting over non-lethal creature damage.
  4. **Combo target selection** (`expert_01_splinter_twin_target_exarch`, `hard_04_hand_disruption_exile_combo`) — train multi-format runs including 2015 Modern Twin/Pod so the pointer-bound Entity V2 encoder learns combo synergies directly.

---

## Priority 2 — Scale Multi-Format PFSP League Training
- [ ] Train a general **1,000–3,000 episode** Entity V2 + PFSP League base checkpoint across all 5 `causal_benchmark` archetypes + `modern_2015` (Splinter Twin & Birthing Pod) + custom user decks.
- [ ] Reuse loaded `RLAgent` instances across parallel evaluation workers in `evaluate_vs_parallel` (avoids re-instantiating MiniLM weights per game when evaluating `rl:<ckpt>` vs `rl:<ckpt>`).
- [ ] Investigate and fix the XMage JVM heap spike on rare `boros_convoke` / late-game `Twin vs Pod` seeds (e.g., periodic JVM recycling after `N` games per worker slot in `ParallelRolloutPool`).

---

## Priority 3 — Research To-Dos
- [ ] **Investigate k-means / e-means (expectation-maximization clustering) and evaluate whether it is relevant:**
  - **Card Role Clustering:** Test clustering frozen 384-dim MiniLM card oracle-text embeddings via k-means / Gaussian mixture e-means into functional MTG roles (e.g. cheap removal, countermagic, mana acceleration, combo enablers, win-conditions, card draw) and measure whether cluster IDs / soft posteriors improve zero-shot transfer on unseen weird decks.
  - **State / Situation Stratification:** Test clustering latent `h_state` embeddings across self-play rollouts to (a) mine diverse, non-redundant high-entropy situations for the Blind Evaluation Wizard instead of duplicate board states, and (b) balance replay/PPO batches across early-game, mid-game, stack-war, and endgame clusters.
  - **Lightweight Opponent Belief / Archetype Clustering:** Evaluate whether soft e-means clustering over `GameMemory` (cards seen from the opponent so far) provides a fast, low-parameter belief feature for predicting likely opponent interaction/combo pieces without heavy world-model overhead.
- [ ] **Recurrent / Sequence Memory Across Turns:** Upgrade `GameMemory` summary counts into an optional lightweight GRU/attention history over the last $K$ opponent plays and revealed cards to improve bluffing, counterspell holding, and combat-trick play.

---

## Priority 4 — Throughput & Tactical Search
- [ ] **Break the Python GIL Rollout Ceiling (4 → 12+ games/sec):** Evaluate `torch.multiprocessing` workers with `model.share_memory()` + batched cross-worker inference on Apple Silicon, and benchmark `--update-device mps` on larger hidden dimensions (`hidden=256`, 4 layers).
- [ ] **Native XMage State Cloning + Guided MCTS:** Replace deterministic prefix-replay branching (`replay_search.py`) with native XMage game-state cloning inside `CabtProtocolServer` so `LookaheadRLAgent` can run fast 20–50 simulation value/policy-guided search on combo and control turns (Splinter Twin, Birthing Pod, Cryptic Command stack wars).
