# mtg-rl-tools

Local full-fidelity Magic: The Gathering reinforcement learning, tactical evaluation, and interactive play on top of XMage.

- **Current System Spec:** [docs/SPEC.md](docs/SPEC.md)
- **Current Plan & To-Dos:** [docs/PLAN.md](docs/PLAN.md)

---

## Quick Start

### 1. Environment
Create a virtual environment with PyTorch, NumPy, Pillow, and Sentence-Transformers, and install `magic-cabt` editable:

```sh
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch numpy pillow sentence-transformers
uv pip install --python .venv/bin/python --no-deps -e python
```

Ensure a compiled XMage checkout is present (auto-detected at `../mage/Mage.Server.Plugins/Mage.Player.AI/target/cabt-classpath.full.txt`, or set `MAGIC_CABT_CLASSPATH`).

### 2. Blind Top-5 Evaluation Wizard (Test the Model Against Your Own MTG Knowledge)
Presents curated Easy → Expert situations (no random `PASS_PRIORITY` filler), **shuffles the model's top-5 picks without revealing #1**, asks what you would pick, and reports Top-1/Top-2/Top-3 agreement & MRR:

```sh
.venv/bin/python -m magic_cabt.rl.eval_wizard \
  --agent rl:target/rl/entity_v2_league_red_dimir/best.pt \
  --out-md target/rl/blind_eval.md
```

Or run the automated multi-agent scorecard across models:

```sh
.venv/bin/python -m magic_cabt.rl.situations \
  --agents "heuristic,rl:target/rl/entity_v2_league_red_dimir/best.pt,search:target/rl/entity_v2_league_red_dimir/best.pt" \
  --out-md target/rl/situation_scorecard.md
```

### 3. Train Locally (Entity Set-Transformer V2 + MiniLM + CGFA-PPO + PFSP League)

```sh
# Single matchup or custom/weird decks (4 parallel XMage JVMs)
.venv/bin/python -u -m magic_cabt.rl.train_ppo \
  --deck0 examples/causal_benchmark/mono_red_aggro.txt \
  --deck1 examples/causal_benchmark/dimir_midrange.txt \
  --arch entity --embedding-backend minilm --workers 4 \
  --opponent league --causal-mode causal_factored \
  --bc-warmup-episodes 24 --bc-warmup-epochs 10 \
  --episodes 240 --batch-episodes 8 --eval-every 48 --eval-games 12 \
  --max-turns 25 --kl-coef 0.03 --kl-min-coef 0.002 \
  --lr 2.5e-4 --lr-min 5e-5 \
  --out target/rl/entity_v2_league

# Resume / fine-tune on a new matchup (e.g. 2015 Modern Twin vs Pod)
.venv/bin/python -u -m magic_cabt.rl.train_ppo \
  --resume target/rl/entity_v2_league/best.pt \
  --deck0 examples/modern_2015/ur_splinter_twin_2015.txt \
  --deck1 examples/modern_2015/birthing_pod_2015.txt \
  --opponent league --workers 4 --episodes 240 --batch-episodes 8 \
  --out target/rl/entity_v2_twin_pod
```

### 4. Play Against Your Model or Watch Custom Decks Battle (HD MP4)

```sh
# Play interactively in terminal (Arena-style trivial auto-pass + optional AI coach)
.venv/bin/python -m magic_cabt.play.local_battle --human \
  --deck0 examples/causal_benchmark/mono_red_aggro.txt \
  --deck1 examples/causal_benchmark/dimir_midrange.txt \
  --agent1 rl:target/rl/entity_v2_league/best.pt \
  --coach target/rl/entity_v2_league/best.pt

# Watch two decks battle & render a 1280x720 HD MP4
.venv/bin/python -m magic_cabt.play.local_battle --watch \
  --deck0 examples/modern_2015/ur_splinter_twin_2015.txt \
  --deck1 examples/modern_2015/birthing_pod_2015.txt \
  --agent0 search:target/rl/entity_v2_league/best.pt \
  --agent1 heuristic --render-video target/rl/twin_vs_pod.mp4
```

### 5. Run Tests

```sh
cd python && ../.venv/bin/python -m unittest discover -s tests -q
```
