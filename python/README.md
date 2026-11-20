# magic-cabt

Python package for full-fidelity Magic: The Gathering RL training, evaluation, and local play via XMage CABT.

See the repository docs for full details:
- System architecture & benchmarks: [../docs/SPEC.md](../docs/SPEC.md)
- Roadmap & to-dos: [../docs/PLAN.md](../docs/PLAN.md)

## Console Scripts
- `magic-cabt-train-ppo` — Parallel Entity Set-Transformer V2 + CGFA-PPO + PFSP Elo League trainer
- `magic-cabt-eval-wizard` — Blind Top-5 shuffled interactive human-vs-model evaluation wizard
- `magic-cabt-battle` — Local interactive play (`--human`, `--coach`) and HD MP4 deck-battle renderer (`--watch --render-video`)
- `magic-cabt-eval-play` — Head-to-head agent evaluation on XMage
