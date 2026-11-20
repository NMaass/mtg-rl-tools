"""Local Masked PPO + CGFA-PPO Causal Credit Assignment trainer & benchmark CLI.

Train across all 5 MTG-Causal-RL Standard archetypes with full-fidelity XMage:

    python -m magic_cabt.rl.train_ppo \
        --deck-pool examples/causal_benchmark \
        --holdout-deck boros_convoke \
        --compare-causal \
        --episodes 32 --eval-games 6 \
        --out target/rl/causal-5deck

Or train on two specific decks (including your own custom/weird decks):

    python -m magic_cabt.rl.train_ppo \
        --deck0 examples/causal_benchmark/mono_red_aggro.txt \
        --deck1 examples/causal_benchmark/dimir_midrange.txt \
        --causal-mode causal_factored \
        --episodes 60 --out target/rl/red-vs-dimir
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time

from magic_cabt.protocol import CabtBridge, SERVER_MAIN_CLASS, load_decklist
from magic_cabt.rl.causal_reward import (
    CAUSAL_MODES,
    StrategicCausalModel,
    summarize_game_attribution,
)
from magic_cabt.rl.parallel_rollout import ParallelRolloutPool
from magic_cabt.rl.ppo import DEFAULT_PPO_CONFIG, PPOTrainer

__all__ = [
    "build_parser",
    "load_deck_pool",
    "split_deck_pool",
    "run_training",
    "run_causal_comparison",
    "main",
]


def _default_classpath():
    env_cp = os.environ.get("MAGIC_CABT_CLASSPATH")
    if env_cp:
        return env_cp
    here = os.path.abspath(os.path.dirname(__file__))
    repo_root = os.path.abspath(os.path.join(here, "..", "..", ".."))
    candidates = [
        os.path.join(repo_root, "Mage.Server.Plugins", "Mage.Player.AI", "target", "cabt-classpath.full.txt"),
        os.path.join(os.path.dirname(repo_root), "mage", "Mage.Server.Plugins", "Mage.Player.AI", "target", "cabt-classpath.full.txt"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8") as handle:
                text = handle.read().strip()
                if text:
                    return text
    return None


def load_deck_pool(pool_spec):
    """Load named decks from a directory or comma-separated list of .txt files.

    Returns an ordered dict ``{deck_name: deck_entries}``.
    """
    paths = []
    if os.path.isdir(pool_spec):
        paths = sorted(glob.glob(os.path.join(pool_spec, "*.txt")))
    else:
        for item in str(pool_spec).split(","):
            item = item.strip()
            if not item:
                continue
            if os.path.isdir(item):
                paths.extend(sorted(glob.glob(os.path.join(item, "*.txt"))))
            else:
                paths.append(item)
    if not paths:
        raise ValueError("no deck files found for --deck-pool %r" % (pool_spec,))
    decks = {}
    for path in paths:
        name = os.path.splitext(os.path.basename(path))[0]
        decks[name] = load_decklist(path)
    return decks


def split_deck_pool(decks, holdout_name=None):
    """Split a deck pool into (train_decks, holdout_decks) for LOO transfer."""
    if not holdout_name:
        return dict(decks), {}
    target = os.path.splitext(os.path.basename(holdout_name))[0].lower()
    train = {}
    holdout = {}
    for name, cards in decks.items():
        if name.lower() == target:
            holdout[name] = cards
        else:
            train[name] = cards
    if not holdout:
        raise ValueError(
            "holdout deck %r not found in pool: %s"
            % (holdout_name, ", ".join(sorted(decks)))
        )
    if not train:
        raise ValueError("deck pool must have at least 1 training deck after holdout")
    return train, holdout


def _build_eval_pairs(train_decks, holdout_decks=None):
    train_list = [train_decks[k] for k in sorted(train_decks)]
    in_dist_pairs = []
    for i, d0 in enumerate(train_list):
        d1 = train_list[(i + 1) % len(train_list)]
        in_dist_pairs.append((d0, d1))
    holdout_pairs = []
    if holdout_decks:
        for hk in sorted(holdout_decks):
            hd = holdout_decks[hk]
            for td in train_list:
                holdout_pairs.append((hd, td))
                holdout_pairs.append((td, hd))
    return in_dist_pairs, holdout_pairs


def run_training(deck0=None, deck1=None, out_dir="target/rl/ppo-run",
                 deck_pool=None, holdout_decks=None,
                 causal_mode="causal_factored", arch="entity",
                 embedding_backend="minilm", workers=4,
                 transformer_layers=2, attention_heads=4,
                 episodes=40, batch_episodes=4,
                 eval_every=12, eval_games=6, opponent="mixed", max_turns=20,
                 seed=42, device="cpu", update_device=None,
                 lr=3e-4, lr_min=5e-5, hidden_dim=128,
                 shaping_scale=0.20, endgame_weight=0.0,
                 kl_coef=0.01, kl_min_coef=0.002,
                 skip_trivial=True, bc_warmup_episodes=0, bc_warmup_epochs=6,
                 resume=None,
                 classpath=None, bridge=None, bridge_factory=None, log=print):
    """Run one local RL training run (single matchup or multi-archetype pool)."""
    os.makedirs(out_dir, exist_ok=True)
    if deck_pool:
        train_decks = dict(deck_pool)
        train_names = sorted(train_decks)
        in_dist_pairs, holdout_pairs = _build_eval_pairs(
            train_decks, holdout_decks
        )
    else:
        train_decks = {"deck0": deck0, "deck1": deck1}
        train_names = ["deck0", "deck1"]
        in_dist_pairs = [(deck0, deck1)]
        holdout_pairs = []

    config = dict(DEFAULT_PPO_CONFIG)
    config.update({
        "arch": str(arch),
        "embeddingBackend": str(embedding_backend),
        "transformerLayers": int(transformer_layers),
        "attentionHeads": int(attention_heads),
        "causalMode": causal_mode,
        "lr": float(lr),
        "lrMin": float(lr_min),
        "totalEpisodes": max(1, int(episodes)),
        "hiddenDim": int(hidden_dim),
        "shapingScale": float(shaping_scale),
        "shapingAnnealEpisodes": max(1, int(episodes * 0.6)),
        "endgameWeight": float(endgame_weight),
        "klCoef": float(kl_coef),
        "klMinCoef": float(kl_min_coef),
        "klAnnealEpisodes": max(1, int(episodes)) if float(kl_coef) > float(kl_min_coef) else 0,
        "updateDevice": update_device,
        "skipTrivial": bool(skip_trivial),
    })

    causal_model = StrategicCausalModel()
    trainer = PPOTrainer(
        config=config,
        causal_model=causal_model,
        device=device,
        seed=seed,
    )
    if resume:
        trainer.load_checkpoint(resume)
        if log:
            log("[setup] resumed weights + cardStore from %s" % resume)
    matchup_rng = random.Random(seed + 777)

    num_workers = 1 if bridge is not None else max(1, int(workers or 1))
    owns_pool = bridge is None and num_workers > 1
    owns_bridge = bridge is None and not owns_pool
    pool = None
    active_bridge = None

    if owns_pool:
        cp = classpath or _default_classpath()
        pool = ParallelRolloutPool(
            num_workers=num_workers,
            classpath=cp,
            bridge_factory=bridge_factory,
        )
    elif bridge is None:
        cp = classpath or _default_classpath()
        factory = bridge_factory or (
            lambda: CabtBridge(
                command=["java", "-Xmx2g", "-cp", cp, SERVER_MAIN_CLASS]
                if cp else None,
                classpath=cp,
            )
        )
        active_bridge = factory()
    else:
        active_bridge = bridge

    if log:
        n_params = sum(p.numel() for p in trainer.model.parameters())
        log(
            "[setup] arch=%s emb=%s params=%d workers=%d device=%s upd_device=%s opponent=%s mode=%s"
            % (
                trainer.config["arch"],
                trainer.config.get("embeddingBackend", "hash"),
                n_params,
                num_workers,
                trainer.device,
                trainer.update_device,
                opponent,
                causal_mode,
            )
        )

    start_time = time.time()
    history = []
    best_score = -1.0
    best_path = os.path.join(out_dir, "best.pt")
    latest_path = os.path.join(out_dir, "latest.pt")
    last_attribution = None

    def _run_eval_suite():
        if pool is not None:
            ev_rand = trainer.evaluate_vs_parallel(
                pool, "random", None, None,
                games=eval_games, seed=seed + 10000, max_turns=max_turns,
                deck_pairs=in_dist_pairs,
            )
            ev_heur = trainer.evaluate_vs_parallel(
                pool, "heuristic", None, None,
                games=eval_games, seed=seed + 20000, max_turns=max_turns,
                deck_pairs=in_dist_pairs,
            )
            ev_transfer = None
            if holdout_pairs:
                ev_transfer = trainer.evaluate_vs_parallel(
                    pool, "heuristic", None, None,
                    games=eval_games, seed=seed + 30000, max_turns=max_turns,
                    deck_pairs=holdout_pairs,
                )
            return ev_rand, ev_heur, ev_transfer

        ev_rand = trainer.evaluate_vs(
            active_bridge, "random", None, None,
            games=eval_games, seed=seed + 10000, max_turns=max_turns,
            deck_pairs=in_dist_pairs,
        )
        ev_heur = trainer.evaluate_vs(
            active_bridge, "heuristic", None, None,
            games=eval_games, seed=seed + 20000, max_turns=max_turns,
            deck_pairs=in_dist_pairs,
        )
        ev_transfer = None
        if holdout_pairs:
            ev_transfer = trainer.evaluate_vs(
                active_bridge, "heuristic", None, None,
                games=eval_games, seed=seed + 30000, max_turns=max_turns,
                deck_pairs=holdout_pairs,
            )
        return ev_rand, ev_heur, ev_transfer

    bc_stats = None
    try:
        if bc_warmup_episodes > 0:
            if pool is not None:
                bc_stats = trainer.bc_warmup_parallel(
                    pool,
                    in_dist_pairs,
                    episodes=bc_warmup_episodes,
                    epochs=bc_warmup_epochs,
                    max_turns=max_turns,
                    seed=seed + 5000,
                )
            else:
                bc_stats = trainer.bc_warmup(
                    active_bridge,
                    in_dist_pairs,
                    episodes=bc_warmup_episodes,
                    epochs=bc_warmup_epochs,
                    max_turns=max_turns,
                    seed=seed + 5000,
                )
            if log:
                log(
                    "[%s | bc-warmup] episodes=%d samples=%d bcLoss=%.4f"
                    % (causal_mode, bc_warmup_episodes, bc_stats["samples"], bc_stats["bcLoss"])
                )

        init_rand, init_heur, init_xfer = _run_eval_suite()
        if log:
            xfer_msg = (
                " | LOO transfer vs heur=%.0f%% (%dW-%dL-%dD)"
                % (100.0 * init_xfer["score"], init_xfer["wins"], init_xfer["losses"], init_xfer["draws"])
                if init_xfer else ""
            )
            log(
                "[%s | ep 0/%d] init: vs random=%.0f%% (%dW-%dL-%dD) | "
                "vs heur=%.0f%% (%dW-%dL-%dD)%s"
                % (
                    causal_mode, episodes,
                    100.0 * init_rand["score"], init_rand["wins"], init_rand["losses"], init_rand["draws"],
                    100.0 * init_heur["score"], init_heur["wins"], init_heur["losses"], init_heur["draws"],
                    xfer_msg,
                )
            )

        last_episode_steps = []
        ep_done = 0
        next_eval_ep = eval_every if eval_every > 0 else episodes + 1

        while ep_done < episodes:
            chunk_n = min(batch_episodes, episodes - ep_done)
            matchups = []
            chunk_seeds = []
            for offset in range(1, chunk_n + 1):
                ep_num = ep_done + offset
                if deck_pool:
                    n0 = matchup_rng.choice(train_names)
                    n1 = matchup_rng.choice(train_names)
                    matchups.append((train_decks[n0], train_decks[n1]))
                else:
                    matchups.append((deck0, deck1))
                chunk_seeds.append(seed + ep_num)

            if pool is not None:
                ep_results = trainer.collect_episodes_parallel(
                    pool,
                    matchups,
                    opponent_mode=opponent,
                    max_turns=max_turns,
                    seeds=chunk_seeds,
                )
            else:
                ep_results = [
                    trainer.collect_episode(
                        active_bridge,
                        d0, d1,
                        opponent_mode=opponent,
                        max_turns=max_turns,
                        game_seed=gs,
                    )
                    for (d0, d1), gs in zip(matchups, chunk_seeds)
                ]

            batch_steps = []
            last_shaping = 0.0
            for res in ep_results:
                batch_steps.extend(res["steps"])
                if res["steps"]:
                    last_episode_steps = res["steps"]
                last_shaping = res["shapingScale"]
            ep_done += chunk_n

            upd = trainer.update(batch_steps)
            last_attribution = summarize_game_attribution(last_episode_steps)
            entry = {
                "episode": ep_done,
                "totalSteps": trainer.total_steps,
                "trivialSkipped": trainer.total_trivial_skipped,
                "shapingScale": round(last_shaping, 4),
                "learnerElo": round(trainer.league.learner_elo, 1),
                "update": upd,
            }
            history.append(entry)

            if ep_done % (batch_episodes * 3) == 0:
                trainer.snapshot_to_pool(label="snap_ep%d" % ep_done)

            if log:
                log(
                    "[%s | ep %d/%d] steps=%d (skipped=%d) elo=%.0f lr=%.1e kl=%.4f "
                    "loss=%.4f v=%.4f cf=%.4f iv=%.4f corr=%.3f gate=%.2f ent=%.3f"
                    % (
                        causal_mode, ep_done, episodes, trainer.total_steps,
                        trainer.total_trivial_skipped,
                        trainer.league.learner_elo,
                        upd.get("lr", trainer.current_lr()),
                        upd.get("klCoef", trainer.current_kl_coef()),
                        upd.get("totalLoss", 0.0),
                        upd.get("valueLoss", 0.0),
                        upd.get("causalFactorLoss", 0.0),
                        upd.get("interventionLoss", 0.0),
                        upd.get("meanFactorCorr", 0.0),
                        upd.get("meanGate", 0.0),
                        upd.get("entropy", 0.0),
                    )
                )

            if eval_every > 0 and (ep_done >= next_eval_ep or ep_done == episodes):
                while next_eval_ep <= ep_done:
                    next_eval_ep += eval_every
                ev_rand, ev_heur, ev_xfer = _run_eval_suite()
                if ev_xfer is not None:
                    combined = 0.25 * ev_rand["score"] + 0.45 * ev_heur["score"] + 0.30 * ev_xfer["score"]
                else:
                    combined = 0.35 * ev_rand["score"] + 0.65 * ev_heur["score"]
                meta = {
                    "episode": ep_done,
                    "causalMode": causal_mode,
                    "arch": trainer.config["arch"],
                    "embeddingBackend": trainer.config.get("embeddingBackend"),
                    "learnerElo": round(trainer.league.learner_elo, 1),
                    "evalRandom": ev_rand,
                    "evalHeuristic": ev_heur,
                    "evalTransfer": ev_xfer,
                    "combinedScore": round(combined, 4),
                }
                trainer.save_checkpoint(latest_path, metadata=meta)
                if combined >= best_score:
                    best_score = combined
                    trainer.save_checkpoint(best_path, metadata=meta)
                history.append({"episode": ep_done, "eval": meta})
                if log:
                    xfer_msg = (
                        " | LOO transfer vs heur=%.0f%% (%dW-%dL-%dD)"
                        % (100.0 * ev_xfer["score"], ev_xfer["wins"], ev_xfer["losses"], ev_xfer["draws"])
                        if ev_xfer else ""
                    )
                    log(
                        "  -> eval @ ep %d: vs random=%.0f%% (%dW-%dL-%dD) | "
                        "vs heur=%.0f%% (%dW-%dL-%dD)%s"
                        % (
                            ep_done,
                            100.0 * ev_rand["score"], ev_rand["wins"], ev_rand["losses"], ev_rand["draws"],
                            100.0 * ev_heur["score"], ev_heur["wins"], ev_heur["losses"], ev_heur["draws"],
                            xfer_msg,
                        )
                    )
    finally:
        if owns_pool and pool is not None:
            pool.close()
        if owns_bridge and active_bridge is not None:
            active_bridge.close()

    elapsed = round(time.time() - start_time, 2)
    final_eval = next(
        (h["eval"] for h in reversed(history) if "eval" in h),
        {
            "evalRandom": init_rand,
            "evalHeuristic": init_heur,
            "evalTransfer": init_xfer,
            "combinedScore": 0.0,
        },
    )
    summary = {
        "causalMode": causal_mode,
        "arch": trainer.config["arch"],
        "embeddingBackend": trainer.config.get("embeddingBackend"),
        "workers": num_workers,
        "trainDecks": sorted(train_decks.keys()),
        "holdoutDecks": sorted((holdout_decks or {}).keys()),
        "episodes": episodes,
        "totalSteps": trainer.total_steps,
        "totalTrivialSkipped": trainer.total_trivial_skipped,
        "elapsedSeconds": elapsed,
        "seed": seed,
        "resumedFrom": resume,
        "config": trainer.config,
        "league": trainer.league.summary(),
        "initialEval": {"random": init_rand, "heuristic": init_heur, "transfer": init_xfer},
        "finalEval": final_eval,
        "bestCombinedScore": round(best_score, 4),
        "bestCheckpoint": best_path,
        "latestCheckpoint": latest_path,
        "history": history,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    if last_attribution is not None:
        with open(os.path.join(out_dir, "causal_attribution.json"), "w", encoding="utf-8") as handle:
            json.dump(last_attribution, handle, indent=2, sort_keys=True)
    return summary


def run_causal_comparison(deck0=None, deck1=None, out_dir="target/rl/causal-ablation",
                          deck_pool=None, holdout_decks=None,
                          modes=CAUSAL_MODES, arch="entity",
                          embedding_backend="minilm", workers=4,
                          transformer_layers=2, attention_heads=4,
                          episodes=24, batch_episodes=4,
                          eval_games=6, opponent="mixed", max_turns=20,
                          seed=42, device="cpu", update_device=None,
                          lr=3e-4, lr_min=5e-5, hidden_dim=128,
                          shaping_scale=0.20, endgame_weight=0.0,
                          kl_coef=0.01, kl_min_coef=0.002,
                          skip_trivial=True, bc_warmup_episodes=0,
                          bc_warmup_epochs=6, resume=None,
                          classpath=None, log=print):
    """Run paired-seed training across causal modes and write a comparison."""
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for mode in modes:
        if log:
            log("\n=== Causal Mode: %s ===" % mode)
        mode_dir = os.path.join(out_dir, mode)
        results[mode] = run_training(
            deck0=deck0,
            deck1=deck1,
            deck_pool=deck_pool,
            holdout_decks=holdout_decks,
            out_dir=mode_dir,
            causal_mode=mode,
            arch=arch,
            embedding_backend=embedding_backend,
            workers=workers,
            transformer_layers=transformer_layers,
            attention_heads=attention_heads,
            episodes=episodes,
            batch_episodes=batch_episodes,
            eval_every=max(batch_episodes, episodes // 4),
            eval_games=eval_games,
            opponent=opponent,
            max_turns=max_turns,
            seed=seed,
            device=device,
            update_device=update_device,
            lr=lr,
            lr_min=lr_min,
            hidden_dim=hidden_dim,
            shaping_scale=shaping_scale,
            endgame_weight=endgame_weight,
            kl_coef=kl_coef,
            kl_min_coef=kl_min_coef,
            skip_trivial=skip_trivial,
            bc_warmup_episodes=bc_warmup_episodes,
            bc_warmup_epochs=bc_warmup_epochs,
            resume=resume,
            classpath=classpath,
            log=log,
        )

    comparison = {
        "seed": seed,
        "episodes": episodes,
        "evalGames": eval_games,
        "trainDecks": sorted(deck_pool.keys()) if deck_pool else ["deck0", "deck1"],
        "holdoutDecks": sorted((holdout_decks or {}).keys()),
        "modes": {
            mode: {
                "finalVsRandom": res["finalEval"]["evalRandom"],
                "finalVsHeuristic": res["finalEval"]["evalHeuristic"],
                "finalTransfer": res["finalEval"].get("evalTransfer"),
                "bestCombinedScore": res["bestCombinedScore"],
                "totalSteps": res["totalSteps"],
                "totalTrivialSkipped": res["totalTrivialSkipped"],
                "elapsedSeconds": res["elapsedSeconds"],
                "bestCheckpoint": res["bestCheckpoint"],
            }
            for mode, res in results.items()
        },
    }
    comp_path = os.path.join(out_dir, "causal_comparison.json")
    with open(comp_path, "w", encoding="utf-8") as handle:
        json.dump(comparison, handle, indent=2, sort_keys=True)

    if log:
        log("\n=== Paired-Seed Causal Function Comparison ===")
        for mode, row in comparison["modes"].items():
            xfer = row.get("finalTransfer")
            xfer_str = (
                " | transfer=%5.1f%%" % (100.0 * xfer["score"])
                if xfer else ""
            )
            log(
                "  %-18s | vs random=%5.1f%% | vs heur=%5.1f%%%s | best=%.3f | steps=%d | %.1fs"
                % (
                    mode,
                    100.0 * row["finalVsRandom"]["score"],
                    100.0 * row["finalVsHeuristic"]["score"],
                    xfer_str,
                    row["bestCombinedScore"],
                    row["totalSteps"],
                    row["elapsedSeconds"],
                )
            )
        log("Saved report to %s" % comp_path)
    return comparison


def build_parser():
    parser = argparse.ArgumentParser(
        prog="magic_cabt.rl.train_ppo",
        description="Train a local Masked PPO / CGFA-PPO RL agent on full-fidelity XMage.",
    )
    parser.add_argument("--deck0", default="examples/basic_deck.txt")
    parser.add_argument("--deck1", default="examples/basic_deck.txt")
    parser.add_argument("--deck-pool", default=None,
                        help="Directory or comma-separated .txt decklists for multi-archetype training.")
    parser.add_argument("--holdout-deck", default=None,
                        help="Deck name in --deck-pool to hold out for leave-one-archetype-out transfer eval.")
    parser.add_argument("--out", default="target/rl/ppo-run")
    parser.add_argument("--arch", choices=("entity", "mlp"), default="entity",
                        help="Policy/critic architecture: permutation-invariant Entity Set-Transformer or legacy MLP.")
    parser.add_argument("--embedding-backend", default="minilm",
                        help="Card oracle embedding backend: 'minilm', 'hash', or 'sentence-transformers:<model>'.")
    parser.add_argument("--workers", type=int, default=4,
                        help="Number of concurrent XMage JVM rollout workers.")
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--attention-heads", type=int, default=4)
    parser.add_argument("--causal-mode", choices=CAUSAL_MODES, default="causal_factored")
    parser.add_argument("--compare-causal", action="store_true",
                        help="Run paired-seed comparison across all causal modes.")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--batch-episodes", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=12)
    parser.add_argument("--eval-games", type=int, default=6)
    parser.add_argument("--opponent", choices=("league", "mixed", "selfplay", "heuristic", "random"),
                        default="mixed")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--update-device", default=None,
                        help="Optional device (e.g. 'mps' or 'cuda') for batched PPO/BC updates while rollouts stay on --device.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-min", type=float, default=5e-5,
                        help="Minimum learning rate for cosine LR schedule.")
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--shaping-scale", type=float, default=0.20)
    parser.add_argument("--endgame-weight", type=float, default=0.0,
                        help="Extra weight on late-game decisions (reverse-recency emphasis).")
    parser.add_argument("--kl-coef", type=float, default=0.01,
                        help="KL regularization anchor to BC warmup policy (0 disables).")
    parser.add_argument("--kl-min-coef", type=float, default=0.002,
                        help="Minimum KL regularization weight after linear annealing.")
    parser.add_argument("--no-skip-trivial", action="store_true",
                        help="Keep forced 1-option prompts in the RL trajectory buffer.")
    parser.add_argument("--bc-warmup-episodes", type=int, default=0,
                        help="Heuristic self-play episodes for fast BC warm-start before RL.")
    parser.add_argument("--bc-warmup-epochs", type=int, default=6)
    parser.add_argument("--resume", default=None,
                        help="Path to a saved .pt checkpoint to resume training or fine-tune from.")
    parser.add_argument("--classpath", default=None)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    deck_pool = None
    holdout_decks = None
    deck0 = None
    deck1 = None
    if args.deck_pool:
        full_pool = load_deck_pool(args.deck_pool)
        deck_pool, holdout_decks = split_deck_pool(full_pool, args.holdout_deck)
    else:
        deck0 = load_decklist(args.deck0)
        deck1 = load_decklist(args.deck1)

    skip_trivial = not args.no_skip_trivial
    if args.compare_causal:
        run_causal_comparison(
            deck0=deck0,
            deck1=deck1,
            deck_pool=deck_pool,
            holdout_decks=holdout_decks,
            out_dir=args.out,
            arch=args.arch,
            embedding_backend=args.embedding_backend,
            workers=args.workers,
            transformer_layers=args.transformer_layers,
            attention_heads=args.attention_heads,
            episodes=args.episodes,
            batch_episodes=args.batch_episodes,
            eval_games=args.eval_games,
            opponent=args.opponent,
            max_turns=args.max_turns,
            seed=args.seed,
            device=args.device,
            update_device=args.update_device,
            lr=args.lr,
            lr_min=args.lr_min,
            hidden_dim=args.hidden_dim,
            shaping_scale=args.shaping_scale,
            endgame_weight=args.endgame_weight,
            kl_coef=args.kl_coef,
            kl_min_coef=args.kl_min_coef,
            skip_trivial=skip_trivial,
            bc_warmup_episodes=args.bc_warmup_episodes,
            bc_warmup_epochs=args.bc_warmup_epochs,
            resume=args.resume,
            classpath=args.classpath,
        )
    else:
        run_training(
            deck0=deck0,
            deck1=deck1,
            deck_pool=deck_pool,
            holdout_decks=holdout_decks,
            out_dir=args.out,
            causal_mode=args.causal_mode,
            arch=args.arch,
            embedding_backend=args.embedding_backend,
            workers=args.workers,
            transformer_layers=args.transformer_layers,
            attention_heads=args.attention_heads,
            episodes=args.episodes,
            batch_episodes=args.batch_episodes,
            eval_every=args.eval_every,
            eval_games=args.eval_games,
            opponent=args.opponent,
            max_turns=args.max_turns,
            seed=args.seed,
            device=args.device,
            update_device=args.update_device,
            lr=args.lr,
            lr_min=args.lr_min,
            hidden_dim=args.hidden_dim,
            shaping_scale=args.shaping_scale,
            endgame_weight=args.endgame_weight,
            kl_coef=args.kl_coef,
            kl_min_coef=args.kl_min_coef,
            skip_trivial=skip_trivial,
            bc_warmup_episodes=args.bc_warmup_episodes,
            bc_warmup_epochs=args.bc_warmup_epochs,
            resume=args.resume,
            classpath=args.classpath,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
