"""Unit tests for CGFA-PPO causal credit assignment, trivial-prompt filtering,
deck-pool LOO splits, HeuristicAgent, and Masked PPO."""

import os
import tempfile
import unittest

from magic_cabt.agents import HeuristicAgent, is_legal_selection, make_agent
from magic_cabt.rl.causal_reward import (
    CAUSAL_FACTOR_NAMES,
    CAUSAL_MODES,
    StrategicCausalModel,
    compute_backward_gae,
    compute_per_factor_gae,
    extract_causal_factors,
    pearson_corr,
    summarize_game_attribution,
)
from magic_cabt.rl.ppo import TORCH_AVAILABLE, is_trivial_prompt
from magic_cabt.rl.train_ppo import split_deck_pool


def _make_obs(seat=0, turn=3, own_life=20, opp_life=20, own_hand=5, opp_hand=5,
              own_creatures=1, opp_creatures=0, select=None):
    bf = []
    for _ in range(own_creatures):
        bf.append({
            "controllerId": "p0",
            "power": 2,
            "toughness": 2,
            "tapped": False,
            "cardTypes": ["CREATURE"],
            "ref": {"name": "Grizzly Bears", "controllerId": "p0"},
        })
    for _ in range(opp_creatures):
        bf.append({
            "controllerId": "p1",
            "power": 2,
            "toughness": 2,
            "tapped": False,
            "cardTypes": ["CREATURE"],
            "ref": {"name": "Grizzly Bears", "controllerId": "p1"},
        })
    bf.append({
        "controllerId": "p0",
        "power": 0,
        "toughness": 0,
        "tapped": False,
        "cardTypes": ["LAND"],
        "ref": {"name": "Mountain", "controllerId": "p0"},
    })
    return {
        "current": {
            "turnNumber": turn,
            "phase": "PRECOMBAT_MAIN",
            "step": "PRECOMBAT_MAIN",
            "activePlayerId": "p0" if seat == 0 else "p1",
            "priorityPlayerId": "p0" if seat == 0 else "p1",
            "players": [
                {
                    "playerIndex": 0,
                    "playerId": "p0",
                    "name": "P0",
                    "life": own_life,
                    "handCount": own_hand,
                    "libraryCount": 50,
                    "graveyardCount": 0,
                    "hand": [
                        {"cardTypes": ["LAND"], "ref": {"name": "Mountain"}},
                        {"cardTypes": ["LAND"], "ref": {"name": "Mountain"}},
                        {"cardTypes": ["INSTANT"], "ref": {"name": "Lightning Strike"}},
                    ],
                },
                {
                    "playerIndex": 1,
                    "playerId": "p1",
                    "name": "P1",
                    "life": opp_life,
                    "handCount": opp_hand,
                    "libraryCount": 50,
                    "graveyardCount": 0,
                },
            ],
            "battlefield": bf,
            "stack": [],
        },
        "select": select or {
            "type": "PRIORITY",
            "playerIndex": seat,
            "minCount": 1,
            "maxCount": 1,
            "option": [
                {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                {"index": 1, "type": "PLAY_LAND", "label": "Play Mountain", "payload": {}},
                {"index": 2, "type": "CAST_SPELL", "label": "Cast Lightning Strike", "payload": {}},
                {"index": 3, "type": "ACTIVATE_ABILITY", "label": "Mountain: {T}: Add {R}.", "payload": {}},
            ],
        },
    }


class _MockBridge(object):
    """Tiny 5-step game including 1 forced trivial prompt to verify filtering."""

    def __init__(self):
        self.finished = False
        self.result = None
        self._step = 0
        self._p0_score = 0
        self.card_data_calls = 0

    def request(self, payload):
        if isinstance(payload, dict) and payload.get("command") == "all_card_data":
            self.card_data_calls += 1
            return {
                "ok": True,
                "cards": [
                    {
                        "name": "Grizzly Bears",
                        "manaCost": "{1}{G}",
                        "manaValue": 2,
                        "types": ["CREATURE"],
                        "subtypes": ["Bear"],
                        "power": 2,
                        "toughness": 2,
                        "rulesText": "",
                    },
                    {
                        "name": "Mountain",
                        "manaCost": "",
                        "manaValue": 0,
                        "types": ["LAND"],
                        "subtypes": ["Mountain"],
                        "rulesText": "{T}: Add {R}.",
                    },
                    {
                        "name": "Lightning Strike",
                        "manaCost": "{1}{R}",
                        "manaValue": 2,
                        "types": ["INSTANT"],
                        "rulesText": "Lightning Strike deals 3 damage to any target.",
                    },
                ],
            }
        return {"ok": False}

    def game_start(self, deck0, deck1, player_names=("P0", "P1"), seed=None,
                   max_turns=None):
        self.finished = False
        self.result = None
        self._step = 0
        self._p0_score = 0
        return {"observation": self._obs_for_step(0)}

    def game_select(self, selection):
        if self._step == 0 and selection == [1]:
            self._p0_score += 1
        elif self._step == 3 and len(selection) > 0:
            self._p0_score += 1
        self._step += 1
        if self._step >= 5:
            self.finished = True
            winner = "Player P0 is the winner" if self._p0_score >= 1 else "Player P1 is the winner"
            self.result = {"winner": winner}
            return {"finished": True, "result": self.result}
        return {"observation": self._obs_for_step(self._step)}

    def close(self):
        pass

    def _obs_for_step(self, step):
        if step == 0:
            return _make_obs(seat=0, turn=1, own_creatures=0)
        if step == 1:
            # Forced trivial 1-option Pass priority (must be skipped from buffer!)
            return _make_obs(
                seat=0, turn=1, own_creatures=1,
                select={
                    "type": "PRIORITY",
                    "playerIndex": 0,
                    "minCount": 1,
                    "maxCount": 1,
                    "option": [
                        {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                    ],
                },
            )
        if step == 2:
            return _make_obs(seat=1, turn=1, own_creatures=0, opp_creatures=1)
        if step == 3:
            return _make_obs(
                seat=0, turn=2, own_creatures=2,
                select={
                    "type": "DECLARE_ATTACKERS",
                    "playerIndex": 0,
                    "minCount": 0,
                    "maxCount": 2,
                    "option": [
                        {"index": 0, "type": "PROMPT_ATTACKER", "label": "Attack with Monastery Swiftspear", "payload": {}},
                        {"index": 1, "type": "PROMPT_ATTACKER", "label": "Attack with Heartfire Hero", "payload": {}},
                    ],
                },
            )
        return _make_obs(
            seat=1, turn=2, own_life=16, opp_life=20,
            select={
                "type": "DECLARE_BLOCKERS",
                "playerIndex": 1,
                "minCount": 0,
                "maxCount": 1,
                "option": [
                    {"index": 0, "type": "PROMPT_BLOCKER", "label": "Block Heartfire Hero", "payload": {}},
                ],
            },
        )


class TestCausalReward(unittest.TestCase):
    def test_six_paper_scm_factors_and_monotonicity(self):
        self.assertEqual(len(CAUSAL_FACTOR_NAMES), 6)
        scm = StrategicCausalModel()
        behind = _make_obs(seat=0, own_life=10, opp_life=20, own_creatures=0, opp_creatures=3)
        ahead = _make_obs(seat=0, own_life=20, opp_life=8, own_creatures=3, opp_creatures=0)
        f_behind = extract_causal_factors(behind)
        f_ahead = extract_causal_factors(ahead)
        self.assertEqual(tuple(f_ahead.keys()), CAUSAL_FACTOR_NAMES)
        self.assertGreater(scm.potential(f_ahead), scm.potential(f_behind))
        self.assertGreater(scm.shaping_reward(f_behind, f_ahead), 0.0)
        eps = scm.scm_intervention_effect(f_behind, "CAST_SPELL", f_ahead, "Cast Lightning Strike")
        self.assertEqual(len(eps), 6)

    def test_backward_and_per_factor_gae(self):
        adv, ret, weights = compute_backward_gae(
            rewards=[0.0, 0.0, 1.0],
            values=[0.0, 0.0, 0.0],
            dones=[False, False, True],
            gamma=0.9,
            gae_lambda=1.0,
            endgame_weight=2.0,
        )
        self.assertAlmostEqual(ret[2], 1.0, places=5)
        self.assertAlmostEqual(ret[1], 0.9, places=5)
        self.assertAlmostEqual(ret[0], 0.81, places=5)
        self.assertGreater(weights[2], weights[0])

        f_adv, f_ret = compute_per_factor_gae(
            factor_rewards=[[0.0, 0.2], [0.5, 0.0]],
            factor_values=[[0.0, 0.0], [0.0, 0.0]],
            dones=[False, True],
            gamma=0.9,
            gae_lambda=1.0,
        )
        self.assertAlmostEqual(f_ret[0][0], 0.45, places=5)
        self.assertAlmostEqual(f_ret[0][1], 0.2, places=5)
        self.assertGreater(pearson_corr([1, 2, 3], [2, 4, 6]), 0.99)

    def test_trivial_prompt_detection_and_deck_pool_split(self):
        forced = {"minCount": 1, "maxCount": 1, "option": [{"index": 0, "type": "PASS_PRIORITY"}]}
        optional = {"minCount": 0, "maxCount": 1, "option": [{"index": 0, "type": "PROMPT_ATTACKER"}]}
        self.assertTrue(is_trivial_prompt(forced))
        self.assertFalse(is_trivial_prompt(optional))

        pool = {"mono_red_aggro": [], "boros_convoke": [], "dimir_midrange": []}
        train, holdout = split_deck_pool(pool, "boros_convoke")
        self.assertEqual(sorted(train.keys()), ["dimir_midrange", "mono_red_aggro"])
        self.assertEqual(sorted(holdout.keys()), ["boros_convoke"])

    def test_attribution_summary(self):
        steps = [
            {"step": 0, "turn": 1, "promptType": "PRIORITY", "chosenLabel": "Pass",
             "potentialDelta": -0.2, "advantage": -0.5, "factorDeltas": [0.0] * len(CAUSAL_FACTOR_NAMES)},
            {"step": 1, "turn": 2, "promptType": "DECLARE_ATTACKERS", "chosenLabel": "Attack",
             "potentialDelta": 0.4, "advantage": 0.8, "factorDeltas": [0.1] * len(CAUSAL_FACTOR_NAMES)},
        ]
        report = summarize_game_attribution(steps, top_k=1)
        self.assertEqual(report["topPositive"][0]["chosen"], "Attack")
        self.assertEqual(report["topNegative"][0]["chosen"], "Pass")


class TestHeuristicAgent(unittest.TestCase):
    def test_registered_and_plays_lands_over_floating_mana(self):
        agent = make_agent("heuristic", seed=1)
        self.assertIsInstance(agent, HeuristicAgent)
        obs = _make_obs(seat=0)
        sel = agent.select(obs)
        self.assertEqual(sel, [1])
        self.assertTrue(is_legal_selection(sel, obs["select"]))

    def test_pays_mana_instead_of_canceling(self):
        agent = HeuristicAgent()
        obs = _make_obs(select={
            "type": "PAY_MANA",
            "playerIndex": 0,
            "minCount": 1,
            "maxCount": 1,
            "option": [
                {"index": 0, "type": "PROMPT_CANCEL_PAYMENT", "label": "Cancel", "payload": {}},
                {"index": 1, "type": "PROMPT_MANA_SOURCE", "label": "Tap Mountain", "payload": {}},
            ],
        })
        self.assertEqual(agent.select(obs), [1])


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for PPO tests")
class TestPPOTrainer(unittest.TestCase):
    def test_all_causal_modes_skip_trivial_train_and_checkpoint(self):
        from magic_cabt.rl.ppo import PPOTrainer

        for mode in CAUSAL_MODES:
            bridge = _MockBridge()
            trainer = PPOTrainer(
                config={"causalMode": mode, "hiddenDim": 32, "ppoEpochs": 2, "skipTrivial": True},
                seed=7,
            )
            batch = []
            for ep in range(2):
                res = trainer.collect_episode(
                    bridge, [], [], opponent_mode="selfplay", game_seed=ep
                )
                self.assertEqual(res["trivialSkipped"], 1)
                batch.extend(res["steps"])
            metrics = trainer.update(batch)
            self.assertGreater(metrics["steps"], 0)
            self.assertIn("meanFactorCorr", metrics)
            self.assertIn("learnedFactorWeights", metrics)
            if mode == "causal_factored":
                self.assertGreaterEqual(metrics["causalFactorLoss"], 0.0)
                self.assertGreaterEqual(metrics["interventionLoss"], 0.0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = os.path.join(tmp, "test.pt")
            trainer.model.save_checkpoint(ckpt, metadata={"test": True})
            loaded = make_agent("rl:" + ckpt)
            obs = _make_obs(seat=0)
            sel = loaded.select(obs)
            self.assertTrue(is_legal_selection(sel, obs["select"]))

    def test_multi_required_autograd_backward(self):
        import torch
        from magic_cabt.rl.ppo import CausalOptionActorCritic, _eval_step_logits, encode_decision
        model = CausalOptionActorCritic({"hiddenDim": 32})
        scm = StrategicCausalModel()
        obs = _make_obs(select={
            "type": "CHOICE",
            "playerIndex": 0,
            "minCount": 2,
            "maxCount": 2,
            "option": [
                {"index": i, "type": "PROMPT_CARD", "label": "Card %d" % i, "payload": {}}
                for i in range(4)
            ],
        })
        enc = encode_decision(obs, scm)
        st = torch.tensor(enc["state_vec"], dtype=torch.float32)
        op = torch.tensor(enc["option_vecs"], dtype=torch.float32)
        _, _, logits = model.encode_single(st, op)
        lp, ent = _eval_step_logits(logits, enc, [1, 3], "cpu")
        (-lp - 0.01 * ent).backward()
        self.assertTrue(torch.isfinite(lp))

    def test_card_embedding_store_ingest_and_roundtrip(self):
        from magic_cabt.rl.card_embeddings import CardEmbeddingStore

        bridge = _MockBridge()
        store = CardEmbeddingStore(backend="hash", dimension=64)
        deck = [{"count": 4, "name": "Lightning Strike"}, {"count": 4, "name": "Mountain"}]
        added = store.ensure_decks_ingested(bridge, deck, deck)
        self.assertEqual(added, 3)
        self.assertEqual(bridge.card_data_calls, 1)
        # Second call with same deck skips RPC cleanly!
        added2 = store.ensure_decks_ingested(bridge, deck, deck)
        self.assertEqual(added2, 0)
        self.assertEqual(bridge.card_data_calls, 1)

        vec = store.card_vector("Lightning Strike")
        self.assertEqual(len(vec), 64)
        state = store.export_state()
        restored = CardEmbeddingStore(backend="hash", dimension=64)
        restored.load_state(state)
        self.assertEqual(restored.card_vector("Lightning Strike"), vec)

    def test_entity_set_transformer_and_parallel_pool(self):
        from magic_cabt.rl.parallel_rollout import ParallelRolloutPool
        from magic_cabt.rl.ppo import PPOTrainer
        from magic_cabt.rl.train_ppo import run_training

        with ParallelRolloutPool(num_workers=2, bridge_factory=_MockBridge) as pool:
            trainer = PPOTrainer(
                config={
                    "arch": "entity",
                    "embeddingBackend": "hash",
                    "embeddingDim": 64,
                    "hiddenDim": 32,
                    "attentionHeads": 4,
                    "transformerLayers": 1,
                    "causalMode": "causal_factored",
                    "ppoEpochs": 2,
                    "updateMiniBatchSize": 8,
                },
                seed=11,
            )
            bc = trainer.bc_warmup_parallel(
                pool, [([], [])], episodes=4, epochs=2, max_turns=5
            )
            self.assertGreater(bc["samples"], 0)
            eps = trainer.collect_episodes_parallel(
                pool, [([], []), ([], []), ([], []), ([], [])],
                opponent_mode="selfplay", seeds=[1, 2, 3, 4],
            )
            self.assertEqual(len(eps), 4)
            steps = [s for ep in eps for s in ep["steps"]]
            upd = trainer.update(steps)
            self.assertGreater(upd["steps"], 0)
            ev = trainer.evaluate_vs_parallel(
                pool, "random", [], [], games=4, seed=99
            )
            self.assertEqual(ev["games"], 4)

            with tempfile.TemporaryDirectory() as tmp:
                ckpt = os.path.join(tmp, "entity.pt")
                trainer.save_checkpoint(ckpt, metadata={"arch": "entity"})
                loaded = make_agent("rl:" + ckpt)
                obs = _make_obs(seat=0)
                sel = loaded.select(obs)
                self.assertTrue(is_legal_selection(sel, obs["select"]))

                summary = run_training(
                    deck0=[], deck1=[],
                    out_dir=os.path.join(tmp, "run"),
                    arch="entity",
                    embedding_backend="hash",
                    workers=2,
                    episodes=4,
                    batch_episodes=2,
                    eval_every=4,
                    eval_games=2,
                    hidden_dim=32,
                    transformer_layers=1,
                    bc_warmup_episodes=2,
                    bc_warmup_epochs=1,
                    bridge_factory=_MockBridge,
                    log=None,
                )
                self.assertEqual(summary["arch"], "entity")
                self.assertEqual(summary["workers"], 2)
                self.assertTrue(os.path.isfile(summary["bestCheckpoint"]))


if __name__ == "__main__":
    unittest.main()
