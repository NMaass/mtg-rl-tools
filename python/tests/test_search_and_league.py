"""Unit tests for LookaheadRLAgent (causal-critic reranking + exact replay search)
and local_battle (terminal HUD, interactive Arena-style human play, AI coach,
replay recording, and spectator watch/video workflow)."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unittest

from magic_cabt.agents.base import is_legal_selection
from magic_cabt.play.local_battle import (
    InteractiveHumanAgent,
    format_coach_advice,
    format_hud,
    play_human_game,
    resolve_agent,
    watch_battle,
)
from magic_cabt.rl.card_embeddings import CardEmbeddingStore
from magic_cabt.rl.causal_reward import CAUSAL_FACTOR_NAMES
from magic_cabt.rl.ppo import TORCH_AVAILABLE

if TORCH_AVAILABLE:
    from magic_cabt.rl.entity_encoder import EntityActorCritic
    from magic_cabt.rl.ppo import CausalOptionActorCritic, RLAgent
    from magic_cabt.rl.search_agent import LookaheadRLAgent, load_search_agent


def _rich_observation(seat=0, select=None, own_life=17, opp_life=14):
    return {
        "current": {
            "turnNumber": 4,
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
                    "handCount": 3,
                    "libraryCount": 46,
                    "graveyardCount": 2,
                    "hand": [
                        {"cardTypes": ["SORCERY"], "ref": {"name": "Lava Spike"}},
                        {"cardTypes": ["INSTANT"], "ref": {"name": "Lightning Bolt"}},
                        {"cardTypes": ["LAND"], "ref": {"name": "Mountain"}},
                    ],
                    "graveyard": [
                        {"cardTypes": ["CREATURE"], "ref": {"name": "Monastery Swiftspear"}},
                        {"cardTypes": ["INSTANT"], "ref": {"name": "Shock"}},
                    ],
                },
                {
                    "playerIndex": 1,
                    "playerId": "p1",
                    "name": "P1",
                    "life": opp_life,
                    "handCount": 4,
                    "libraryCount": 47,
                    "graveyardCount": 1,
                },
            ],
            "battlefield": [
                {
                    "controllerId": "p0",
                    "power": 2,
                    "toughness": 2,
                    "tapped": True,
                    "cardTypes": ["CREATURE"],
                    "ref": {"name": "Goblin Guide", "controllerId": "p0"},
                },
                {
                    "controllerId": "p0",
                    "power": 0,
                    "toughness": 0,
                    "tapped": False,
                    "cardTypes": ["LAND"],
                    "ref": {"name": "Mountain", "controllerId": "p0"},
                },
                {
                    "controllerId": "p0",
                    "power": 0,
                    "toughness": 0,
                    "tapped": True,
                    "cardTypes": ["LAND"],
                    "ref": {"name": "Mountain", "controllerId": "p0"},
                },
                {
                    "controllerId": "p1",
                    "power": 3,
                    "toughness": 4,
                    "tapped": False,
                    "cardTypes": ["CREATURE"],
                    "ref": {"name": "Sheoldred's Enforcer", "controllerId": "p1"},
                },
                {
                    "controllerId": "p1",
                    "power": 0,
                    "toughness": 0,
                    "tapped": False,
                    "cardTypes": ["LAND"],
                    "ref": {"name": "Swamp", "controllerId": "p1"},
                },
            ],
            "stack": [
                {
                    "name": "Lightning Bolt",
                    "controllerId": "p0",
                    "cardTypes": ["INSTANT"],
                    "ref": {"name": "Lightning Bolt", "controllerId": "p0"},
                }
            ],
        },
        "select": select
        or {
            "type": "PRIORITY",
            "playerIndex": seat,
            "minCount": 1,
            "maxCount": 1,
            "option": [
                {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                {"index": 1, "type": "PLAY_LAND", "label": "Play Mountain", "payload": {}},
                {"index": 2, "type": "CAST_SPELL", "label": "Cast Lava Spike", "payload": {}},
                {"index": 3, "type": "CAST_SPELL", "label": "Cast Lightning Bolt", "payload": {}},
                {"index": 4, "type": "ACTIVATE_ABILITY", "label": "Mountain: {T}: Add {R}.", "payload": {}},
            ],
        },
    }


class _InteractiveMockBridge(object):
    """Deterministic 5-step mock game covering:
      Step 0 (seat 0): Forced 1-option PRIORITY -> must be auto-skipped
      Step 1 (seat 0): Mana-only PRIORITY (Pass + {T}: Add {R}) -> must be auto-skipped
      Step 2 (seat 0): Real strategic PRIORITY (Pass / Play Mountain / Cast Bolt) -> prompted!
      Step 3 (seat 1): Opponent decision
      Step 4 (seat 0): Game ends with P0 win if P0 chose [1] or [2] on Step 2.
    """

    def __init__(self):
        self.finished = False
        self.result = None
        self._step = 0
        self.selections = []

    def game_start(self, deck0, deck1, player_names=("P0", "P1"), seed=None, max_turns=None):
        self.finished = False
        self.result = None
        self._step = 0
        self.selections = []
        return {"sequence": 1, "observation": self._obs(0)}

    def game_select(self, selection):
        self.selections.append(list(selection))
        self._step += 1
        if self._step >= 4:
            self.finished = True
            p0_choice = self.selections[2] if len(self.selections) > 2 else [0]
            winner = (
                "Player P0 is the winner"
                if p0_choice in ([1], [2])
                else "Player P1 is the winner"
            )
            self.result = {"winner": winner}
            return {"finished": True, "result": self.result}
        return {"sequence": self._step + 1, "observation": self._obs(self._step)}

    def game_finish(self):
        self.finished = True

    def close(self):
        pass

    def _obs(self, step):
        if step == 0:
            return _rich_observation(
                seat=0,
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
        if step == 1:
            return _rich_observation(
                seat=0,
                select={
                    "type": "PRIORITY",
                    "playerIndex": 0,
                    "minCount": 1,
                    "maxCount": 1,
                    "option": [
                        {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                        {"index": 1, "type": "ACTIVATE_ABILITY", "label": "Mountain: {T}: Add {R}.", "payload": {}},
                    ],
                },
            )
        if step == 2:
            return _rich_observation(
                seat=0,
                select={
                    "type": "PRIORITY",
                    "playerIndex": 0,
                    "minCount": 1,
                    "maxCount": 1,
                    "option": [
                        {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                        {"index": 1, "type": "PLAY_LAND", "label": "Play Mountain", "payload": {}},
                        {"index": 2, "type": "CAST_SPELL", "label": "Cast Lightning Bolt", "payload": {}},
                    ],
                },
            )
        return _rich_observation(
            seat=1,
            select={
                "type": "PRIORITY",
                "playerIndex": 1,
                "minCount": 1,
                "maxCount": 1,
                "option": [
                    {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                ],
            },
        )


class _ReplayBranchMockBridge(object):
    """Deterministic mock bridge for testing ``select_with_replay_search``.

    After prefix ``[[0]]``, root prompt offers:
      [0] Cast Lethal Bolt -> leads to immediate P0 win
      [1] Pass priority    -> leads to immediate P1 win
    """

    def __init__(self, fail_on_root=False):
        self.fail_on_root = fail_on_root
        self.finished = False
        self.result = None
        self.path = []

    def _root_obs(self):
        return _rich_observation(
            seat=0,
            select={
                "type": "PRIORITY",
                "playerIndex": 0,
                "minCount": 1,
                "maxCount": 1,
                "option": [
                    {
                        "index": 0,
                        "type": "CAST_SPELL",
                        "label": "Cast Lethal Bolt",
                        "payload": {"canonicalKey": "cast_lethal"},
                    },
                    {
                        "index": 1,
                        "type": "PASS_PRIORITY",
                        "label": "Pass priority",
                        "payload": {"canonicalKey": "pass"},
                    },
                ],
            },
        )

    def game_start(self, deck0, deck1, player_names=("P0", "P1"), seed=None, max_turns=None):
        self.finished = False
        self.result = None
        self.path = []
        return {
            "ok": True,
            "finished": False,
            "observation": _rich_observation(
                seat=0,
                select={
                    "type": "PRIORITY",
                    "playerIndex": 0,
                    "minCount": 1,
                    "maxCount": 1,
                    "option": [
                        {"index": 0, "type": "PLAY_LAND", "label": "Play Mountain", "payload": {}},
                    ],
                },
            ),
        }

    def game_select(self, selection):
        self.path.append(list(selection))
        if len(self.path) == 1:
            if self.fail_on_root:
                return {
                    "ok": True,
                    "finished": False,
                    "observation": _rich_observation(
                        seat=0,
                        select={
                            "type": "PRIORITY",
                            "playerIndex": 0,
                            "minCount": 1,
                            "maxCount": 1,
                            "option": [
                                {"index": 0, "type": "PASS_PRIORITY", "label": "Diverged Prompt", "payload": {}},
                            ],
                        },
                    ),
                }
            return {"ok": True, "finished": False, "observation": self._root_obs()}
        if len(self.path) == 2:
            if selection == [0]:
                # Leads to P0 winning after opponent passes
                return {
                    "ok": True,
                    "finished": False,
                    "observation": _rich_observation(
                        seat=1,
                        own_life=17,
                        opp_life=1,
                        select={
                            "type": "PRIORITY",
                            "playerIndex": 1,
                            "minCount": 1,
                            "maxCount": 1,
                            "option": [
                                {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                            ],
                        },
                    ),
                }
            return {
                "ok": True,
                "finished": False,
                "observation": _rich_observation(
                    seat=1,
                    own_life=1,
                    opp_life=20,
                    select={
                        "type": "PRIORITY",
                        "playerIndex": 1,
                        "minCount": 1,
                        "maxCount": 1,
                        "option": [
                            {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                        ],
                    },
                ),
            }
        self.finished = True
        winner = (
            "Player P0 is the winner"
            if self.path[1] == [0]
            else "Player P1 is the winner"
        )
        self.result = {"winner": winner}
        return {"ok": True, "finished": True, "result": self.result}

    def close(self):
        pass


@unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for LookaheadRLAgent tests")
class LookaheadRLAgentTest(unittest.TestCase):
    def _build_mlp_agent(self):
        model = CausalOptionActorCritic(
            {"stateHashDim": 64, "optionHashDim": 32, "hiddenDim": 32, "layers": 1}
        )
        model.eval()
        return LookaheadRLAgent(RLAgent(model, deterministic=True), causal_weight=0.35, top_k=4)

    def _build_entity_agent(self):
        store = CardEmbeddingStore(backend="hash", dimension=32)
        model = EntityActorCritic(
            {
                "arch": "entity",
                "embeddingBackend": "hash",
                "embeddingDim": 32,
                "hiddenDim": 32,
                "attentionHeads": 4,
                "transformerLayers": 1,
            }
        )
        model.eval()
        base = RLAgent(model, card_store=store, deterministic=True)
        return LookaheadRLAgent(base, causal_weight=0.35, top_k=4), store

    def _assert_valid_agent_outputs(self, agent, obs):
        sel = agent.select(obs)
        select = obs["select"]
        self.assertTrue(is_legal_selection(sel, select))

        scores = agent.score(obs)
        self.assertEqual(len(scores), len(select["option"]))
        self.assertTrue(all(isinstance(s, float) and math.isfinite(s) for s in scores))

        exp = agent.explain_decision(obs)
        self.assertIn("stateValue", exp)
        self.assertTrue(math.isfinite(exp["stateValue"]))
        self.assertTrue(exp["reranked"])
        ranked = exp["options"]
        self.assertGreaterEqual(len(ranked), 2)

        # Verify descending combinedScore ordering and required keys
        prev_score = float("inf")
        prob_sum = 0.0
        for item in ranked:
            for key in ("policyProb", "causalScore", "combinedScore", "factorDeltas", "stateValue"):
                self.assertIn(key, item)
            self.assertTrue(math.isfinite(item["policyProb"]))
            self.assertGreaterEqual(item["policyProb"], 0.0)
            self.assertLessEqual(item["policyProb"], 1.0001)
            self.assertTrue(math.isfinite(item["causalScore"]))
            self.assertTrue(math.isfinite(item["combinedScore"]))
            self.assertTrue(math.isfinite(item["stateValue"]))
            self.assertEqual(set(item["factorDeltas"].keys()), set(CAUSAL_FACTOR_NAMES))
            self.assertLessEqual(item["combinedScore"], prev_score + 1e-9)
            prev_score = item["combinedScore"]
            prob_sum += item["policyProb"]
            if item["reranked"]:
                expected_combined = (
                    item["policyLogProb"] + agent.causal_weight * item["causalScore"]
                )
                self.assertAlmostEqual(item["combinedScore"], expected_combined, places=5)
        self.assertAlmostEqual(prob_sum, 1.0, places=4)

    def test_mlp_select_score_explain(self):
        agent = self._build_mlp_agent()
        obs = _rich_observation()
        self._assert_valid_agent_outputs(agent, obs)

    def test_entity_select_score_explain(self):
        agent, _store = self._build_entity_agent()
        obs = _rich_observation()
        self._assert_valid_agent_outputs(agent, obs)

    def test_optional_single_and_multiselect_prompts(self):
        agent = self._build_mlp_agent()
        opt_target = _rich_observation(
            select={
                "type": "TARGET",
                "playerIndex": 0,
                "minCount": 0,
                "maxCount": 1,
                "option": [
                    {"index": 0, "type": "PROMPT_TARGET", "label": "Target Goblin Guide", "payload": {}},
                    {"index": 1, "type": "PROMPT_TARGET", "label": "Target Opponent", "payload": {}},
                ],
            }
        )
        sel = agent.select(opt_target)
        self.assertTrue(is_legal_selection(sel, opt_target["select"]))
        exp = agent.explain_decision(opt_target)
        self.assertTrue(exp["reranked"])
        self.assertEqual(len(exp["options"]), 3)  # 2 targets + CHOOSE_NONE

        attackers = _rich_observation(
            select={
                "type": "DECLARE_ATTACKERS",
                "playerIndex": 0,
                "minCount": 0,
                "maxCount": 2,
                "option": [
                    {"index": 0, "type": "PROMPT_ATTACKER", "label": "Attack with Goblin Guide", "payload": {}},
                    {"index": 1, "type": "PROMPT_ATTACKER", "label": "Attack with Swiftspear", "payload": {}},
                ],
            }
        )
        atk_sel = agent.select(attackers)
        self.assertTrue(is_legal_selection(atk_sel, attackers["select"]))
        atk_exp = agent.explain_decision(attackers)
        self.assertFalse(atk_exp["reranked"])
        self.assertEqual(len(atk_exp["options"]), 2)

    def test_load_search_agent_mlp_and_entity_checkpoints(self):
        obs = _rich_observation()
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. MLP checkpoint
            mlp_path = os.path.join(tmpdir, "mlp.pt")
            mlp_agent = self._build_mlp_agent()
            mlp_agent.model.save_checkpoint(mlp_path, metadata={"tag": "test-mlp"})
            loaded_mlp = load_search_agent(mlp_path, causal_weight=0.5, top_k=3)
            self.assertIsInstance(loaded_mlp, LookaheadRLAgent)
            self.assertAlmostEqual(loaded_mlp.causal_weight, 0.5)
            self.assertEqual(loaded_mlp.top_k, 3)
            self._assert_valid_agent_outputs(loaded_mlp, obs)

            # 2. Entity checkpoint
            ent_path = os.path.join(tmpdir, "entity.pt")
            ent_agent, store = self._build_entity_agent()
            ent_agent.model.save_checkpoint(ent_path, metadata={"tag": "test-ent"}, card_store=store)
            loaded_ent = load_search_agent(ent_path, causal_weight=0.25, top_k=4)
            self.assertIsInstance(loaded_ent, LookaheadRLAgent)
            self.assertEqual(loaded_ent.model.config.get("arch"), "entity")
            self._assert_valid_agent_outputs(loaded_ent, obs)

            # 3. resolve_agent("search:<ckpt>") integration
            resolved = resolve_agent("search:" + ent_path)
            self.assertIsInstance(resolved, LookaheadRLAgent)
            self.assertTrue(is_legal_selection(resolved.select(obs), obs["select"]))

    def test_select_with_replay_search_picks_winning_branch_and_fails_closed(self):
        agent = self._build_mlp_agent()
        root_bridge = _ReplayBranchMockBridge()
        root_obs = root_bridge._root_obs()

        sel, details = agent.select_with_replay_search(
            observation=root_obs,
            bridge_factory=lambda: _ReplayBranchMockBridge(fail_on_root=False),
            deck0=[],
            deck1=[],
            action_prefix=[[0]],
            seed=7,
            max_turns=10,
            beam_width=2,
            lookahead_plies=3,
            return_details=True,
        )
        self.assertTrue(details["usedReplaySearch"])
        self.assertEqual(sel, [0])  # [0] leads to P0 win, [1] leads to P1 win

        # Divergence must fail closed gracefully back to fast causal-critic reranking
        fallback_sel, fail_details = agent.select_with_replay_search(
            observation=root_obs,
            bridge_factory=lambda: _ReplayBranchMockBridge(fail_on_root=True),
            deck0=[],
            deck1=[],
            action_prefix=[[0]],
            seed=7,
            max_turns=10,
            beam_width=2,
            lookahead_plies=3,
            return_details=True,
        )
        self.assertFalse(fail_details["usedReplaySearch"])
        self.assertTrue(is_legal_selection(fallback_sel, root_obs["select"]))


class LocalBattleTest(unittest.TestCase):
    def test_format_hud_renders_all_zones_and_options(self):
        obs = _rich_observation()
        hud = format_hud(obs, seat_name="Hero")
        self.assertIn("TURN 4", hud)
        self.assertIn("PRECOMBAT_MAIN", hud)
        self.assertIn("17 life", hud)
        self.assertIn("14 life", hud)
        # Battlefields with P/T & tapped status
        self.assertIn("Goblin Guide (2/2) [TAPPED]", hud)
        self.assertIn("Sheoldred's Enforcer (3/4)", hud)
        self.assertIn("Mountain x2 (1 tapped)", hud)
        # Stack, Graveyard, Hand
        self.assertIn("STACK (1): Lightning Bolt (YOU)", hud)
        self.assertIn("Your Graveyard (2): Monastery Swiftspear, Shock", hud)
        self.assertIn("Your Hand (3): Lava Spike, Lightning Bolt, Mountain", hud)
        # Numbered legal options
        self.assertIn("[0] PASS_PRIORITY - Pass priority", hud)
        self.assertIn("[1] PLAY_LAND - Play Mountain", hud)
        self.assertIn("[3] CAST_SPELL - Cast Lightning Bolt", hud)

    def test_interactive_human_auto_skips_reprompts_and_records_replay(self):
        bridge = _InteractiveMockBridge()
        # First two entries are invalid to test re-prompting; "2" picks Cast Lightning Bolt.
        answers = iter(["not_a_num", "99", "2"])
        outputs = []

        class _StubCoach(object):
            def explain_decision(self, observation):
                return {
                    "stateValue": 0.42,
                    "scmPotential": 0.15,
                    "options": [
                        {
                            "index": 2,
                            "label": "Cast Lightning Bolt",
                            "policyProb": 0.65,
                            "causalScore": 0.20,
                            "combinedScore": -0.36,
                        },
                        {
                            "index": 1,
                            "label": "Play Mountain",
                            "policyProb": 0.25,
                            "causalScore": 0.10,
                            "combinedScore": -1.35,
                        },
                    ],
                }

        with tempfile.TemporaryDirectory() as tmpdir:
            replay_path = os.path.join(tmpdir, "human_replay.jsonl")
            outcome = play_human_game(
                bridge=bridge,
                deck0=[],
                deck1=[],
                human_seat=0,
                opponent_agent="first",
                coach=_StubCoach(),
                input_fn=lambda _prompt: next(answers),
                output_fn=outputs.append,
                record_replay_path=replay_path,
                seed=1,
            )

            self.assertEqual(outcome["winnerSeat"], 0)
            # Step 0 (forced 1-option) and Step 1 (mana-only PRIORITY) auto-skipped!
            self.assertEqual(outcome["humanAutoSkipped"], 2)
            # Only Step 2 prompted the human!
            self.assertEqual(outcome["humanPrompts"], 1)
            self.assertEqual(bridge.selections, [[0], [0], [2], [0]])

            joined = "\n".join(outputs)
            self.assertIn("[COACH] State Value V(s)=+0.420", joined)
            self.assertIn("Cast Lightning Bolt", joined)
            self.assertIn("Invalid input:", joined)
            self.assertIn("YOU WIN!", joined)

            # Verify standard CABT JSONL replay was written cleanly
            with open(replay_path, "r", encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            # 4 decision frames + 1 trailing result frame
            self.assertEqual(len(rows), 5)
            self.assertEqual(rows[2]["selected"], [2])
            self.assertIn("result", rows[-1])
            self.assertEqual(rows[-1]["result"]["winner"], "Player P0 is the winner")

    def test_watch_battle_summary_and_video_capture(self):
        bridge = _InteractiveMockBridge()
        outputs = []
        captured_video_args = {}

        def _fake_renderer(json_path, out_mp4_path, **kwargs):
            with open(json_path, "r", encoding="utf-8") as handle:
                captured_video_args["payload"] = json.load(handle)
            captured_video_args["out_mp4_path"] = out_mp4_path
            captured_video_args["kwargs"] = kwargs
            return out_mp4_path

        with tempfile.TemporaryDirectory() as tmpdir:
            mp4_path = os.path.join(tmpdir, "battle.mp4")
            replay_path = os.path.join(tmpdir, "watch.jsonl")
            summary = watch_battle(
                bridge=bridge,
                agent_specs=("heuristic", "first"),
                deck0=[],
                deck1=[],
                games=1,
                seed=5,
                max_turns=10,
                player_names=("P0", "P1"),
                render_video_path=mp4_path,
                record_replay_path=replay_path,
                output_fn=outputs.append,
                render_fn=_fake_renderer,
            )

            self.assertEqual(summary["games"], 1)
            self.assertEqual(summary["videoPath"], mp4_path)
            self.assertIn("payload", captured_video_args)
            self.assertGreaterEqual(len(captured_video_args["payload"]["frames"]), 1)
            self.assertEqual(captured_video_args["kwargs"]["seat_names"], ("P0", "P1"))
            self.assertTrue(os.path.isfile(replay_path))
            joined = "\n".join(outputs)
            self.assertIn("FINAL SCORE", joined)
            self.assertIn("HD battle video rendered to", joined)

    def test_format_coach_advice_empty_safe(self):
        self.assertEqual(format_coach_advice(None), "")
        text = format_coach_advice(
            {
                "stateValue": -0.1,
                "scmPotential": 0.05,
                "options": [
                    {
                        "index": -1,
                        "label": "Choose none",
                        "policyProb": 0.8,
                        "causalScore": 0.01,
                        "combinedScore": -0.22,
                    }
                ],
            }
        )
        self.assertIn("[NONE] Choose none", text)


if __name__ == "__main__":
    unittest.main()
