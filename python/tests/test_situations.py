"""Unit tests for the curated Easy-to-Hard MTG Tactical Situation Suite."""

import copy
import json
import os
import tempfile
import unittest

from magic_cabt.agents import Agent, is_legal_selection, make_agent, options_of, select_block
from magic_cabt.rl.ppo import TORCH_AVAILABLE, is_trivial_prompt
from magic_cabt.rl.situations import (
    DIFFICULTY_TIERS,
    builtin_situations,
    evaluate_agent_on_situations,
    format_markdown_report,
    load_custom_situations,
    main as situations_main,
    summarize_board,
    validate_situation,
    validate_situations,
)


class _OracleStubAgent(Agent):
    """Stub agent that returns a fixed per-situation choice for testing."""

    name = "oracle_stub"

    def __init__(self, choices_by_id, scores_by_id=None, card_store=None):
        super(_OracleStubAgent, self).__init__()
        self.choices_by_id = dict(choices_by_id)
        self.scores_by_id = dict(scores_by_id or {})
        self.card_store = card_store
        self._id_by_msg = {}

    def select(self, observation):
        sel = select_block(observation)
        msg = sel.get("message") or ""
        for sid, choice in self.choices_by_id.items():
            if sid == msg or self._id_by_msg.get(msg) == sid:
                return list(choice)
        return [0] if sel.get("minCount", 0) >= 1 else []

    def score(self, observation):
        sel = select_block(observation)
        msg = sel.get("message") or ""
        sid = self._id_by_msg.get(msg, msg)
        if sid in self.scores_by_id:
            return list(self.scores_by_id[sid])
        return [1.0] * len(options_of(sel))


class _RecordingCardStore(object):
    def __init__(self):
        self.ingested = set()
        self.calls = 0

    def ingest_cards(self, cards):
        self.calls += 1
        for card in cards or []:
            if isinstance(card, dict) and card.get("name"):
                self.ingested.add(card["name"])
        return len(cards or [])


class BuiltinSituationsTest(unittest.TestCase):
    def test_twenty_situations_five_per_tier(self):
        sits = builtin_situations()
        self.assertEqual(20, len(sits))
        counts = {tier: 0 for tier in DIFFICULTY_TIERS}
        for sit in sits:
            self.assertIn(sit["difficulty"], counts)
            counts[sit["difficulty"]] += 1
        for tier in DIFFICULTY_TIERS:
            self.assertEqual(5, counts[tier], "expected 5 %s situations" % tier)

    def test_all_situations_pass_validation_legality_and_perspective_safety(self):
        sits = builtin_situations()
        errors = validate_situations(sits)
        self.assertEqual([], errors, "validation errors: %s" % errors)

        for sit in sits:
            obs = sit["observation"]
            cur = obs["current"]
            sel = obs["select"]
            self.assertFalse(
                is_trivial_prompt(sel),
                "situation %s should not be trivial" % sit["id"],
            )
            seat = sel["playerIndex"]
            for p in cur["players"]:
                if p["playerIndex"] != seat:
                    self.assertNotIn("hand", p, sit["id"])
                    self.assertNotIn("library", p, sit["id"])
                    self.assertNotIn("hiddenHand", p, sit["id"])
            for acc in sit["acceptableSelections"]:
                self.assertTrue(is_legal_selection(acc, sel), sit["id"])
            for proh in sit["prohibitedSelections"]:
                self.assertTrue(is_legal_selection(proh, sel), sit["id"])
            # Rich cardData coverage check
            self.assertTrue(len(sit["cardData"]) > 0, sit["id"])
            card_names = {c["name"] for c in sit["cardData"]}
            for perm in cur["battlefield"]:
                pname = perm.get("name") or perm["ref"]["name"]
                self.assertIn(pname, card_names, "%s missing %s in cardData" % (sit["id"], pname))
            for st in cur["stack"]:
                sname = st.get("name") or st["ref"]["name"]
                self.assertIn(sname, card_names, "%s missing %s in cardData" % (sit["id"], sname))

        # Verify hand disruption situation uses revealedHand safely
        bat_sit = next(s for s in sits if s["id"] == "hard_04_hand_disruption_exile_combo")
        opp = next(p for p in bat_sit["observation"]["current"]["players"] if p["playerIndex"] == 1)
        self.assertNotIn("hand", opp)
        self.assertEqual(3, len(opp["revealedHand"]))

    def test_validator_catches_leaks_and_illegal_selections(self):
        base = builtin_situations()[0]

        leaked_hand = copy.deepcopy(base)
        leaked_hand["observation"]["current"]["players"][1]["hand"] = [{"name": "Secret"}]
        self.assertTrue(any("leaks opponent hidden key 'hand'" in e for e in validate_situation(leaked_hand)))

        leaked_lib = copy.deepcopy(base)
        leaked_lib["observation"]["current"]["players"][1]["library"] = []
        self.assertTrue(any("leaks opponent hidden key 'library'" in e for e in validate_situation(leaked_lib)))

        leaked_oracle = copy.deepcopy(base)
        leaked_oracle["observation"]["oracleLabels"] = {"best": 1}
        self.assertTrue(any("forbidden private key 'oracleLabels'" in e for e in validate_situation(leaked_oracle)))

        illegal_acc = copy.deepcopy(base)
        illegal_acc["acceptableSelections"] = [[99]]
        self.assertTrue(any("illegal acceptable selection" in e for e in validate_situation(illegal_acc)))

        overlap = copy.deepcopy(base)
        overlap["prohibitedSelections"] = [[1]]
        self.assertTrue(any("both acceptable and prohibited" in e for e in validate_situation(overlap)))

        trivial = copy.deepcopy(base)
        trivial["observation"]["select"]["option"] = [
            {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
        ]
        trivial["acceptableSelections"] = [[0]]
        trivial["prohibitedSelections"] = []
        self.assertTrue(any("trivial prompt" in e for e in validate_situation(trivial)))

    def test_load_custom_situations_json_and_jsonl(self):
        sample = builtin_situations()[:2]
        sample[0]["id"] = "custom_one"
        sample[1]["id"] = "custom_two"

        with tempfile.TemporaryDirectory() as tmp:
            json_path = os.path.join(tmp, "custom.json")
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump(sample, fh)
            loaded_json = load_custom_situations(json_path)
            self.assertEqual(["custom_one", "custom_two"], [s["id"] for s in loaded_json])

            jsonl_path = os.path.join(tmp, "custom.jsonl")
            with open(jsonl_path, "w", encoding="utf-8") as fh:
                for item in sample:
                    fh.write(json.dumps(item) + "\n")
            loaded_jsonl = load_custom_situations(jsonl_path)
            self.assertEqual(["custom_one", "custom_two"], [s["id"] for s in loaded_jsonl])


class EvaluationAndReportTest(unittest.TestCase):
    def test_evaluate_random_and_heuristic_agents(self):
        sits = builtin_situations()
        rand_agent = make_agent("random", seed=42)
        heur_agent = make_agent("heuristic", seed=42)

        rand_res = evaluate_agent_on_situations(rand_agent, sits)
        heur_res = evaluate_agent_on_situations(heur_agent, sits)

        for res in (rand_res, heur_res):
            self.assertEqual(20, res["total"])
            self.assertEqual(20, len(res["results"]))
            self.assertGreaterEqual(res["accuracy"], 0.0)
            self.assertLessEqual(res["accuracy"], 1.0)
            self.assertIsNotNone(res["mrr"])
            self.assertGreater(res["mrr"], 0.0)
            self.assertLessEqual(res["mrr"], 1.0)
            for tier in DIFFICULTY_TIERS:
                self.assertIn(tier, res["summary"])
                self.assertEqual(5, res["summary"]["byDifficulty"][tier]["total"])
            for row in res["results"]:
                self.assertTrue(row["legal"])
                self.assertTrue(row["boardSummary"])
                self.assertTrue(row["explanation"])
                probs = [p["prob"] for p in row["topProbs"]]
                self.assertAlmostEqual(1.0, sum(probs), places=2)

        # HeuristicAgent should ace the Easy tier (5/5) and beat Random overall
        self.assertEqual(1.0, heur_res["easy"])
        self.assertGreater(heur_res["accuracy"], rand_res["accuracy"])
        # Expert tier should still challenge the simple heuristic (< 100%)
        self.assertLess(heur_res["expert"], 1.0)

    def test_order_independent_multiselect_and_card_store_ingestion(self):
        sits = builtin_situations()
        lethal_sit = next(s for s in sits if s["id"] == "easy_02_exact_lethal_attack")
        mode_sit = next(s for s in sits if s["id"] == "hard_05_cryptic_command_modes")
        subset = [lethal_sit, mode_sit]

        store = _RecordingCardStore()
        stub = _OracleStubAgent(
            choices_by_id={
                lethal_sit["id"]: [1, 0],  # reversed order of [0, 1]
                mode_sit["id"]: [3, 0],    # reversed order of [0, 3]
            },
            scores_by_id={
                lethal_sit["id"]: [2.0, 2.0],
                mode_sit["id"]: [3.0, -1.0, -1.0, 2.5],
            },
            card_store=store,
        )
        stub._id_by_msg[lethal_sit["observation"]["select"]["message"]] = lethal_sit["id"]
        stub._id_by_msg[mode_sit["observation"]["select"]["message"]] = mode_sit["id"]

        res = evaluate_agent_on_situations(stub, subset)
        self.assertEqual(1.0, res["accuracy"])
        self.assertEqual(0.0, res["prohibitedRate"])
        self.assertEqual(1.0, res["mrr"])
        self.assertGreater(store.calls, 0)
        self.assertIn("Centaur Courser", store.ingested)
        self.assertIn("Cryptic Command", store.ingested)

    def test_format_markdown_report(self):
        sits = builtin_situations()
        results_by_agent = {
            "random": evaluate_agent_on_situations(make_agent("random", seed=1), sits),
            "heuristic": evaluate_agent_on_situations(make_agent("heuristic"), sits),
        }
        md = format_markdown_report(results_by_agent, sits)
        self.assertIn("# MTG Tactical Situation Benchmark Report", md)
        self.assertIn("## Summary Comparison", md)
        self.assertIn("## Per-Situation Breakdown", md)
        self.assertIn("heuristic", md)
        self.assertIn("random", md)
        self.assertIn("✅", md)
        self.assertIn("❌", md)
        for sit in sits:
            self.assertIn(sit["id"], md)
            self.assertIn(sit["title"], md)

    def test_summarize_board_includes_stack_gy_and_revealed_hand(self):
        sits = {s["id"]: s for s in builtin_situations()}
        snap_summary = summarize_board(sits["hard_02_snapcaster_graveyard_bolt"]["observation"])
        self.assertIn("Your GY:", snap_summary)
        self.assertIn("Lightning Bolt", snap_summary)

        bat_summary = summarize_board(sits["hard_04_hand_disruption_exile_combo"]["observation"])
        self.assertIn("Opp Revealed Hand:", bat_summary)
        self.assertIn("Splinter Twin", bat_summary)

        twin_summary = summarize_board(sits["expert_02_anti_twin_stack_response"]["observation"])
        self.assertIn("Stack:", twin_summary)
        self.assertIn("Splinter Twin", twin_summary)

    def test_cli_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_md = os.path.join(tmp, "report.md")
            out_json = os.path.join(tmp, "results.json")
            rc = situations_main([
                "--agents", "random,heuristic",
                "--seed", "3",
                "--out-md", out_md,
                "--out-json", out_json,
            ])
            self.assertEqual(0, rc)
            self.assertTrue(os.path.exists(out_md))
            self.assertTrue(os.path.exists(out_json))
            with open(out_json, "r", encoding="utf-8") as fh:
                data = json.load(fh)
            self.assertEqual(20, data["situationCount"])
            self.assertIn("heuristic", data["agents"])
            self.assertIn("random", data["agents"])

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for RLAgent evaluation test")
    def test_evaluate_entity_and_mlp_rl_agents(self):
        from magic_cabt.rl.card_embeddings import CardEmbeddingStore
        from magic_cabt.rl.entity_encoder import EntityActorCritic
        from magic_cabt.rl.ppo import CausalOptionActorCritic, RLAgent

        sits = builtin_situations()

        # 1. EntityActorCritic RLAgent with CardEmbeddingStore
        cfg_entity = {
            "arch": "entity",
            "embeddingBackend": "hash",
            "embeddingDim": 64,
            "hiddenDim": 32,
            "attentionHeads": 2,
            "transformerLayers": 1,
        }
        store = CardEmbeddingStore(backend="hash", dimension=64)
        entity_model = EntityActorCritic(cfg_entity)
        entity_model.eval()
        entity_agent = RLAgent(
            entity_model, card_store=store, deterministic=True, name="entity_rl"
        )
        entity_res = evaluate_agent_on_situations(entity_agent, sits)
        self.assertEqual(20, entity_res["total"])
        self.assertIsNotNone(entity_res["mrr"])
        self.assertTrue(all(r["legal"] for r in entity_res["results"]))
        # Verify CardEmbeddingStore ingested real card oracle text!
        self.assertIn("Splinter Twin", store._card_vectors)
        self.assertIn("Birthing Pod", store._card_vectors)
        self.assertIn("Sheoldred, the Apocalypse", store._card_vectors)
        self.assertIn("Cryptic Command", store._card_vectors)

        # 2. MLP CausalOptionActorCritic RLAgent
        cfg_mlp = {
            "arch": "mlp",
            "stateHashDim": 64,
            "optionHashDim": 32,
            "hiddenDim": 32,
            "layers": 1,
        }
        mlp_model = CausalOptionActorCritic(cfg_mlp)
        mlp_model.eval()
        mlp_agent = RLAgent(mlp_model, deterministic=True, name="mlp_rl")
        mlp_res = evaluate_agent_on_situations(mlp_agent, sits)
        self.assertEqual(20, mlp_res["total"])
        self.assertIsNotNone(mlp_res["mrr"])
        self.assertTrue(all(r["legal"] for r in mlp_res["results"]))


class BlindEvalWizardTest(unittest.TestCase):
    def test_rank_top_k_candidates_caps_at_five_and_ranks_chosen_first(self):
        from magic_cabt.rl.eval_wizard import rank_top_k_candidates

        agent = make_agent("heuristic", seed=1)
        sits = builtin_situations()
        for sit in sits:
            ranked = rank_top_k_candidates(agent, sit, top_k=5)
            self.assertGreaterEqual(len(ranked), 1)
            self.assertLessEqual(len(ranked), 5)
            self.assertEqual(ranked[0]["modelRank"], 1)
            # Probabilities sum to ~1
            self.assertAlmostEqual(sum(r["modelProb"] for r in ranked), 1.0, places=2)

    def test_blind_wizard_hides_ranks_shuffles_and_scores_accuracy(self):
        from magic_cabt.rl.eval_wizard import (
            format_wizard_markdown,
            run_blind_wizard,
        )

        agent = make_agent("heuristic", seed=1)
        sits = builtin_situations()[:6]
        outputs = []
        # Answer 1st option for first 4, "n" for 5th, "s" for 6th
        answers = iter(["1", "1", "1", "1", "n", "s"])
        result = run_blind_wizard(
            agent,
            sits,
            top_k=5,
            seed=123,
            reveal_each=False,
            input_fn=lambda _prompt: next(answers),
            output_fn=outputs.append,
        )
        # Ensure blind prompt text NEVER reveals model ranks or probabilities
        rendered_prompts = "\n".join(outputs[:-7])
        self.assertNotIn("Ground Truth", rendered_prompts)
        self.assertNotIn("confidence", rendered_prompts)
        # Verify shuffling actually moved #1 away from position 0 on at least one situation
        orders = [r["displayedOrderRanks"] for r in result["records"] if not r["skipped"]]
        self.assertTrue(any(o[0] != 1 for o in orders if len(o) > 1))

        summary = result["summary"]
        self.assertEqual(summary["answered"], 5)
        self.assertEqual(summary["skipped"], 1)
        self.assertGreaterEqual(summary["top1Accuracy"], 0.0)
        self.assertLessEqual(summary["top1Accuracy"], 1.0)
        md = format_wizard_markdown(result)
        self.assertIn("# Blind Evaluation Wizard Report", md)
        self.assertIn("Top-1 Agreement", md)


if __name__ == "__main__":
    unittest.main()
