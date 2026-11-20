"""Tactical Lookahead Search Agent wrapping CGFA-PPO actor-critic policies.

Combines a trained ``CausalOptionActorCritic`` (MLP) or ``EntityActorCritic``
(Set-Transformer) policy with two layers of tactical lookahead:

1. **Fast Causal-Critic Reranking (0 extra XMage calls, <2ms overhead):**
   On non-trivial single-choice / optional-single prompts (``PRIORITY``,
   ``TARGET``, ``MODE``, ``CHOICE``, ``YES_NO``), takes the top-K candidates
   by policy logit, evaluates each candidate's predicted causal intervention
   effect ``delta_hat(s, a) = intervention_head([h_state, h_opt[a]])``
   weighted by the learned factor weights ``w_k = softmax(beta)_k``:

       causal_score(a) = sum_k w_k * delta_hat(s, a)[k]
       combined(a)     = log_softmax(logits)[a] + causal_weight * causal_score(a)

   Also exposes ``explain_decision(observation)`` for human coaching and
   tactical-benchmark interpretability.

2. **Optional Exact Replay-Branch Lookahead (``select_with_replay_search``):**
   At critical tactical branch points, branches the top-``beam_width`` legal
   candidates through XMage via ``magic_cabt.search.replay_search.branch_replay``
   for ``lookahead_plies`` steps using the base policy network, evaluates leaf
   states with ``V(s') + potential_weight * StrategicCausalModel.potential(s')``,
   and selects the highest-EV line. Fails closed back to fast causal-critic
   reranking on any divergence or bridge error.
"""

from __future__ import annotations

import copy
import math
import os

from magic_cabt.agents.base import (
    Agent,
    clamp_selection,
    is_legal_selection,
    options_of,
    select_block,
)
from magic_cabt.eval.play import DEFAULT_PLAYER_NAMES, resolve_acting_seat
from magic_cabt.rl.causal_reward import (
    CAUSAL_FACTOR_NAMES,
    StrategicCausalModel,
)
from magic_cabt.rl.ppo import (
    RLAgent,
    TORCH_AVAILABLE,
    _forward_packed,
    _pack_encoded_batch,
    encode_obs,
    load_rl_agent,
    trivial_prompt_selection,
)
from magic_cabt.search.replay_search import branch_replay

try:
    import torch
except ImportError:  # pragma: no cover - exercised only without torch
    torch = None

__all__ = [
    "RERANK_PROMPT_TYPES",
    "LookaheadRLAgent",
    "load_search_agent",
]

RERANK_PROMPT_TYPES = frozenset(
    ("PRIORITY", "TARGET", "MODE", "CHOICE", "YES_NO")
)


def _require_torch():
    if torch is None:
        raise ImportError(
            "magic_cabt.rl.search_agent requires PyTorch; install with: pip install torch"
        )


def _player_index_for_seat(observation, seat, player_names):
    """Map stable seat index (0 or 1) to the observation's local playerIndex."""
    current = (observation or {}).get("current") or {}
    players = current.get("players") or []
    target_name = (
        player_names[seat]
        if isinstance(seat, int) and 0 <= seat < len(player_names)
        else None
    )
    if target_name is not None:
        for player in players:
            if isinstance(player, dict) and player.get("name") == target_name:
                pidx = player.get("playerIndex")
                if isinstance(pidx, int):
                    return pidx
    return seat


class LookaheadRLAgent(Agent):
    """Tactical lookahead wrapper around any trained ``RLAgent`` checkpoint."""

    name = "search"

    def __init__(
        self,
        base_agent,
        causal_weight=0.35,
        top_k=4,
        beam_width=3,
        lookahead_plies=3,
        potential_weight=0.25,
        deterministic=True,
        name=None,
    ):
        _require_torch()
        if not isinstance(base_agent, RLAgent):
            base_agent = RLAgent(base_agent, deterministic=deterministic)
        resolved_name = name or (
            "search:%s" % base_agent.name
            if not str(base_agent.name).startswith("search:")
            else base_agent.name
        )
        super(LookaheadRLAgent, self).__init__(resolved_name)
        self.base_agent = base_agent
        self.model = base_agent.model
        self.causal_model = base_agent.causal_model or StrategicCausalModel()
        self.card_store = base_agent.card_store
        self.device = base_agent.device
        self.causal_weight = float(causal_weight)
        self.top_k = max(1, int(top_k))
        self.beam_width = max(1, int(beam_width))
        self.lookahead_plies = max(1, int(lookahead_plies))
        self.potential_weight = float(potential_weight)
        self.deterministic = bool(deterministic)

    def _forward_single(self, observation):
        """Run one actor-critic forward pass returning hidden representations & values."""
        encoded = encode_obs(
            observation,
            self.causal_model,
            self.model.config,
            card_store=self.card_store,
        )
        packed = _pack_encoded_batch([encoded], self.model, self.device)
        with torch.no_grad():
            h_state_b, h_opt_b, logits_b, scalar_v_b, factor_v_b, gates_b = (
                _forward_packed(self.model, packed)
            )
            weights = self.model.factor_weights().detach().to(self.device)
        return (
            encoded,
            h_state_b[0],
            h_opt_b[0],
            logits_b[0],
            scalar_v_b[0],
            factor_v_b[0],
            gates_b[0],
            weights,
        )

    def _can_rerank(self, select, encoded):
        prompt_type = str((select or {}).get("type") or "").upper()
        mode = encoded["mode"]
        opt_count = encoded["option_count"]
        if prompt_type not in RERANK_PROMPT_TYPES:
            return False
        if mode == "single":
            return opt_count >= 2
        if mode == "optional_single":
            return opt_count >= 1
        return False

    def _analyze_decision(self, observation):
        """Compute policy probs, top-K causal intervention deltas, and combined scores."""
        select = select_block(observation)
        options = options_of(select)
        prompt_type = str(select.get("type") or "").upper()

        (
            encoded,
            h_state,
            h_opt,
            logits,
            scalar_v,
            factor_v,
            gate,
            weights,
        ) = self._forward_single(observation)

        mode = encoded["mode"]
        opt_count = encoded["option_count"]
        num_choices = opt_count + 1 if mode == "optional_single" else opt_count
        can_rerank = self._can_rerank(select, encoded)

        scalar_v_f = float(scalar_v.item())
        factor_v_list = [float(x) for x in factor_v.detach().cpu().tolist()]
        weight_list = [float(x) for x in weights.detach().cpu().tolist()]
        gate_f = float(gate.item())
        scm_potential = float(self.causal_model.potential(encoded["factors"]))

        factor_values_map = {
            CAUSAL_FACTOR_NAMES[i]: factor_v_list[i]
            for i in range(min(len(CAUSAL_FACTOR_NAMES), len(factor_v_list)))
        }
        factor_weights_map = {
            CAUSAL_FACTOR_NAMES[i]: weight_list[i]
            for i in range(min(len(CAUSAL_FACTOR_NAMES), len(weight_list)))
        }

        if num_choices <= 0:
            return {
                "promptType": prompt_type,
                "mode": mode,
                "reranked": False,
                "stateValue": scalar_v_f,
                "factorValues": factor_values_map,
                "factorWeights": factor_weights_map,
                "gate": gate_f,
                "scmPotential": scm_potential,
                "causalWeight": self.causal_weight,
                "topK": self.top_k,
                "chosenSelection": [],
                "options": [],
                "_encoded": encoded,
                "_optionScores": [],
            }

        active_logits = logits[:num_choices]
        if mode == "multi_bernoulli":
            probs_t = torch.sigmoid(active_logits)
            log_probs_t = torch.log(probs_t.clamp(min=1e-7))
        else:
            log_probs_t = torch.log_softmax(active_logits, dim=0)
            probs_t = torch.exp(log_probs_t)

        k = min(self.top_k, num_choices)
        top_indices = torch.topk(active_logits, k=k).indices.detach().cpu().tolist()
        top_set = set(top_indices)

        causal_score_by_idx = {}
        factor_deltas_by_idx = {}
        with torch.no_grad():
            idx_t = torch.tensor(top_indices, dtype=torch.long, device=self.device)
            h_opt_k = h_opt.index_select(0, idx_t)
            h_state_k = h_state.unsqueeze(0).expand(k, -1)
            deltas_k = self.model.intervention_head(
                torch.cat([h_state_k, h_opt_k], dim=-1)
            )  # [k, K]
            c_scores_k = (deltas_k * weights.unsqueeze(0)).sum(dim=-1)  # [k]
            deltas_list = deltas_k.detach().cpu().tolist()
            c_scores_list = c_scores_k.detach().cpu().tolist()

        for pos, idx in enumerate(top_indices):
            c_score = float(c_scores_list[pos])
            if not math.isfinite(c_score):
                c_score = 0.0
            causal_score_by_idx[idx] = c_score
            d_row = deltas_list[pos]
            factor_deltas_by_idx[idx] = {
                CAUSAL_FACTOR_NAMES[j]: float(d_row[j]) if math.isfinite(float(d_row[j])) else 0.0
                for j in range(min(len(CAUSAL_FACTOR_NAMES), len(d_row)))
            }

        logits_list = [float(x) for x in active_logits.detach().cpu().tolist()]
        log_probs_list = [float(x) for x in log_probs_t.detach().cpu().tolist()]
        probs_list = [float(x) for x in probs_t.detach().cpu().tolist()]

        top_combined_scores = []
        for idx in top_indices:
            top_combined_scores.append(
                log_probs_list[idx] + self.causal_weight * causal_score_by_idx[idx]
            )
        min_top_combined = min(top_combined_scores) if top_combined_scores else 0.0

        entries = []
        option_scores = [0.0] * opt_count
        for idx in range(num_choices):
            is_none = mode == "optional_single" and idx == opt_count
            if is_none:
                opt_index = -1
                sel_val = []
                opt_type = "CHOOSE_NONE"
                opt_label = "Choose none / pass optional prompt"
            else:
                opt = options[idx]
                opt_index = idx
                sel_val = [idx]
                opt_type = str(opt.get("type") or "")
                opt_label = str(opt.get("label") or opt_type)

            lp = log_probs_list[idx]
            prob = probs_list[idx]
            in_top = idx in top_set
            c_score = causal_score_by_idx.get(idx, 0.0)
            f_deltas = factor_deltas_by_idx.get(
                idx, {name: 0.0 for name in CAUSAL_FACTOR_NAMES}
            )
            if in_top:
                combined = lp + self.causal_weight * c_score
            else:
                # Keep non-top-K options ordered below the top-K reranked pool
                # so argmax(score(obs)) stays consistent with top-K reranking.
                combined = min(lp, min_top_combined - 1e-4 + 1e-5 * lp)

            if not is_none and 0 <= idx < opt_count:
                option_scores[idx] = float(combined)

            entries.append({
                "index": opt_index,
                "selection": sel_val,
                "type": opt_type,
                "label": opt_label,
                "policyLogit": logits_list[idx],
                "policyLogProb": lp,
                "policyProb": prob,
                "causalScore": c_score,
                "combinedScore": float(combined),
                "factorDeltas": f_deltas,
                "reranked": bool(can_rerank and in_top),
                "stateValue": scalar_v_f,
            })

        entries.sort(key=lambda item: (-item["combinedScore"], -item["policyLogit"]))

        if can_rerank:
            top_entries = [e for e in entries if e["reranked"]]
            chosen_entry = top_entries[0] if top_entries else entries[0]
            chosen_selection = list(chosen_entry["selection"])
        elif mode == "single":
            chosen_selection = [int(torch.argmax(active_logits).item())]
        elif mode == "optional_single":
            best = int(torch.argmax(active_logits).item())
            chosen_selection = [] if best == opt_count else [best]
        elif mode == "multi_bernoulli":
            max_c = encoded["max_count"]
            chosen = [i for i in range(opt_count) if logits_list[i] > 0.0]
            if len(chosen) > max_c:
                chosen = sorted(chosen, key=lambda i: -logits_list[i])[:max_c]
            chosen_selection = sorted(chosen)
        else:
            min_c = encoded["min_count"]
            ranked = sorted(range(opt_count), key=lambda i: -logits_list[i])
            chosen_selection = ranked[:min_c]

        if not is_legal_selection(chosen_selection, select):
            chosen_selection = clamp_selection(chosen_selection, select)

        return {
            "promptType": prompt_type,
            "mode": mode,
            "reranked": bool(can_rerank),
            "stateValue": scalar_v_f,
            "factorValues": factor_values_map,
            "factorWeights": factor_weights_map,
            "gate": gate_f,
            "scmPotential": scm_potential,
            "causalWeight": self.causal_weight,
            "topK": self.top_k,
            "chosenSelection": chosen_selection,
            "options": entries,
            "_encoded": encoded,
            "_optionScores": option_scores,
        }

    def explain_decision(self, observation):
        """Return ranked options with policyProb, causalScore, combinedScore,
        factorDeltas, and stateValue for inspection and coaching."""
        analysis = self._analyze_decision(observation)
        return {
            key: value
            for key, value in analysis.items()
            if not key.startswith("_")
        }

    def score(self, observation):
        """Return per-option scores incorporating causal-critic reranking."""
        select = select_block(observation)
        opt_count = len(options_of(select))
        if opt_count == 0:
            return []
        analysis = self._analyze_decision(observation)
        scores = analysis.get("_optionScores") or []
        if len(scores) != opt_count:
            return self.base_agent.score(observation)
        return scores

    def select(self, observation):
        """Select a legal action using fast causal-critic reranking on tactical prompts."""
        select = select_block(observation)
        sig = self.base_agent._state_sig(observation)
        if sig != self.base_agent._cancel_state_key:
            self.base_agent._cancel_state_key = sig
            self.base_agent._cancelled_sources = set()
            self.base_agent._cancelled_labels = set()
            self.base_agent._last_priority_action = None

        triv = trivial_prompt_selection(select)
        if triv is not None:
            return triv

        if (
            self.model.config.get("autoPayMana", True)
            and select.get("type") == "PAY_MANA"
        ):
            return self.base_agent.select(observation)

        analysis = self._analyze_decision(observation)
        if not analysis["reranked"]:
            return self.base_agent.select(observation)

        opts = options_of(select)
        top_entries = [e for e in analysis["options"] if e["reranked"]]

        if not self.deterministic and len(top_entries) >= 2:
            scores_t = torch.tensor(
                [e["combinedScore"] for e in top_entries],
                dtype=torch.float32,
                device=self.device,
            )
            dist = torch.distributions.Categorical(logits=scores_t)
            picked = int(dist.sample().item())
            selection = list(top_entries[picked]["selection"])
        else:
            selection = list(analysis["chosenSelection"])

        # Preserve RLAgent cancel-loop protection on PRIORITY prompts.
        if (
            select.get("type") == "PRIORITY"
            and (self.base_agent._cancelled_sources or self.base_agent._cancelled_labels)
            and selection
        ):
            idx = selection[0]
            if 0 <= idx < len(opts) and self.base_agent._is_cancelled(opts[idx]):
                for entry in analysis["options"]:
                    cand_idx = entry["index"]
                    if 0 <= cand_idx < len(opts) and not self.base_agent._is_cancelled(opts[cand_idx]):
                        selection = [cand_idx]
                        break

        if not is_legal_selection(selection, select):
            selection = clamp_selection(selection, select)

        if select.get("type") == "PRIORITY" and selection and 0 <= selection[0] < len(opts):
            chosen_opt = opts[selection[0]]
            if chosen_opt.get("type") in ("CAST_SPELL", "ACTIVATE_ABILITY"):
                self.base_agent._last_priority_action = (
                    (chosen_opt.get("payload") or {}).get("sourceId"),
                    str(chosen_opt.get("label") or ""),
                )
        return selection

    def evaluate_state(self, observation, root_seat=None, player_names=DEFAULT_PLAYER_NAMES):
        """Evaluate an observation from ``root_seat``'s perspective using
        ``V(s) + potential_weight * StrategicCausalModel.potential(s)``."""
        _, _, _, _, scalar_v, _, _, _ = self._forward_single(observation)
        acting_v = float(scalar_v.item())
        if not math.isfinite(acting_v):
            acting_v = 0.0

        acting_seat = resolve_acting_seat(observation, player_names)
        if root_seat is not None and acting_seat in (0, 1) and acting_seat != root_seat:
            root_v = -acting_v
        else:
            root_v = acting_v

        pidx = (
            _player_index_for_seat(observation, root_seat, player_names)
            if root_seat is not None
            else (select_block(observation).get("playerIndex"))
        )
        factors = self.causal_model.extract(observation, perspective_seat=pidx)
        pot = float(self.causal_model.potential(factors))
        if not math.isfinite(pot):
            pot = 0.0

        ev = root_v + self.potential_weight * pot
        return {
            "ev": float(ev),
            "stateValue": float(root_v),
            "scmPotential": float(pot),
        }

    def is_critical_branch_point(self, observation):
        """Heuristic detector for critical tactical branch points
        (combat, non-empty stack, targeting/modes, or tight top-2 policy margin)."""
        select = select_block(observation)
        options = options_of(select)
        if len(options) < 2 or trivial_prompt_selection(select) is not None:
            return False
        prompt_type = str(select.get("type") or "").upper()
        if prompt_type not in RERANK_PROMPT_TYPES:
            return False
        current = (observation or {}).get("current") or {}
        phase = str(current.get("phase") or "").upper()
        step = str(current.get("step") or "").upper()
        stack = current.get("stack") or []
        if stack or "COMBAT" in phase or "ATTACK" in step or "BLOCK" in step:
            return True
        if prompt_type in ("TARGET", "MODE", "YES_NO"):
            return True
        # Multiple active spells/abilities or close top-2 policy decision.
        non_pass = [
            o for o in options
            if str(o.get("type") or "") not in ("PASS_PRIORITY",)
        ]
        if len(non_pass) >= 2:
            return True
        return False

    def select_with_replay_search(
        self,
        observation,
        bridge_factory,
        deck0,
        deck1,
        action_prefix,
        seed=None,
        max_turns=None,
        player_names=DEFAULT_PLAYER_NAMES,
        beam_width=None,
        lookahead_plies=None,
        critical_only=False,
        return_details=False,
    ):
        """Exact replay-branch lookahead over the top-``beam_width`` candidates.

        Uses ``magic_cabt.search.replay_search.branch_replay`` to step each
        candidate through XMage for ``lookahead_plies`` decisions under the
        base policy network, evaluates leaf states via ``V(s') + potential_weight * Phi(s')``,
        and picks the highest-EV line. Fails closed back to fast causal-critic
        reranking on any divergence or error.
        """
        select = select_block(observation)
        fallback_selection = self.select(observation)

        def _finish(sel, details):
            if not is_legal_selection(sel, select):
                sel = clamp_selection(sel, select)
            return (sel, details) if return_details else sel

        if bridge_factory is None or trivial_prompt_selection(select) is not None:
            return _finish(
                fallback_selection,
                {"usedReplaySearch": False, "reason": "trivial_or_no_bridge"},
            )
        if select.get("type") == "PAY_MANA":
            return _finish(
                fallback_selection,
                {"usedReplaySearch": False, "reason": "pay_mana"},
            )
        if critical_only and not self.is_critical_branch_point(observation):
            return _finish(
                fallback_selection,
                {"usedReplaySearch": False, "reason": "non_critical"},
            )

        analysis = self._analyze_decision(observation)
        mode = analysis["mode"]
        if mode not in ("single", "optional_single") or len(analysis["options"]) < 2:
            return _finish(
                fallback_selection,
                {"usedReplaySearch": False, "reason": "unsupported_mode"},
            )

        bw = max(1, int(beam_width if beam_width is not None else self.beam_width))
        plies = max(
            1,
            int(lookahead_plies if lookahead_plies is not None else self.lookahead_plies),
        )
        candidates = []
        seen_keys = set()
        for entry in analysis["options"]:
            cand = list(entry["selection"])
            key = tuple(cand)
            if key in seen_keys or not is_legal_selection(cand, select):
                continue
            seen_keys.add(key)
            candidates.append(cand)
            if len(candidates) >= bw:
                break

        if len(candidates) < 2:
            return _finish(
                fallback_selection,
                {"usedReplaySearch": False, "reason": "insufficient_candidates"},
            )

        root_seat = resolve_acting_seat(observation, player_names)
        leaf_obs_by_cand = {}

        def _rollout_factory(candidate):
            cand_key = tuple(candidate)

            def _rollout_cb(obs, _seat):
                leaf_obs_by_cand[cand_key] = copy.deepcopy(obs)
                sel_block = select_block(obs)
                sel = self.base_agent.select(obs)
                if not is_legal_selection(sel, sel_block):
                    sel = clamp_selection(sel, sel_block)
                return sel

            return _rollout_cb

        try:
            search_result = branch_replay(
                bridge_factory=bridge_factory,
                deck0=deck0,
                deck1=deck1,
                prefix=list(action_prefix or []),
                expected_observation=observation,
                expected_select=select,
                seed=seed,
                max_turns=max_turns,
                player_names=tuple(player_names),
                candidates=candidates,
                root_player_index=root_seat,
                rollout_agent_factory=_rollout_factory,
                max_rollout_decisions=(0 if plies <= 1 else plies),
                fail_fast=False,
            )
        except Exception as error:
            return _finish(
                fallback_selection,
                {
                    "usedReplaySearch": False,
                    "reason": "replay_error",
                    "error": "%s: %s" % (type(error).__name__, error),
                },
            )

        prior_by_key = {
            tuple(entry["selection"]): float(entry["combinedScore"])
            for entry in analysis["options"]
        }
        evaluated_branches = []
        for branch in search_result.get("branches") or []:
            if not isinstance(branch, dict) or not branch.get("complete") or branch.get("error"):
                continue
            cand = list(branch.get("selectedIndices") or [])
            if not is_legal_selection(cand, select):
                continue
            cand_key = tuple(cand)
            if branch.get("finished"):
                reward = branch.get("reward")
                if reward is None:
                    terminal_val = 0.0
                else:
                    terminal_val = (1.0 + self.potential_weight) * (2.0 * float(reward) - 1.0)
                ev = float(terminal_val)
                state_v = float(2.0 * float(reward) - 1.0) if reward is not None else 0.0
                scm_pot = 0.0
            else:
                leaf_obs = leaf_obs_by_cand.get(cand_key) or branch.get("nextObservation")
                if not isinstance(leaf_obs, dict):
                    continue
                eval_info = self.evaluate_state(
                    leaf_obs, root_seat=root_seat, player_names=player_names
                )
                ev = eval_info["ev"]
                state_v = eval_info["stateValue"]
                scm_pot = eval_info["scmPotential"]

            if not math.isfinite(ev):
                continue
            evaluated_branches.append({
                "selection": cand,
                "ev": float(ev),
                "stateValue": float(state_v),
                "scmPotential": float(scm_pot),
                "priorScore": prior_by_key.get(cand_key, 0.0),
                "finished": bool(branch.get("finished")),
                "reward": branch.get("reward"),
                "rolloutDecisions": int(branch.get("rolloutDecisions") or 0),
            })

        if not evaluated_branches:
            return _finish(
                fallback_selection,
                {
                    "usedReplaySearch": False,
                    "reason": "all_branches_failed",
                    "branches": search_result.get("branches") or [],
                },
            )

        evaluated_branches.sort(
            key=lambda b: (-b["ev"], -b["priorScore"])
        )
        best = evaluated_branches[0]
        return _finish(
            list(best["selection"]),
            {
                "usedReplaySearch": True,
                "chosenSelection": list(best["selection"]),
                "bestEV": best["ev"],
                "branches": evaluated_branches,
            },
        )


def load_search_agent(
    checkpoint_path,
    causal_weight=0.35,
    top_k=4,
    beam_width=3,
    lookahead_plies=3,
    potential_weight=0.25,
    deterministic=True,
    device="cpu",
    seed=None,
):
    """Load a trained PPO checkpoint (MLP or Entity) into a ``LookaheadRLAgent``."""
    _require_torch()
    base_agent = load_rl_agent(
        checkpoint_path,
        deterministic=deterministic,
        device=device,
        seed=seed,
    )
    return LookaheadRLAgent(
        base_agent,
        causal_weight=causal_weight,
        top_k=top_k,
        beam_width=beam_width,
        lookahead_plies=lookahead_plies,
        potential_weight=potential_weight,
        deterministic=deterministic,
        name="search:%s" % os.path.basename(checkpoint_path),
    )
