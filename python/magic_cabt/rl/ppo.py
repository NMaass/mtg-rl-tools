"""Dynamic legal-option Masked PPO with exact CGFA-PPO Causal Credit Assignment.

Trains a local PyTorch actor-critic directly against live XMage games via
``CabtBridge``:

- Dynamic option scoring: scores whatever legal options XMage supplies at each
  decision (no fixed card/action enum), so one ~120K-param model runs on full-
  fidelity Magic across arbitrary decks and weird formats.
- Trivial-prompt filtering: forced 1-option prompts (e.g. forced Pass priority)
  execute immediately without polluting the RL trajectory buffer, cutting
  credit-assignment horizon ~3x and fixing stack-delay attribution.
- Full prompt coverage: single-choice (Categorical), optional single-choice
  (Categorical + CHOOSE_NONE), multi-select attackers/blockers (Independent
  Bernoulli), and forced multi-select (Plackett-Luce).
- Three testable causal credit modes (matching arXiv:2605.06066):
    * ``terminal``         : sparse terminal +1 / -1 only (control baseline)
    * ``causal_potential`` : terminal + annealed Ng-et-al. SCM potential shaping
    * ``causal_factored``  : CGFA-PPO (Appendix E) — per-factor V_k(s) heads,
                             per-factor backward GAE A_k, learnable softmax w_k,
                             state-conditional gate g(s) blending A_used, and
                             Pearson intervention-calibration loss vs epsilon_k.
- Vectorized batched PPO updates + backward GAE with optional ``endgame_weight``.
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
import random

from magic_cabt.agents.base import (
    Agent,
    clamp_selection,
    is_legal_selection,
    make_agent,
    options_of,
    select_block,
)
from magic_cabt.agents.heuristic_agent import (
    build_object_index,
    mana_option_matches_unpaid,
    special_mana_key,
)
from magic_cabt.eval.play import (
    DEFAULT_PLAYER_NAMES,
    _winner_seat,
    resolve_acting_seat,
)
from magic_cabt.protocol import CabtGameError, CabtProtocolError
from magic_cabt.models.torch_ranker import hash_features
from magic_cabt.rl.causal_reward import (
    CAUSAL_FACTOR_NAMES,
    CAUSAL_MODES,
    StrategicCausalModel,
    compute_backward_gae,
    compute_per_factor_gae,
    pearson_corr,
)
from magic_cabt.rl.league import LeaguePool
from magic_cabt.training.features import option_text, state_text

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional speedup
    np = None

try:
    import torch
    from torch import nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - exercised only without torch
    torch = None
    nn = None
    F = None

__all__ = [
    "TORCH_AVAILABLE",
    "DEFAULT_PPO_CONFIG",
    "CausalOptionActorCritic",
    "RLAgent",
    "PPOTrainer",
    "encode_decision",
    "encode_obs",
    "is_trivial_prompt",
    "load_rl_agent",
]

TORCH_AVAILABLE = torch is not None

_NUM_PROMPT_FEATURES = 4
_NUM_OPTION_TYPE_FEATURES = 20
_CHOOSE_NONE_OPTION = {
    "index": -1,
    "type": "CHOOSE_NONE",
    "label": "Choose none / pass optional prompt",
    "payload": {},
}

DEFAULT_PPO_CONFIG = {
    "arch": "mlp",
    "embeddingBackend": "hash",
    "embeddingDim": 384,
    "maxEntities": 48,
    "attentionHeads": 4,
    "transformerLayers": 2,
    "stateHashDim": 256,
    "optionHashDim": 128,
    "hiddenDim": 128,
    "layers": 2,
    "causalMode": "causal_factored",
    "gamma": 0.99,
    "gaeLambda": 0.95,
    "clipEps": 0.2,
    "lr": 3e-4,
    "lrMin": 5e-5,
    "totalEpisodes": 0,
    "valueCoef": 0.5,
    "entropyCoef": 0.02,
    "causalFactorCoef": 0.35,
    "interventionCoef": 0.25,
    "shapingScale": 0.20,
    "shapingAnnealEpisodes": 0,
    "endgameWeight": 0.0,
    "klCoef": 0.03,
    "klMinCoef": 0.002,
    "klAnnealEpisodes": 0,
    "updateDevice": None,
    "skipTrivial": True,
    "autoPayMana": True,
    "ppoEpochs": 4,
    "updateMiniBatchSize": 256,
    "maxGradNorm": 0.5,
}


def auto_pay_mana_selection(select, excluded_special=None, cancelled_sources=None):
    """Arena-style deterministic auto-tapper for mechanical PAY_MANA prompts.

    Prefers matching mana already in the pool, then non-pain matching sources,
    then painland matching sources, then special mana (Convoke/Delve/Phyrexian),
    and only cancels if no legal source can pay the unpaid cost. Keeps 100% of
    strategic decisions (casts, targets, modes, triggers, combat, mulligans)
    under the RL policy while eliminating CAST_SPELL -> CANCEL infinite loops.
    """
    options = options_of(select)
    if not options:
        return []
    best_idx = 0
    best_score = -1e9
    for idx, opt in enumerate(options):
        otype = str(opt.get("type") or "")
        payload = opt.get("payload") or {}
        rule = str(payload.get("abilityRule") or "").lower()
        match = mana_option_matches_unpaid(opt)
        if otype == "PROMPT_MANA_POOL":
            score = 35.0 if match >= 2 else (20.0 if match == 1 else (5.0 if match == 0 else -50.0))
        elif otype == "PROMPT_MANA_SOURCE":
            # Never tap the exact permanent whose {T} ability we're paying for
            # (e.g. Desolate Lighthouse / Gavony Township)!
            if payload.get("objectId") and payload.get("objectId") == payload.get("sourceId"):
                score = -35.0
            else:
                pain_penalty = -0.5 if "damage to you" in rule else 0.0
                if match >= 2:
                    # Always satisfy colored requirements before generic/colorless!
                    score = 25.0 + pain_penalty
                elif match == 1:
                    score = 12.0 + pain_penalty
                elif match == 0:
                    score = 8.0 + pain_penalty
                else:
                    score = -40.0
        elif otype == "PROMPT_SPECIAL_MANA":
            src = payload.get("sourceId")
            if (
                (excluded_special and special_mana_key(opt) in excluded_special)
                or (cancelled_sources and src and src in cancelled_sources)
            ):
                score = -45.0
            elif match >= 2:
                score = 22.0
            elif match >= 0:
                score = 18.0
            else:
                score = -35.0
        elif otype == "PROMPT_CANCEL_PAYMENT":
            score = -10.0
        else:
            score = 0.0
        if score > best_score:
            best_score = score
            best_idx = idx
    return clamp_selection([best_idx], select)


def _require_torch():
    if torch is None:
        raise ImportError(
            "magic_cabt.rl.ppo requires PyTorch; install with: pip install torch"
        )


@contextlib.contextmanager
def _parallel_inference_threads(enabled=True):
    """Avoid PyTorch OpenMP oversubscription while worker threads run inference."""
    if not enabled or torch is None:
        yield
        return
    prev = torch.get_num_threads()
    if prev <= 1:
        yield
        return
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(prev)


def _is_mana_floating_option(opt):
    otype = str((opt or {}).get("type") or "")
    label = str((opt or {}).get("label") or "").lower()
    return otype == "ACTIVATE_ABILITY" and ("add {" in label or "add one mana" in label)


def trivial_prompt_selection(select):
    """Return a forced/no-op selection if the prompt has no strategic choice, else None.

    Two cases (matching MTG Arena auto-yield behavior):
      1. Forced 1-option prompt: ``minCount == 1`` and ``len(option) == 1`` -> ``[0]``.
      2. Mana-only ``PRIORITY`` prompt: the only options are ``PASS_PRIORITY``
         and pure mana-floating land abilities (no land drop, spell, special
         action, or non-mana ability) -> choose the ``PASS_PRIORITY`` index.
    """
    if not isinstance(select, dict):
        return None
    options = options_of(select)
    min_count = select.get("minCount")
    min_count = 0 if not isinstance(min_count, int) else min_count
    if min_count == 1 and len(options) == 1:
        return [0]
    if select.get("type") == "PRIORITY" and options:
        pass_idx = None
        all_trivial = True
        for idx, opt in enumerate(options):
            otype = str(opt.get("type") or "")
            if otype == "PASS_PRIORITY":
                pass_idx = idx
            elif _is_mana_floating_option(opt):
                continue
            else:
                all_trivial = False
                break
        if all_trivial and pass_idx is not None:
            return [pass_idx]
    return None


def is_trivial_prompt(select):
    """True when the engine prompt has no strategic branching."""
    return trivial_prompt_selection(select) is not None


def _prompt_mode(select, option_count):
    min_count = select.get("minCount")
    max_count = select.get("maxCount")
    min_count = 0 if not isinstance(min_count, int) else min_count
    if not isinstance(max_count, int) or max_count <= 0:
        max_count = option_count
    if option_count == 0:
        return "empty", 0, 0
    if min_count == 1 and max_count == 1:
        return "single", 1, 1
    if min_count == 0 and max_count == 1:
        return "optional_single", 0, 1
    if min_count == 0:
        return "multi_bernoulli", 0, max_count
    return "multi_required", min_count, max_count


def _acting_player_id_from_obs(observation):
    select = select_block(observation)
    seat = select.get("playerIndex")
    current = (observation or {}).get("current") or {}
    for p in current.get("players") or []:
        if isinstance(p, dict) and p.get("playerIndex") == seat:
            return p.get("playerId")
    return None


def _option_type_flags(option, acting_id=None, obj_index=None):
    opt_type = str((option or {}).get("type") or "")
    label = str((option or {}).get("label") or "").lower()
    is_mana_ability = _is_mana_floating_option(option)
    mana_match = mana_option_matches_unpaid(option)
    payload = (option or {}).get("payload") or {}
    target_id = payload.get("targetId") if isinstance(payload, dict) else None
    meta = (obj_index or {}).get(target_id) or {}
    ctrl_id = (
        (payload.get("controllerId") if isinstance(payload, dict) else None)
        or meta.get("controllerId")
    )
    owner_id = (
        (payload.get("ownerId") if isinstance(payload, dict) else None)
        or meta.get("ownerId")
    )
    ref_id = ctrl_id or target_id or owner_id
    is_own_target = (
        acting_id is not None and ref_id is not None
        and (target_id == acting_id or ctrl_id == acting_id)
    )
    is_opp_target = (
        acting_id is not None and ref_id is not None and not is_own_target
    )
    types = [str(t).upper() for t in (meta.get("cardTypes") or [])]
    t_power = min(1.0, max(0.0, float(meta.get("power") or 0.0) / 10.0))
    t_tough = min(1.0, max(0.0, float(meta.get("toughness") or 0.0) / 10.0))
    t_is_creature = 1.0 if "CREATURE" in types else 0.0
    t_is_player = 1.0 if (opt_type == "PROMPT_PLAYER" or meta.get("isPlayer")) else 0.0
    return [
        1.0 if opt_type == "PASS_PRIORITY" else 0.0,
        1.0 if opt_type == "PLAY_LAND" else 0.0,
        1.0 if opt_type == "CAST_SPELL" else 0.0,
        1.0 if (opt_type == "ACTIVATE_ABILITY" and not is_mana_ability) else 0.0,
        1.0 if is_mana_ability else 0.0,
        1.0 if opt_type in ("PROMPT_MANA_POOL", "PROMPT_MANA_SOURCE", "PROMPT_SPECIAL_MANA") else 0.0,
        1.0 if opt_type == "PROMPT_CANCEL_PAYMENT" else 0.0,
        1.0 if opt_type == "PROMPT_ATTACKER" else 0.0,
        1.0 if opt_type == "PROMPT_BLOCKER" else 0.0,
        1.0 if opt_type == "PROMPT_KEEP" else 0.0,
        1.0 if opt_type == "PROMPT_MULLIGAN" else 0.0,
        1.0 if opt_type == "CHOOSE_NONE" else 0.0,
        1.0 if mana_match > 0 else 0.0,
        1.0 if mana_match < 0 else 0.0,
        1.0 if is_own_target else 0.0,
        1.0 if is_opp_target else 0.0,
        t_power,
        t_tough,
        t_is_creature,
        t_is_player,
    ]


def _rich_state_text(observation, select, acting_id):
    base = state_text({"observation": observation, "select": select})
    extras = []
    msg = select.get("message")
    if msg:
        extras.append("msg=%s" % msg)
    current = (observation or {}).get("current") or {}
    stack = current.get("stack") or []
    if stack and isinstance(stack[-1], dict):
        top = stack[-1]
        ref = top.get("ref") if isinstance(top.get("ref"), dict) else {}
        sname = top.get("name") or ref.get("name")
        scid = top.get("controllerId") or ref.get("controllerId")
        who = "own" if (acting_id is not None and scid == acting_id) else "opp"
        if sname:
            extras.append("stack_top=%s:%s" % (who, sname))
    # Own visible hand card names (perspective-safe)
    seat = select.get("playerIndex")
    for p in current.get("players") or []:
        if isinstance(p, dict) and p.get("playerIndex") == seat:
            hand = p.get("hand") or []
            if hand:
                names = []
                for c in hand[:10]:
                    if isinstance(c, dict):
                        cname = c.get("name") or (c.get("ref") or {}).get("name")
                        if cname:
                            names.append(str(cname))
                if names:
                    extras.append("hand=%s" % ",".join(names))
            break
    return (base + " | " + " | ".join(extras)) if extras else base


def _rich_option_text(option):
    base = option_text(option)
    payload = (option or {}).get("payload") or {}
    if isinstance(payload, dict):
        extras = []
        for key in ("abilityRule", "unpaid", "manaType", "sourceName", "targetName"):
            val = payload.get(key)
            if val:
                extras.append("%s=%s" % (key, val))
        if extras:
            return base + " | " + " | ".join(extras)
    return base


def encode_decision(observation, causal_model, state_hash_dim=256,
                    option_hash_dim=128):
    """Encode a live CABT observation into fixed-width state + dynamic options."""
    select = select_block(observation)
    options = options_of(select)
    option_count = len(options)
    mode, min_count, max_count = _prompt_mode(select, option_count)

    factors = causal_model.extract(observation)
    fvec = [float(factors[name]) for name in CAUSAL_FACTOR_NAMES]

    acting_id = _acting_player_id_from_obs(observation)
    current = (observation or {}).get("current") or {}
    obj_index = build_object_index(current)
    stext = _rich_state_text(observation, select, acting_id)
    prompt_feats = [
        min(1.0, float(min_count) / 8.0),
        min(1.0, float(max_count) / 8.0),
        min(1.0, float(option_count) / 16.0),
        1.0 if min_count == 0 else 0.0,
    ]
    state_vec = hash_features(stext, state_hash_dim) + fvec + prompt_feats

    encoded_options = []
    for opt in options:
        otext = _rich_option_text(opt)
        encoded_options.append(
            hash_features(otext, option_hash_dim) + _option_type_flags(opt, acting_id, obj_index)
        )
    if mode == "optional_single":
        encoded_options.append(
            hash_features(option_text(_CHOOSE_NONE_OPTION), option_hash_dim)
            + _option_type_flags(_CHOOSE_NONE_OPTION, acting_id, obj_index)
        )
    if not encoded_options:
        encoded_options.append([0.0] * (option_hash_dim + _NUM_OPTION_TYPE_FEATURES))

    return {
        "arch": "mlp",
        "state_vec": state_vec,
        "option_vecs": encoded_options,
        "factors": factors,
        "factor_vec": fvec,
        "mode": mode,
        "min_count": min_count,
        "max_count": max_count,
        "option_count": option_count,
        "select": select,
    }


def encode_obs(observation, causal_model, config, card_store=None,
               game_memory=None):
    """Dispatch observation encoding to ``entity`` or ``mlp`` encoder."""
    arch = (config or {}).get("arch") or "mlp"
    if arch == "entity":
        from magic_cabt.rl.card_embeddings import CardEmbeddingStore
        from magic_cabt.rl.entity_encoder import encode_entity_decision

        store = card_store
        if store is None:
            store = CardEmbeddingStore(
                backend=(config or {}).get("embeddingBackend", "hash"),
                dimension=int((config or {}).get("embeddingDim") or 384),
            )
        legacy_v1 = int((config or {}).get("entityExtraDim") or 30) == 15
        return encode_entity_decision(
            observation,
            causal_model,
            store,
            max_entities=int((config or {}).get("maxEntities") or 64),
            game_memory=game_memory,
            legacy_v1=legacy_v1,
        )
    return encode_decision(
        observation,
        causal_model,
        state_hash_dim=int((config or {}).get("stateHashDim") or 256),
        option_hash_dim=int((config or {}).get("optionHashDim") or 128),
    )


def _pack_encoded_batch(encoded_list, model, device):
    """Pack a list of encoded observations (mlp or entity) into padded tensors."""
    arch = (model.config or {}).get("arch") or "mlp"
    bsz = len(encoded_list)
    max_m = max(len(e["option_vecs"]) for e in encoded_list)
    opt_dim = model.option_in_dim

    if np is not None:
        opt_arr = np.zeros((bsz, max_m, opt_dim), dtype=np.float32)
        for bi, e in enumerate(encoded_list):
            ov = e["option_vecs"]
            m = len(ov)
            if m > 0:
                arr = ov if isinstance(ov, np.ndarray) else np.asarray(ov, dtype=np.float32)
                w = min(arr.shape[1], opt_dim)
                opt_arr[bi, :m, :w] = arr[:, :w]
        options_t = torch.from_numpy(opt_arr).to(device)
    else:
        opt_zero = [0.0] * opt_dim
        padded_opts = []
        for e in encoded_list:
            ov = [list(r) for r in e["option_vecs"]]
            if len(ov) < max_m:
                ov.extend([opt_zero] * (max_m - len(ov)))
            padded_opts.append(ov)
        options_t = torch.tensor(padded_opts, dtype=torch.float32, device=device)

    if arch == "entity":
        max_e = max(len(e["entity_rows"]) for e in encoded_list)
        first_ent_w = 0
        for e in encoded_list:
            rows = e["entity_rows"]
            if len(rows) > 0:
                first_ent_w = rows.shape[1] if (np is not None and isinstance(rows, np.ndarray)) else len(rows[0])
                break
        ent_dim = max(model.entity_in_dim, first_ent_w)
        has_target_idx = any("target_entity_idx" in e for e in encoded_list)
        has_source_idx = any("source_entity_idx" in e for e in encoded_list)

        if np is not None:
            glob_dim = len(encoded_list[0]["global_vec"])
            glob_arr = np.zeros((bsz, glob_dim), dtype=np.float32)
            ent_arr = np.zeros((bsz, max_e, ent_dim), dtype=np.float32)
            mask_arr = np.ones((bsz, max_e), dtype=bool)
            for bi, e in enumerate(encoded_list):
                gv = e["global_vec"]
                glob_arr[bi] = gv if isinstance(gv, np.ndarray) else np.asarray(gv, dtype=np.float32)
                rows = e["entity_rows"]
                rlen = len(rows)
                if rlen > 0:
                    rarr = rows if isinstance(rows, np.ndarray) else np.asarray(rows, dtype=np.float32)
                    w = min(rarr.shape[1], ent_dim)
                    ent_arr[bi, :rlen, :w] = rarr[:, :w]
                    mask_arr[bi, :rlen] = False
            globals_t = torch.from_numpy(glob_arr).to(device)
            entities_t = torch.from_numpy(ent_arr).to(device)
            mask_t = torch.from_numpy(mask_arr).to(device)
        else:
            globals_t = torch.tensor(
                [list(e["global_vec"]) for e in encoded_list],
                dtype=torch.float32, device=device,
            )
            ent_zero = [0.0] * ent_dim
            padded_ents = []
            pad_mask = []
            for e in encoded_list:
                rows = [list(r) for r in e["entity_rows"]]
                real_len = len(rows)
                if real_len < max_e:
                    rows.extend([ent_zero] * (max_e - real_len))
                padded_ents.append(rows)
                pad_mask.append([False] * real_len + [True] * (max_e - real_len))
            entities_t = torch.tensor(padded_ents, dtype=torch.float32, device=device)
            mask_t = torch.tensor(pad_mask, dtype=torch.bool, device=device)

        target_idx_t = None
        if has_target_idx:
            if np is not None:
                t_arr = np.full((bsz, max_m), -1, dtype=np.int64)
                for bi, e in enumerate(encoded_list):
                    ti = e.get("target_entity_idx")
                    if ti is not None and len(ti) > 0:
                        k = min(len(ti), max_m)
                        t_arr[bi, :k] = ti[:k]
                target_idx_t = torch.from_numpy(t_arr).to(device)
            else:
                t_rows = []
                for e in encoded_list:
                    ti = list(e.get("target_entity_idx") or [])[:max_m]
                    if len(ti) < max_m:
                        ti.extend([-1] * (max_m - len(ti)))
                    t_rows.append(ti)
                target_idx_t = torch.tensor(t_rows, dtype=torch.long, device=device)

        source_idx_t = None
        if has_source_idx:
            if np is not None:
                s_arr = np.full((bsz, max_m), -1, dtype=np.int64)
                for bi, e in enumerate(encoded_list):
                    si = e.get("source_entity_idx")
                    if si is not None and len(si) > 0:
                        k = min(len(si), max_m)
                        s_arr[bi, :k] = si[:k]
                source_idx_t = torch.from_numpy(s_arr).to(device)
            else:
                s_rows = []
                for e in encoded_list:
                    si = list(e.get("source_entity_idx") or [])[:max_m]
                    if len(si) < max_m:
                        si.extend([-1] * (max_m - len(si)))
                    s_rows.append(si)
                source_idx_t = torch.tensor(s_rows, dtype=torch.long, device=device)

        return ("entity", globals_t, entities_t, mask_t, options_t, target_idx_t, source_idx_t)

    if np is not None:
        st_arr = np.asarray([e["state_vec"] for e in encoded_list], dtype=np.float32)
        states_t = torch.from_numpy(st_arr).to(device)
    else:
        states_t = torch.tensor(
            [list(e["state_vec"]) for e in encoded_list],
            dtype=torch.float32, device=device,
        )
    return ("mlp", states_t, options_t)


def _forward_packed(model, packed):
    if packed[0] == "entity":
        target_idx = packed[5] if len(packed) > 5 else None
        source_idx = packed[6] if len(packed) > 6 else None
        if target_idx is not None or source_idx is not None:
            try:
                return model.forward_entity_batch(
                    packed[1], packed[2], packed[3], packed[4],
                    target_idx=target_idx, source_idx=source_idx,
                )
            except TypeError:
                return model.forward_entity_batch(
                    packed[1], packed[2], packed[3], packed[4]
                )
        return model.forward_entity_batch(packed[1], packed[2], packed[3], packed[4])
    return model.forward_batch(packed[1], packed[2])


class CausalOptionActorCritic(nn.Module if nn is not None else object):
    """Dynamic legal-option actor + exact Appendix E CGFA-PPO factored critic."""

    def __init__(self, config=None, prior_weights=None):
        _require_torch()
        super(CausalOptionActorCritic, self).__init__()
        merged = dict(DEFAULT_PPO_CONFIG)
        if config:
            merged.update(config)
        self.config = merged

        self.num_factors = len(CAUSAL_FACTOR_NAMES)
        self.state_in_dim = (
            int(merged["stateHashDim"]) + self.num_factors + _NUM_PROMPT_FEATURES
        )
        self.option_in_dim = (
            int(merged["optionHashDim"]) + _NUM_OPTION_TYPE_FEATURES
        )
        hidden = int(merged["hiddenDim"])
        layers = max(1, int(merged["layers"]))

        # Shared state encoder
        state_layers = [
            nn.Linear(self.state_in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        ]
        for _ in range(layers - 1):
            state_layers.extend([nn.Linear(hidden, hidden), nn.Tanh()])
        self.state_encoder = nn.Sequential(*state_layers)

        # Dynamic legal-option actor head (shared across all legal options)
        self.option_proj = nn.Linear(self.option_in_dim, hidden)
        self.actor_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

        # Scalar value critic V(s)
        self.scalar_value_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )

        # CGFA-PPO Appendix E heads:
        #   - V_k(s) for k = 1..K (per-factor value heads)
        #   - g(s) in (0, 1) (state-conditional residual gate over A_scalar vs sum w_k A_k)
        #   - beta -> w_k = softmax(beta)_k (learnable factor mixture weights)
        self.factor_value_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, self.num_factors),
        )
        self.factor_to_scalar = nn.Linear(self.num_factors, 1)
        self.value_gate = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )
        prior = prior_weights or StrategicCausalModel().prior_weight_vector()
        init_beta = [math.log(max(1e-3, float(w))) for w in prior]
        self.factor_weight_logits = nn.Parameter(
            torch.tensor(init_beta, dtype=torch.float32)
        )

        # Intervention-calibration head predicting delta_hat(s, a) in R^K
        self.intervention_head = nn.Sequential(
            nn.Linear(hidden * 2, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, self.num_factors),
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.orthogonal_(self.actor_mlp[-1].weight, gain=0.05)
        nn.init.zeros_(self.actor_mlp[-1].bias)
        nn.init.orthogonal_(self.scalar_value_head[-1].weight, gain=0.5)
        nn.init.zeros_(self.scalar_value_head[-1].bias)
        nn.init.orthogonal_(self.factor_value_head[-1].weight, gain=0.25)
        nn.init.zeros_(self.factor_value_head[-1].bias)
        nn.init.constant_(self.factor_to_scalar.weight, 0.5)
        nn.init.zeros_(self.factor_to_scalar.bias)
        nn.init.zeros_(self.value_gate[-1].bias)

    def factor_weights(self):
        """Learnable mixture weights w_k = softmax(beta)_k (Eq. 11)."""
        return torch.softmax(self.factor_weight_logits, dim=0)

    def encode_single(self, state_t, options_t):
        """Single-step forward: state_t [D_s], options_t [M, D_o]."""
        h_state = self.state_encoder(state_t)             # [H]
        h_opt = torch.tanh(self.option_proj(options_t))   # [M, H]
        combined = torch.tanh(h_state.unsqueeze(0) + h_opt)
        logits = self.actor_mlp(combined).squeeze(-1)     # [M]
        return h_state, h_opt, logits

    def forward_batch(self, states_t, options_t):
        """Vectorized batch forward: states [B, D_s], options [B, M_max, D_o]."""
        h_state = self.state_encoder(states_t)                 # [B, H]
        h_opt = torch.tanh(self.option_proj(options_t))        # [B, M, H]
        combined = torch.tanh(h_state.unsqueeze(1) + h_opt)    # [B, M, H]
        logits = self.actor_mlp(combined).squeeze(-1)          # [B, M]
        scalar_v = self.scalar_value_head(h_state).squeeze(-1) # [B]
        factor_v = self.factor_value_head(h_state)             # [B, K]
        gates = torch.sigmoid(self.value_gate(h_state)).squeeze(-1)  # [B]
        return h_state, h_opt, logits, scalar_v, factor_v, gates

    def act(self, encoded, deterministic=False, device="cpu"):
        """Sample (or argmax) a legal selection with exact log-prob and values."""
        state_t = torch.tensor(encoded["state_vec"], dtype=torch.float32, device=device)
        options_t = torch.tensor(encoded["option_vecs"], dtype=torch.float32, device=device)
        h_state, _h_opt, logits = self.encode_single(state_t, options_t)
        scalar_v = self.scalar_value_head(h_state).squeeze(-1)
        factor_v = self.factor_value_head(h_state)
        gate = torch.sigmoid(self.value_gate(h_state)).squeeze(-1)

        mode = encoded["mode"]
        min_c = encoded["min_count"]
        max_c = encoded["max_count"]
        opt_count = encoded["option_count"]

        if mode == "empty":
            selection = []
            log_prob = torch.zeros((), device=device)
            entropy = torch.zeros((), device=device)
        elif mode == "single":
            dist = torch.distributions.Categorical(logits=logits[:opt_count])
            idx = int(torch.argmax(logits[:opt_count]).item()) if deterministic else int(dist.sample().item())
            selection = [idx]
            log_prob = dist.log_prob(torch.tensor(idx, device=device))
            entropy = dist.entropy()
        elif mode == "optional_single":
            dist = torch.distributions.Categorical(logits=logits[:opt_count + 1])
            idx = int(torch.argmax(logits[:opt_count + 1]).item()) if deterministic else int(dist.sample().item())
            selection = [] if idx == opt_count else [idx]
            log_prob = dist.log_prob(torch.tensor(idx, device=device))
            entropy = dist.entropy()
        elif mode == "multi_bernoulli":
            active_logits = logits[:opt_count]
            dist = torch.distributions.Bernoulli(logits=active_logits)
            bits = (active_logits > 0.0).to(torch.float32) if deterministic else dist.sample()
            chosen = [i for i in range(opt_count) if bits[i].item() > 0.5]
            if len(chosen) > max_c:
                chosen = sorted(
                    chosen, key=lambda i: float(active_logits[i].item()), reverse=True
                )[:max_c]
                bits = torch.zeros(opt_count, dtype=torch.float32, device=device)
                for i in chosen:
                    bits[i] = 1.0
            selection = sorted(chosen)
            log_prob = dist.log_prob(bits).sum()
            entropy = dist.entropy().mean()
        else:
            selection, log_prob, entropy = _sample_without_replacement(
                logits[:opt_count], min_c, deterministic=deterministic
            )

        return {
            "selection": selection,
            "log_prob": float(log_prob.item()),
            "entropy": float(entropy.item()),
            "value": float(scalar_v.item()),
            "factor_values": [float(x) for x in factor_v.detach().cpu().tolist()],
            "gate": float(gate.item()),
        }

    def save_checkpoint(self, path, metadata=None, card_store=None):
        _require_torch()
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(
            {
                "kind": "magic_cabt_cgfa_ppo_v2",
                "arch": "mlp",
                "config": self.config,
                "stateDict": self.state_dict(),
                "metadata": metadata or {},
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path, map_location="cpu"):
        _require_torch()
        payload = torch.load(path, map_location=map_location, weights_only=False)
        model = cls(payload.get("config") or {})
        model.load_state_dict(payload["stateDict"])
        model.eval()
        return model, payload.get("metadata") or {}


def _sample_without_replacement(logits, count, deterministic=False):
    device = logits.device
    remaining = logits.clone()
    chosen = []
    total_lp = torch.zeros((), device=device)
    total_ent = torch.zeros((), device=device)
    steps = min(count, int(logits.shape[0]))
    for _ in range(steps):
        dist = torch.distributions.Categorical(logits=remaining)
        idx = int(torch.argmax(remaining).item()) if deterministic else int(dist.sample().item())
        total_lp = total_lp + dist.log_prob(torch.tensor(idx, device=device))
        total_ent = total_ent + dist.entropy()
        chosen.append(idx)
        remaining[idx] = float("-inf")
    return chosen, total_lp, total_ent / float(max(1, steps))


def _eval_step_logits(logits, encoded, selection, device):
    mode = encoded["mode"]
    opt_count = encoded["option_count"]
    if mode == "empty":
        return torch.zeros((), device=device), torch.zeros((), device=device)
    if mode == "single":
        dist = torch.distributions.Categorical(logits=logits[:opt_count])
        idx = torch.tensor(selection[0], dtype=torch.long, device=device)
        return dist.log_prob(idx), dist.entropy()
    if mode == "optional_single":
        dist = torch.distributions.Categorical(logits=logits[:opt_count + 1])
        idx_val = selection[0] if selection else opt_count
        idx = torch.tensor(idx_val, dtype=torch.long, device=device)
        return dist.log_prob(idx), dist.entropy()
    if mode == "multi_bernoulli":
        active_logits = logits[:opt_count]
        dist = torch.distributions.Bernoulli(logits=active_logits)
        bits = torch.zeros(opt_count, dtype=torch.float32, device=device)
        for i in selection:
            if 0 <= i < opt_count:
                bits[i] = 1.0
        return dist.log_prob(bits).sum(), dist.entropy().mean()
    # multi_required (out-of-place masking to preserve autograd graph)
    remaining = logits[:opt_count]
    total_lp = torch.zeros((), device=device)
    total_ent = torch.zeros((), device=device)
    steps = max(1, len(selection))
    for idx in selection:
        dist = torch.distributions.Categorical(logits=remaining)
        idx_t = torch.tensor(idx, dtype=torch.long, device=device)
        total_lp = total_lp + dist.log_prob(idx_t)
        total_ent = total_ent + dist.entropy()
        mask = torch.zeros(opt_count, dtype=torch.bool, device=device)
        mask[idx] = True
        remaining = remaining.masked_fill(mask, float("-inf"))
    return total_lp, total_ent / float(steps)


def _batch_pearson_loss(pred, target):
    """Differentiable 1 - mean_k corr(pred[:, k], target[:, k]) across factors."""
    # pred, target: [B, K]
    if pred.shape[0] < 3:
        return F.mse_loss(pred, target)
    pred_c = pred - pred.mean(dim=0, keepdim=True)
    targ_c = target - target.mean(dim=0, keepdim=True)
    num = (pred_c * targ_c).sum(dim=0)
    denom = torch.sqrt(
        (pred_c.pow(2).sum(dim=0) + 1e-6) * (targ_c.pow(2).sum(dim=0) + 1e-6)
    )
    corr = torch.clamp(num / denom, -1.0, 1.0)
    # Only average over factors where target actually varied in this batch.
    active = (targ_c.pow(2).sum(dim=0) > 1e-6).to(pred.dtype)
    active_count = active.sum().clamp(min=1.0)
    corr_loss = ((1.0 - corr) * active).sum() / active_count
    return 0.5 * corr_loss + 0.5 * F.mse_loss(pred, target)


class RLAgent(Agent):
    """Live CABT Agent backed by a trained MLP or Entity Actor-Critic."""

    name = "rl"

    def __init__(self, model, causal_model=None, card_store=None,
                 deterministic=True, device="cpu", name=None):
        _require_torch()
        super(RLAgent, self).__init__(name)
        self.model = model
        self.causal_model = causal_model or StrategicCausalModel()
        self.card_store = card_store
        if (self.model.config or {}).get("arch") == "entity" and self.card_store is None:
            from magic_cabt.rl.card_embeddings import CardEmbeddingStore

            self.card_store = CardEmbeddingStore(
                backend=self.model.config.get("embeddingBackend", "hash"),
                dimension=int(self.model.config.get("embeddingDim") or 384),
            )
        self.deterministic = bool(deterministic)
        self.device = device
        self._cancel_state_key = None
        self._cancelled_sources = set()
        self._cancelled_labels = set()
        self._tried_special_mana = set()
        self._last_priority_action = None

    def _state_sig(self, observation):
        cur = (observation or {}).get("current") or {}
        return (
            cur.get("turnNumber"),
            cur.get("step"),
            cur.get("battlefieldSize"),
        )

    def _is_cancelled(self, opt):
        src = (opt.get("payload") or {}).get("sourceId")
        lbl = str(opt.get("label") or "")
        return (src and src in self._cancelled_sources) or (lbl and lbl in self._cancelled_labels)

    def select(self, observation):
        select = select_block(observation)
        sig = self._state_sig(observation)
        if sig != self._cancel_state_key:
            self._cancel_state_key = sig
            self._cancelled_sources = set()
            self._cancelled_labels = set()
            self._tried_special_mana = set()
            self._last_priority_action = None
        triv = trivial_prompt_selection(select)
        if triv is not None:
            return triv
        if self.model.config.get("autoPayMana", True) and select.get("type") == "PAY_MANA":
            sel = auto_pay_mana_selection(
                select,
                excluded_special=self._tried_special_mana,
                cancelled_sources=self._cancelled_sources,
            )
            opts = options_of(select)
            if sel and 0 <= sel[0] < len(opts):
                chosen_opt = opts[sel[0]]
                if chosen_opt.get("type") == "PROMPT_SPECIAL_MANA":
                    self._tried_special_mana.add(special_mana_key(chosen_opt))
                elif chosen_opt.get("type") == "PROMPT_CANCEL_PAYMENT":
                    src = (chosen_opt.get("payload") or {}).get("sourceId")
                    if src:
                        self._cancelled_sources.add(src)
                    if self._last_priority_action is not None:
                        lsrc, llbl = self._last_priority_action
                        if lsrc:
                            self._cancelled_sources.add(lsrc)
                        if llbl:
                            self._cancelled_labels.add(llbl)
            return sel
        encoded = encode_obs(
            observation,
            self.causal_model,
            self.model.config,
            card_store=self.card_store,
        )
        with torch.no_grad():
            out = self.model.act(
                encoded, deterministic=self.deterministic, device=self.device
            )
        selection = out["selection"]
        opts = options_of(select)
        # Avoid re-attempting an unpayable spell/ability cancelled on this exact state.
        if select.get("type") == "PRIORITY" and (self._cancelled_sources or self._cancelled_labels) and selection:
            idx = selection[0]
            if 0 <= idx < len(opts) and self._is_cancelled(opts[idx]):
                scores = self.score(observation)
                ranked = sorted(range(len(opts)), key=lambda i: -scores[i])
                for cand in ranked:
                    if not self._is_cancelled(opts[cand]):
                        selection = [cand]
                        break
        if not is_legal_selection(selection, select):
            selection = clamp_selection(selection, select)
        if select.get("type") == "PRIORITY" and selection and 0 <= selection[0] < len(opts):
            chosen_opt = opts[selection[0]]
            if chosen_opt.get("type") in ("CAST_SPELL", "ACTIVATE_ABILITY"):
                self._last_priority_action = (
                    (chosen_opt.get("payload") or {}).get("sourceId"),
                    str(chosen_opt.get("label") or ""),
                )
        return selection

    def score(self, observation):
        encoded = encode_obs(
            observation,
            self.causal_model,
            self.model.config,
            card_store=self.card_store,
        )
        with torch.no_grad():
            if hasattr(self.model, "score_options"):
                return self.model.score_options(encoded, device=self.device)
            state_t = torch.tensor(encoded["state_vec"], dtype=torch.float32, device=self.device)
            options_t = torch.tensor(encoded["option_vecs"], dtype=torch.float32, device=self.device)
            _, _, logits = self.model.encode_single(state_t, options_t)
            return [float(x) for x in logits[:encoded["option_count"]].cpu().tolist()]


def _infer_entity_cfg_from_state_dict(cfg, state_dict):
    """Infer legacy V1 vs V2 entity architecture dims from checkpoint weights."""
    inferred = dict(cfg or {})
    if not isinstance(state_dict, dict):
        return inferred
    gp_w = state_dict.get("global_proj.0.weight")
    if gp_w is not None and hasattr(gp_w, "shape") and len(gp_w.shape) == 2:
        g_in = int(gp_w.shape[1])
        inferred["globalFeatureDim"] = g_in
        if g_in == 32:
            inferred.setdefault("entityExtraDim", 15)
            inferred["pointerBinding"] = False
    ef_w = state_dict.get("entity_feat_proj.0.weight")
    if ef_w is not None and hasattr(ef_w, "shape") and len(ef_w.shape) == 2:
        inferred["entityExtraDim"] = int(ef_w.shape[1])
    of_w = state_dict.get("option_feat_proj.0.weight")
    if of_w is not None and hasattr(of_w, "shape") and len(of_w.shape) == 2:
        inferred["optionExtraDim"] = int(of_w.shape[1])
    oc_w = state_dict.get("option_combine.0.weight")
    if oc_w is not None and hasattr(oc_w, "shape") and len(oc_w.shape) == 2:
        hidden = int(oc_w.shape[0])
        if int(oc_w.shape[1]) == hidden * 3:
            inferred["pointerBinding"] = False
        elif int(oc_w.shape[1]) == hidden * 5:
            inferred["pointerBinding"] = True
    return inferred


def _sync_optimizer_device(optimizer, device):
    """Move non-step Adam state tensors to match ``device`` before stepping."""
    target = str(device)
    for state in optimizer.state.values():
        for key, val in list(state.items()):
            if key != "step" and torch.is_tensor(val) and str(val.device) != target:
                state[key] = val.to(device)


def load_rl_agent(checkpoint_path, deterministic=True, device="cpu", seed=None):
    """Load a trained PPO checkpoint (mlp or entity V1/V2) into an ``RLAgent``."""
    _require_torch()
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = payload.get("config") or {}
    arch = payload.get("arch") or cfg.get("arch") or "mlp"
    card_store = None
    if arch == "entity":
        from magic_cabt.rl.card_embeddings import CardEmbeddingStore
        from magic_cabt.rl.entity_encoder import EntityActorCritic

        state_dict = payload["stateDict"]
        inferred_cfg = _infer_entity_cfg_from_state_dict(cfg, state_dict)
        model = EntityActorCritic(inferred_cfg)
        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        cs_state = payload.get("cardStore") or {}
        backend = cs_state.get("backend") or inferred_cfg.get("embeddingBackend") or "hash"
        dim = int(cs_state.get("dimension") or inferred_cfg.get("embeddingDim") or 384)
        try:
            card_store = CardEmbeddingStore(backend=backend, dimension=dim)
        except ImportError:
            card_store = CardEmbeddingStore(backend="hash", dimension=dim)
        card_store.load_state(cs_state)
    else:
        model = CausalOptionActorCritic(cfg)
        model.load_state_dict(payload["stateDict"])
        model.to(device)
        model.eval()
    return RLAgent(
        model,
        card_store=card_store,
        deterministic=deterministic,
        device=device,
        name="rl:%s" % os.path.basename(checkpoint_path),
    )


class PPOTrainer(object):
    """Self-play and curriculum Masked PPO + CGFA-PPO trainer."""

    def __init__(self, config=None, causal_model=None, card_store=None,
                 device="cpu", seed=1):
        _require_torch()
        merged = dict(DEFAULT_PPO_CONFIG)
        if config:
            merged.update(config)
        if merged["causalMode"] not in CAUSAL_MODES:
            raise ValueError(
                "unknown causalMode %r; expected one of %s"
                % (merged["causalMode"], ", ".join(CAUSAL_MODES))
            )
        arch = str(merged.get("arch") or "mlp").lower()
        if arch not in ("mlp", "entity"):
            raise ValueError("unknown arch %r; expected 'mlp' or 'entity'" % (arch,))
        merged["arch"] = arch
        self.config = merged
        self.causal_model = causal_model or StrategicCausalModel()
        self.device = device
        raw_upd = merged.get("updateDevice")
        self.update_device = str(raw_upd) if raw_upd else self.device
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        torch.manual_seed(self.seed)

        self.card_store = card_store
        if arch == "entity":
            from magic_cabt.rl.card_embeddings import CardEmbeddingStore
            from magic_cabt.rl.entity_encoder import EntityActorCritic

            if self.card_store is None:
                self.card_store = CardEmbeddingStore(
                    backend=merged.get("embeddingBackend", "hash"),
                    dimension=int(merged.get("embeddingDim") or 384),
                )
            merged["embeddingBackend"] = self.card_store.backend
            merged["embeddingDim"] = int(self.card_store.dimension)
            self.model = EntityActorCritic(
                merged, prior_weights=self.causal_model.prior_weight_vector()
            ).to(device)
        else:
            self.model = CausalOptionActorCritic(
                merged, prior_weights=self.causal_model.prior_weight_vector()
            ).to(device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=float(merged["lr"])
        )
        self.ref_model = None
        self.opponent_pool = []
        self.league = LeaguePool()
        self.episodes_seen = 0
        self.total_steps = 0
        self.total_trivial_skipped = 0

    def save_checkpoint(self, path, metadata=None):
        """Save model weights + config + cached semantic card embeddings."""
        self.model.save_checkpoint(
            path, metadata=metadata, card_store=self.card_store
        )

    def load_checkpoint(self, path, load_optimizer=False, set_as_ref=True):
        """Load weights (+ cardStore for entity) from a saved ``.pt`` checkpoint."""
        _require_torch()
        payload = torch.load(path, map_location=self.device, weights_only=False)
        state_dict = payload.get("stateDict")
        if state_dict is None:
            raise ValueError("checkpoint %r missing 'stateDict'" % (path,))
        ckpt_cfg = payload.get("config") or {}
        ckpt_arch = payload.get("arch") or ckpt_cfg.get("arch") or self.config["arch"]
        if ckpt_arch != self.config["arch"]:
            raise ValueError(
                "checkpoint arch %r does not match trainer arch %r"
                % (ckpt_arch, self.config["arch"])
            )
        if ckpt_arch == "entity":
            from magic_cabt.rl.card_embeddings import CardEmbeddingStore
            from magic_cabt.rl.entity_encoder import EntityActorCritic

            inferred_cfg = _infer_entity_cfg_from_state_dict(ckpt_cfg, state_dict)
            try:
                self.model.load_state_dict(state_dict)
            except RuntimeError:
                merged_ckpt = dict(self.config)
                merged_ckpt.update(inferred_cfg)
                merged_ckpt["arch"] = "entity"
                self.model = EntityActorCritic(
                    merged_ckpt, prior_weights=self.causal_model.prior_weight_vector()
                ).to(self.device)
                self.model.load_state_dict(state_dict)
                for k in (
                    "hiddenDim", "attentionHeads", "transformerLayers",
                    "embeddingDim", "globalFeatureDim", "entityExtraDim",
                    "optionExtraDim", "pointerBinding",
                ):
                    if k in merged_ckpt:
                        self.config[k] = merged_ckpt[k]
                self.optimizer = torch.optim.Adam(
                    self.model.parameters(), lr=float(self.config["lr"])
                )
            cs_state = payload.get("cardStore")
            if isinstance(cs_state, dict):
                if self.card_store is None:
                    backend = cs_state.get("backend") or self.config.get("embeddingBackend") or "hash"
                    dim = int(cs_state.get("dimension") or self.config.get("embeddingDim") or 384)
                    try:
                        self.card_store = CardEmbeddingStore(backend=backend, dimension=dim)
                    except ImportError:
                        self.card_store = CardEmbeddingStore(backend="hash", dimension=dim)
                self.card_store.load_state(cs_state)
        else:
            try:
                self.model.load_state_dict(state_dict)
            except RuntimeError:
                merged_ckpt = dict(self.config)
                merged_ckpt.update(ckpt_cfg)
                merged_ckpt["arch"] = "mlp"
                self.model = CausalOptionActorCritic(
                    merged_ckpt, prior_weights=self.causal_model.prior_weight_vector()
                ).to(self.device)
                self.model.load_state_dict(state_dict)
                self.optimizer = torch.optim.Adam(
                    self.model.parameters(), lr=float(self.config["lr"])
                )
        self.model.to(self.device)
        if load_optimizer and payload.get("optimizerStateDict"):
            self.optimizer.load_state_dict(payload["optimizerStateDict"])
        if set_as_ref:
            self.ref_model = copy.deepcopy(self.model).to(self.device)
            self.ref_model.eval()
        self.snapshot_to_pool(label="snap_resume")
        return payload.get("metadata") or {}

    def _encode_observation(self, observation):
        return encode_obs(
            observation, self.causal_model, self.config, card_store=self.card_store
        )

    def _maybe_ingest_cards(self, bridge, deck0=None, deck1=None):
        if self.card_store is not None:
            self.card_store.ensure_decks_ingested(bridge, deck0, deck1)

    def current_shaping_scale(self):
        mode = self.config["causalMode"]
        if mode == "terminal":
            return 0.0
        base = float(self.config["shapingScale"])
        anneal = int(self.config.get("shapingAnnealEpisodes") or 0)
        if anneal <= 0:
            return base
        frac = max(0.0, 1.0 - float(self.episodes_seen) / float(anneal))
        return base * frac

    def current_kl_coef(self):
        """Return current KL penalty weight, linearly annealed if configured."""
        base = float(self.config.get("klCoef") or 0.0)
        if base <= 0.0:
            return 0.0
        anneal = int(self.config.get("klAnnealEpisodes") or 0)
        if anneal <= 0:
            return base
        raw_min = self.config.get("klMinCoef")
        min_kl = 0.002 if raw_min is None else float(raw_min)
        min_kl = min(base, max(0.0, min_kl))
        frac = min(1.0, max(0.0, float(self.episodes_seen) / float(anneal)))
        return base + (min_kl - base) * frac

    def current_lr(self):
        """Return current learning rate under cosine decay if totalEpisodes > 0."""
        base_lr = float(self.config["lr"])
        total_eps = int(self.config.get("totalEpisodes") or 0)
        if total_eps <= 0:
            return base_lr
        raw_min = self.config.get("lrMin")
        lr_min = 5e-5 if raw_min is None else float(raw_min)
        lr_min = min(base_lr, max(0.0, lr_min))
        progress = min(1.0, max(0.0, float(self.episodes_seen) / float(total_eps)))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return lr_min + (base_lr - lr_min) * cosine

    def _update_lr(self):
        """Apply current cosine-scheduled LR to all optimizer parameter groups."""
        lr = self.current_lr()
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        return lr

    def snapshot_to_pool(self, max_pool_size=6, label=None):
        snap = copy.deepcopy(self.model).to("cpu")
        snap.eval()
        self.opponent_pool.append(snap)
        if len(self.opponent_pool) > max_pool_size:
            self.opponent_pool.pop(0)
        snap_label = label if label is not None else ("snap_ep%d" % self.episodes_seen)
        self.league.add_snapshot(snap, label=snap_label)

    def _bc_collect_one_game(self, bridge, d0, d1, ep_seed, max_turns,
                             max_decisions, player_names):
        samples = []
        skip_trivial = bool(self.config.get("skipTrivial", True))
        h0 = make_agent("heuristic", seed=ep_seed * 2)
        h1 = make_agent("heuristic", seed=ep_seed * 2 + 1)
        response = bridge.game_start(
            d0, d1, player_names=list(player_names),
            seed=ep_seed, max_turns=max_turns,
        )
        self._maybe_ingest_cards(bridge, d0, d1)
        decisions = 0
        last_t, td = None, 0
        special_sig = {0: None, 1: None}
        tried_special = {0: set(), 1: set()}
        try:
            while not bridge.finished:
                obs = response["observation"]
                select = obs["select"]
                cur = obs.get("current") or {}
                t = cur.get("turnNumber")
                td = td + 1 if t == last_t else 1
                last_t = t
                if decisions >= max_decisions or td > 60:
                    try:
                        bridge.game_finish()
                    except Exception:
                        pass
                    break
                triv = trivial_prompt_selection(select) if skip_trivial else None
                if triv is not None:
                    response = bridge.game_select(triv)
                    decisions += 1
                    continue
                seat = resolve_acting_seat(obs, player_names)
                sig = (t, cur.get("step"), cur.get("battlefieldSize"))
                if sig != special_sig[seat]:
                    special_sig[seat] = sig
                    tried_special[seat] = set()
                if self.config.get("autoPayMana", True) and select.get("type") == "PAY_MANA":
                    sel_pay = auto_pay_mana_selection(
                        select, excluded_special=tried_special[seat]
                    )
                    opts = options_of(select)
                    if sel_pay and 0 <= sel_pay[0] < len(opts) and opts[sel_pay[0]].get("type") == "PROMPT_SPECIAL_MANA":
                        tried_special[seat].add(special_mana_key(opts[sel_pay[0]]))
                    response = bridge.game_select(sel_pay)
                    decisions += 1
                    continue
                sel = (h0 if seat == 0 else h1).select(obs)
                enc = self._encode_observation(obs)
                samples.append({"encoded": enc, "selection": sel})
                response = bridge.game_select(sel)
                decisions += 1
        except (CabtGameError, CabtProtocolError):
            try:
                bridge.game_finish()
            except Exception:
                pass
        return samples

    def _bc_train_samples(self, samples, epochs):
        if not samples:
            return {"samples": 0, "bcLoss": 0.0}
        upd_dev = self.update_device
        moved = str(upd_dev) != str(self.device)
        if moved:
            self.model.to(upd_dev)
        try:
            bc_lr = 1.5e-3 if self.config.get("arch") == "entity" else 3e-3
            bc_opt = torch.optim.Adam(self.model.parameters(), lr=bc_lr)
            self.model.train()
            last_loss = 0.0
            batch_size = 64
            indices = list(range(len(samples)))
            for _ in range(max(1, int(epochs))):
                self.rng.shuffle(indices)
                epoch_losses = []
                for start in range(0, len(indices), batch_size):
                    chunk = indices[start:start + batch_size]
                    packed = _pack_encoded_batch(
                        [samples[si]["encoded"] for si in chunk],
                        self.model, upd_dev,
                    )
                    _hs, _ho, logits, _sv, _fv, _g = _forward_packed(self.model, packed)
                    nll = []
                    for bi, si in enumerate(chunk):
                        s = samples[si]
                        lp, _ent = _eval_step_logits(
                            logits[bi], s["encoded"], s["selection"], upd_dev
                        )
                        nll.append(-lp)
                    loss = torch.stack(nll).mean()
                    bc_opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    bc_opt.step()
                    epoch_losses.append(float(loss.item()))
                last_loss = sum(epoch_losses) / float(max(1, len(epoch_losses)))
        finally:
            if moved:
                self.model.to(self.device)

        self.ref_model = copy.deepcopy(self.model).to(self.device)
        self.ref_model.eval()
        self.snapshot_to_pool(label="snap_bc")
        return {"samples": len(samples), "bcLoss": round(last_loss, 4)}

    def bc_warmup(self, bridge, deck_pairs, episodes=8, epochs=4,
                  max_turns=20, max_decisions=None, seed=5000,
                  player_names=DEFAULT_PLAYER_NAMES):
        """Fast supervised Behavior-Cloning warm-start from heuristic-vs-heuristic."""
        if max_decisions is None:
            max_decisions = max(800, int(max_turns or 20) * 80)
        samples = []
        for ep in range(episodes):
            d0, d1 = deck_pairs[ep % len(deck_pairs)]
            samples.extend(
                self._bc_collect_one_game(
                    bridge, d0, d1, seed + ep, max_turns, max_decisions, player_names
                )
            )
        return self._bc_train_samples(samples, epochs)

    def bc_warmup_parallel(self, pool, deck_pairs, episodes=8, epochs=4,
                           max_turns=20, max_decisions=None, seed=5000,
                           player_names=DEFAULT_PLAYER_NAMES):
        """Collect BC warmup heuristic games concurrently across ``pool``."""
        if max_decisions is None:
            max_decisions = max(800, int(max_turns or 20) * 80)
        jobs = []
        for ep in range(episodes):
            d0, d1 = deck_pairs[ep % len(deck_pairs)]
            ep_seed = seed + ep
            jobs.append(
                lambda br, _d0=d0, _d1=d1, _s=ep_seed: self._bc_collect_one_game(
                    br, _d0, _d1, _s, max_turns, max_decisions, player_names
                )
            )
        samples = []
        for chunk in pool.map_jobs(jobs):
            samples.extend(chunk)
        return self._bc_train_samples(samples, epochs)

    def _choose_opponent(self, opponent_mode, episode_index):
        if opponent_mode == "league":
            opp_id, snap_model = self.league.sample_opponent(self.rng)
            if opp_id == "self":
                return ("self", None)
            if opp_id == "heuristic":
                return ("heuristic", make_agent("heuristic", seed=self.seed + episode_index))
            if opp_id == "random":
                return ("random", make_agent("random", seed=self.seed + episode_index))
            if snap_model is not None:
                return (
                    opp_id,
                    RLAgent(snap_model, self.causal_model, card_store=self.card_store, deterministic=False),
                )
            return ("self", None)
        if opponent_mode == "selfplay":
            if self.opponent_pool and self.rng.random() < 0.4:
                snap = self.rng.choice(self.opponent_pool)
                return ("pool", RLAgent(snap, self.causal_model, card_store=self.card_store, deterministic=False))
            return ("self", None)
        if opponent_mode == "heuristic":
            return ("heuristic", make_agent("heuristic", seed=self.seed + episode_index))
        if opponent_mode == "random":
            return ("random", make_agent("random", seed=self.seed + episode_index))
        if opponent_mode == "mixed":
            roll = self.rng.random()
            if roll < 0.45:
                return ("heuristic", make_agent("heuristic", seed=self.seed + episode_index))
            if roll < 0.75:
                return ("self", None)
            if roll < 0.90 and self.opponent_pool:
                snap = self.rng.choice(self.opponent_pool)
                return ("pool", RLAgent(snap, self.causal_model, card_store=self.card_store, deterministic=False))
            return ("random", make_agent("random", seed=self.seed + episode_index))
        raise ValueError("unknown opponent_mode: %r" % (opponent_mode,))

    def collect_episode(self, bridge, deck0, deck1, opponent_mode="mixed",
                        max_turns=20, max_decisions=None,
                        max_turn_decisions=60, game_seed=None,
                        player_names=DEFAULT_PLAYER_NAMES,
                        rl_seat=None, opp_kind=None, opp_agent=None,
                        shaping_scale=None, update_counters=True):
        """Play one live XMage game, skipping forced trivial prompts."""
        if max_decisions is None:
            max_decisions = max(800, int(max_turns or 20) * 80)
        if opp_kind is None:
            opp_kind, opp_agent = self._choose_opponent(
                opponent_mode, self.episodes_seen
            )
        if rl_seat is None:
            rl_seat = self.episodes_seen % 2
        if shaping_scale is None:
            shaping_scale = self.current_shaping_scale()
        train_seats = {0, 1} if opp_kind == "self" else {rl_seat}
        skip_trivial = bool(self.config.get("skipTrivial", True))

        response = bridge.game_start(
            deck0, deck1,
            player_names=list(player_names),
            seed=game_seed,
            max_turns=max_turns,
        )
        self._maybe_ingest_cards(bridge, deck0, deck1)

        seat_steps = {0: [], 1: []}
        decisions = 0
        trivial_skipped = 0
        stalled = False
        stalled_seat = None
        fail_closed = False
        last_turn = None
        turn_decisions = 0
        cancel_sig = {0: None, 1: None}
        cancelled_sources = {0: set(), 1: set()}
        cancelled_labels = {0: set(), 1: set()}
        tried_special_mana = {0: set(), 1: set()}
        last_priority_action = {0: None, 1: None}
        self.model.eval()

        try:
            while not bridge.finished:
                observation = response["observation"]
                select = observation["select"]
                seat = resolve_acting_seat(observation, player_names)
                cur = observation.get("current") or {}
                cur_turn = cur.get("turnNumber")
                if cur_turn == last_turn:
                    turn_decisions += 1
                else:
                    last_turn = cur_turn
                    turn_decisions = 1

                sig = (cur_turn, cur.get("step"), cur.get("battlefieldSize"))
                if sig != cancel_sig[seat]:
                    cancel_sig[seat] = sig
                    cancelled_sources[seat] = set()
                    cancelled_labels[seat] = set()
                    tried_special_mana[seat] = set()
                    last_priority_action[seat] = None

                if decisions >= max_decisions or turn_decisions > max_turn_decisions:
                    stalled = True
                    stalled_seat = seat
                    try:
                        bridge.game_finish()
                    except Exception:
                        pass
                    break

                triv = trivial_prompt_selection(select) if skip_trivial else None
                if triv is not None:
                    trivial_skipped += 1
                    response = bridge.game_select(triv)
                    decisions += 1
                    continue

                if self.config.get("autoPayMana", True) and select.get("type") == "PAY_MANA":
                    trivial_skipped += 1
                    sel_pay = auto_pay_mana_selection(
                        select,
                        excluded_special=tried_special_mana[seat],
                        cancelled_sources=cancelled_sources[seat],
                    )
                    opts = options_of(select)
                    if sel_pay and 0 <= sel_pay[0] < len(opts):
                        chosen_pay = opts[sel_pay[0]]
                        if chosen_pay.get("type") == "PROMPT_SPECIAL_MANA":
                            tried_special_mana[seat].add(special_mana_key(chosen_pay))
                        elif chosen_pay.get("type") == "PROMPT_CANCEL_PAYMENT":
                            src = (chosen_pay.get("payload") or {}).get("sourceId")
                            if src:
                                cancelled_sources[seat].add(src)
                            if last_priority_action[seat] is not None:
                                lsrc, llbl = last_priority_action[seat]
                                if lsrc:
                                    cancelled_sources[seat].add(lsrc)
                                if llbl:
                                    cancelled_labels[seat].add(llbl)
                    response = bridge.game_select(sel_pay)
                    decisions += 1
                    continue

                if seat in train_seats:
                    encoded = self._encode_observation(observation)
                    with torch.no_grad():
                        out = self.model.act(
                            encoded, deterministic=False, device=self.device
                        )
                    selection = out["selection"]
                    options = options_of(select)
                    if select.get("type") == "PRIORITY" and (cancelled_sources[seat] or cancelled_labels[seat]) and selection:
                        idx = selection[0]
                        if 0 <= idx < len(options):
                            src = (options[idx].get("payload") or {}).get("sourceId")
                            lbl = str(options[idx].get("label") or "")
                            if (src and src in cancelled_sources[seat]) or (lbl and lbl in cancelled_labels[seat]):
                                for cand, opt in enumerate(options):
                                    csrc = (opt.get("payload") or {}).get("sourceId")
                                    clbl = str(opt.get("label") or "")
                                    if (not (csrc and csrc in cancelled_sources[seat])) and (not (clbl and clbl in cancelled_labels[seat])) and opt.get("type") == "PASS_PRIORITY":
                                        selection = [cand]
                                        break
                    if not is_legal_selection(selection, select):
                        selection = clamp_selection(selection, select)
                    if select.get("type") == "PRIORITY" and selection and 0 <= selection[0] < len(options):
                        copt = options[selection[0]]
                        if copt.get("type") in ("CAST_SPELL", "ACTIVATE_ABILITY"):
                            last_priority_action[seat] = (
                                (copt.get("payload") or {}).get("sourceId"),
                                str(copt.get("label") or ""),
                            )
                    chosen_types = [
                        str(options[i].get("type") or "")
                        for i in selection if 0 <= i < len(options)
                    ]
                    chosen_label = (
                        ", ".join(
                            str(options[i].get("label") or options[i].get("type"))
                            for i in selection if 0 <= i < len(options)
                        )
                        if selection else "NONE"
                    )
                    seat_steps[seat].append({
                        "step": decisions,
                        "turn": cur_turn,
                        "promptType": select.get("type"),
                        "actionType": chosen_types[0] if chosen_types else "NONE",
                        "chosenLabel": chosen_label,
                        "encoded": encoded,
                        "selection": selection,
                        "log_prob": out["log_prob"],
                        "value": out["value"],
                        "factor_values": out["factor_values"],
                        "factors": encoded["factors"],
                        "factor_vec": encoded["factor_vec"],
                    })
                else:
                    selection = opp_agent.select(observation)
                    if not is_legal_selection(selection, select):
                        selection = clamp_selection(selection, select)

                response = bridge.game_select(selection)
                decisions += 1
        except (CabtGameError, CabtProtocolError):
            fail_closed = True
            try:
                bridge.game_finish()
            except Exception:
                pass

        if fail_closed:
            if update_counters:
                self.episodes_seen += 1
            return {
                "steps": [],
                "decisions": decisions,
                "trivialSkipped": trivial_skipped,
                "winnerSeat": None,
                "rlSeat": rl_seat,
                "opponent": opp_kind,
                "outcome": "fail_closed",
                "shapingScale": shaping_scale,
            }

        result = bridge.result or {}
        winner = None if stalled else _winner_seat(result, player_names)
        gamma = float(self.config["gamma"])

        collected = []
        for seat in sorted(train_seats):
            steps = seat_steps[seat]
            if not steps:
                continue
            if stalled:
                term_r = -0.6 if seat == stalled_seat else 0.0
            elif winner is None:
                final_lb = float(steps[-1]["factors"].get("life_buffer", 0.0))
                term_r = -0.20 + 0.25 * final_lb
            elif winner == seat:
                term_r = 1.0
            else:
                term_r = -1.0

            n = len(steps)
            for i, step in enumerate(steps):
                is_last = (i == n - 1)
                next_factors = None if is_last else steps[i + 1]["factors"]
                pot_delta = self.causal_model.shaping_reward(
                    step["factors"], next_factors, gamma=gamma, terminal=is_last
                )
                step["potentialDelta"] = pot_delta
                step["factorDeltas"] = self.causal_model.factor_deltas(
                    step["factors"], next_factors
                )
                step["scmEpsilon"] = self.causal_model.scm_intervention_effect(
                    step["factors"],
                    step["actionType"],
                    after_factors=next_factors,
                    chosen_label=step["chosenLabel"],
                )
                step["reward"] = (term_r if is_last else 0.0) + shaping_scale * pot_delta
                step["done"] = is_last

            collected.extend(steps)

        rl_outcome = "draw"
        if winner is not None:
            if opp_kind == "self":
                rl_outcome = "seat%d" % winner
            else:
                rl_outcome = "win" if winner == rl_seat else "loss"

        if update_counters:
            self.episodes_seen += 1
            self.total_steps += len(collected)
            self.total_trivial_skipped += trivial_skipped
            if (
                opp_kind != "self"
                and rl_outcome in ("win", "loss", "draw")
                and opp_kind in self.league.opponents
            ):
                self.league.record_result(opp_kind, rl_outcome)

        return {
            "steps": collected,
            "decisions": decisions,
            "trivialSkipped": trivial_skipped,
            "winnerSeat": winner,
            "rlSeat": rl_seat,
            "opponent": opp_kind,
            "outcome": rl_outcome,
            "shapingScale": shaping_scale,
        }

    def collect_episodes_parallel(self, pool, matchups, opponent_mode="mixed",
                                  max_turns=20, max_decisions=None,
                                  max_turn_decisions=60, seeds=None,
                                  player_names=DEFAULT_PLAYER_NAMES):
        """Collect a batch of live XMage episodes concurrently across ``pool``."""
        self.model.eval()
        jobs = []
        base_ep = self.episodes_seen
        shaping_scale = self.current_shaping_scale()
        for idx, (d0, d1) in enumerate(matchups):
            ep_idx = base_ep + idx
            opp_kind, opp_agent = self._choose_opponent(opponent_mode, ep_idx)
            rl_seat = ep_idx % 2
            gseed = seeds[idx] if seeds is not None else None
            jobs.append(
                lambda br, _d0=d0, _d1=d1, _ok=opp_kind, _oa=opp_agent,
                _rs=rl_seat, _gs=gseed: self.collect_episode(
                    br, _d0, _d1,
                    opponent_mode=opponent_mode,
                    max_turns=max_turns,
                    max_decisions=max_decisions,
                    max_turn_decisions=max_turn_decisions,
                    game_seed=_gs,
                    player_names=player_names,
                    rl_seat=_rs,
                    opp_kind=_ok,
                    opp_agent=_oa,
                    shaping_scale=shaping_scale,
                    update_counters=False,
                )
            )
        with _parallel_inference_threads(pool.num_workers > 1):
            results = pool.map_jobs(jobs)
        for res in results:
            self.episodes_seen += 1
            self.total_steps += len(res["steps"])
            self.total_trivial_skipped += int(res["trivialSkipped"])
            opp_kind = res.get("opponent")
            outcome = res.get("outcome")
            if (
                opp_kind != "self"
                and outcome in ("win", "loss", "draw")
                and opp_kind in self.league.opponents
            ):
                self.league.record_result(opp_kind, outcome)
        return results

    def update(self, batch_steps):
        """Vectorized Masked PPO + Appendix E CGFA-PPO update."""
        if not batch_steps:
            return {"steps": 0}

        n = len(batch_steps)
        k = len(CAUSAL_FACTOR_NAMES)
        gamma = float(self.config["gamma"])
        gae_lambda = float(self.config["gaeLambda"])
        is_factored = self.config["causalMode"] == "causal_factored"
        cur_lr = self._update_lr()
        kl_coef = self.current_kl_coef()

        # 1. Scalar backward GAE (t = T-1 down to 0)
        rewards = [s["reward"] for s in batch_steps]
        values = [s["value"] for s in batch_steps]
        dones = [s["done"] for s in batch_steps]
        scalar_adv, scalar_ret, step_weights = compute_backward_gae(
            rewards, values, dones,
            gamma=gamma,
            gae_lambda=gae_lambda,
            endgame_weight=float(self.config.get("endgameWeight") or 0.0),
        )

        # 2. Per-factor backward GAE (Appendix E.2, Eq. 8-10)
        factor_rewards = [s["factorDeltas"] for s in batch_steps]
        factor_values = [s["factor_values"] for s in batch_steps]
        factor_adv, factor_ret = compute_per_factor_gae(
            factor_rewards, factor_values, dones,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

        # Diagnostic Pearson corr(A_k, epsilon_k) across all K factors
        scm_eps_list = [s["scmEpsilon"] for s in batch_steps]
        per_factor_corrs = {}
        for j, name in enumerate(CAUSAL_FACTOR_NAMES):
            ak = [factor_adv[t][j] for t in range(n)]
            ek = [scm_eps_list[t][j] for t in range(n)]
            per_factor_corrs[name] = round(pearson_corr(ak, ek), 4)
        mean_factor_corr = round(
            sum(per_factor_corrs.values()) / float(max(1, k)), 4
        )

        # Store raw advantage back on steps for post-game causal attribution.
        for step, adv in zip(batch_steps, scalar_adv):
            step["advantage"] = adv

        upd_dev = self.update_device
        moved = str(upd_dev) != str(self.device)
        if moved:
            self.model.to(upd_dev)
            _sync_optimizer_device(self.optimizer, upd_dev)
            if self.ref_model is not None:
                self.ref_model.to(upd_dev)

        try:
            scalar_adv_t = _normalize_tensor(
                torch.tensor(scalar_adv, dtype=torch.float32, device=upd_dev)
            )
            scalar_ret_t = torch.tensor(scalar_ret, dtype=torch.float32, device=upd_dev)
            weight_t = torch.tensor(step_weights, dtype=torch.float32, device=upd_dev)
            old_lp_t = torch.tensor(
                [s["log_prob"] for s in batch_steps],
                dtype=torch.float32, device=upd_dev,
            )
            factor_ret_t = torch.tensor(factor_ret, dtype=torch.float32, device=upd_dev)
            factor_adv_t = torch.tensor(factor_adv, dtype=torch.float32, device=upd_dev)
            if n > 1:
                f_std = factor_adv_t.std(dim=0, unbiased=False).clamp(min=1e-4)
                factor_adv_norm_t = (factor_adv_t - factor_adv_t.mean(dim=0)) / f_std
            else:
                factor_adv_norm_t = factor_adv_t
            scm_eps_t = torch.tensor(scm_eps_list, dtype=torch.float32, device=upd_dev)

            clip_eps = float(self.config["clipEps"])
            v_coef = float(self.config["valueCoef"])
            ent_coef = float(self.config["entropyCoef"])
            cf_coef = float(self.config["causalFactorCoef"])
            iv_coef = float(self.config["interventionCoef"])
            epochs = max(1, int(self.config["ppoEpochs"]))
            mini_bs = max(16, int(self.config.get("updateMiniBatchSize") or 256))

            ref_lp_t = None
            if kl_coef > 0.0 and self.ref_model is not None:
                with torch.no_grad():
                    ref_lps = []
                    for start in range(0, n, mini_bs):
                        sub = batch_steps[start:start + mini_bs]
                        packed_ref = _pack_encoded_batch(
                            [s["encoded"] for s in sub], self.ref_model, upd_dev
                        )
                        _, _, ref_logits, _, _, _ = _forward_packed(
                            self.ref_model, packed_ref
                        )
                        for i, step in enumerate(sub):
                            rlp, _ = _eval_step_logits(
                                ref_logits[i], step["encoded"], step["selection"], upd_dev
                            )
                            ref_lps.append(rlp)
                    ref_lp_t = torch.stack(ref_lps)

            self.model.train()
            last_metrics = {}
            indices = list(range(n))

            for _ in range(epochs):
                if n > mini_bs:
                    self.rng.shuffle(indices)
                for start in range(0, n, mini_bs):
                    chunk = indices[start:start + mini_bs]
                    idx_t = torch.tensor(chunk, dtype=torch.long, device=upd_dev)
                    packed = _pack_encoded_batch(
                        [batch_steps[si]["encoded"] for si in chunk],
                        self.model, upd_dev,
                    )
                    h_state, h_opt, logits, scalar_v, factor_v, gates = _forward_packed(
                        self.model, packed
                    )

                    log_probs = []
                    entropies = []
                    chosen_h = []
                    for bi, si in enumerate(chunk):
                        step = batch_steps[si]
                        lp, ent = _eval_step_logits(
                            logits[bi], step["encoded"], step["selection"], upd_dev
                        )
                        log_probs.append(lp)
                        entropies.append(ent)
                        sel = step["selection"]
                        if sel:
                            sel_t = torch.tensor(sel, dtype=torch.long, device=upd_dev)
                            chosen_h.append(h_opt[bi].index_select(0, sel_t).mean(dim=0))
                        elif step["encoded"]["mode"] == "optional_single":
                            chosen_h.append(h_opt[bi, step["encoded"]["option_count"]])
                        else:
                            chosen_h.append(torch.zeros_like(h_state[bi]))

                    new_lp_t = torch.stack(log_probs)
                    ent_t = torch.stack(entropies)
                    chosen_h_t = torch.stack(chosen_h)

                    mb_scalar_adv = scalar_adv_t.index_select(0, idx_t)
                    mb_scalar_ret = scalar_ret_t.index_select(0, idx_t)
                    mb_weight = weight_t.index_select(0, idx_t)
                    mb_old_lp = old_lp_t.index_select(0, idx_t)
                    mb_factor_ret = factor_ret_t.index_select(0, idx_t)
                    mb_factor_adv_norm = factor_adv_norm_t.index_select(0, idx_t)
                    mb_scm_eps = scm_eps_t.index_select(0, idx_t)

                    # Appendix E.3 Eq. 11: state-conditional residual advantage gate!
                    if is_factored:
                        w = self.model.factor_weights()  # [K]
                        factored_adv_blend = (mb_factor_adv_norm * w.unsqueeze(0)).sum(dim=-1)
                        eff_gates = 0.15 + 0.70 * gates
                        used_adv = (
                            (1.0 - eff_gates.detach()) * mb_scalar_adv
                            + eff_gates.detach() * factored_adv_blend.detach()
                        )
                        factor_v_scaled = self.model.factor_to_scalar(factor_v).squeeze(-1)
                        pred_v_blend = (
                            (1.0 - eff_gates) * scalar_v.detach()
                            + eff_gates * factor_v_scaled
                        )
                        gate_loss = (
                            F.mse_loss(pred_v_blend, mb_scalar_ret)
                            + 0.5 * F.mse_loss(factor_v_scaled, mb_scalar_ret)
                        )
                    else:
                        used_adv = mb_scalar_adv
                        gate_loss = torch.zeros((), device=upd_dev)

                    ratio = torch.exp(torch.clamp(new_lp_t - mb_old_lp, -10.0, 10.0))
                    surr1 = ratio * used_adv
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * used_adv
                    p_loss = -(mb_weight * torch.min(surr1, surr2)).mean()
                    v_loss = F.mse_loss(scalar_v, mb_scalar_ret)
                    ent_mean = ent_t.mean()

                    loss = p_loss + v_coef * v_loss - ent_coef * ent_mean
                    if ref_lp_t is not None:
                        mb_ref_lp = ref_lp_t.index_select(0, idx_t)
                        kl_pen = (new_lp_t - mb_ref_lp).pow(2).mean()
                        loss = loss + kl_coef * kl_pen
                    f_loss_val = 0.0
                    i_loss_val = 0.0

                    if is_factored:
                        f_loss = F.mse_loss(factor_v, mb_factor_ret)
                        pred_deltas = self.model.intervention_head(
                            torch.cat([h_state, chosen_h_t], dim=-1)
                        )
                        i_loss = _batch_pearson_loss(pred_deltas, mb_scm_eps)
                        loss = loss + cf_coef * (f_loss + 0.5 * gate_loss) + iv_coef * i_loss
                        f_loss_val = float(f_loss.item())
                        i_loss_val = float(i_loss.item())

                    self.optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), float(self.config["maxGradNorm"])
                    )
                    self.optimizer.step()

                    learned_w = {
                        CAUSAL_FACTOR_NAMES[j]: round(float(val), 4)
                        for j, val in enumerate(self.model.factor_weights().detach().cpu().tolist())
                    }
                    last_metrics = {
                        "steps": n,
                        "lr": round(float(cur_lr), 7),
                        "klCoef": round(float(kl_coef), 5),
                        "totalLoss": round(float(loss.item()), 5),
                        "policyLoss": round(float(p_loss.item()), 5),
                        "valueLoss": round(float(v_loss.item()), 5),
                        "entropy": round(float(ent_mean.item()), 5),
                        "causalFactorLoss": round(f_loss_val, 5),
                        "interventionLoss": round(i_loss_val, 5),
                        "meanGate": round(float(gates.mean().item()), 4),
                        "meanFactorCorr": mean_factor_corr,
                        "factorCorrs": per_factor_corrs,
                        "learnedFactorWeights": learned_w,
                    }
        finally:
            if moved:
                self.model.to(self.device)
                if self.ref_model is not None:
                    self.ref_model.to(self.device)

        return last_metrics

    def _eval_one_game(self, bridge, opponent_spec, d0, d1, rl_seat, game_seed,
                       max_turns, max_decisions, max_turn_decisions,
                       player_names):
        rl_agent = RLAgent(
            self.model, self.causal_model, card_store=self.card_store,
            deterministic=True, device=self.device,
        )
        opp = make_agent(opponent_spec, seed=game_seed)
        agents = (rl_agent, opp) if rl_seat == 0 else (opp, rl_agent)
        response = bridge.game_start(
            d0, d1,
            player_names=list(player_names),
            seed=game_seed,
            max_turns=max_turns,
        )
        self._maybe_ingest_cards(bridge, d0, d1)
        game_decisions = 0
        stalled_seat = None
        fail_closed = False
        last_turn = None
        turn_decisions = 0
        try:
            while not bridge.finished:
                obs = response["observation"]
                select = obs["select"]
                seat = resolve_acting_seat(obs, player_names)
                cur_turn = (obs.get("current") or {}).get("turnNumber")
                if cur_turn == last_turn:
                    turn_decisions += 1
                else:
                    last_turn = cur_turn
                    turn_decisions = 1
                if game_decisions >= max_decisions or turn_decisions > max_turn_decisions:
                    stalled_seat = seat
                    try:
                        bridge.game_finish()
                    except Exception:
                        pass
                    break
                triv = trivial_prompt_selection(select) if seat == rl_seat else None
                if triv is not None:
                    sel = triv
                else:
                    sel = agents[seat].select(obs)
                response = bridge.game_select(sel)
                game_decisions += 1
        except (CabtGameError, CabtProtocolError):
            fail_closed = True
            try:
                bridge.game_finish()
            except Exception:
                pass

        if fail_closed:
            return {"outcome": "draw", "stalled": False, "decisions": game_decisions}
        if stalled_seat is not None:
            return {
                "outcome": "loss" if stalled_seat == rl_seat else "draw",
                "stalled": True,
                "decisions": game_decisions,
            }
        winner = _winner_seat(bridge.result or {}, player_names)
        if winner is None:
            outcome = "draw"
        elif winner == rl_seat:
            outcome = "win"
        else:
            outcome = "loss"
        return {"outcome": outcome, "stalled": False, "decisions": game_decisions}

    def _aggregate_eval(self, opponent_spec, games, records):
        wins = sum(1 for r in records if r["outcome"] == "win")
        losses = sum(1 for r in records if r["outcome"] == "loss")
        draws = sum(1 for r in records if r["outcome"] == "draw")
        stalls = sum(1 for r in records if r["stalled"])
        total_decisions = sum(int(r["decisions"]) for r in records)
        score = (wins + 0.5 * draws) / float(max(1, games))
        return {
            "opponent": opponent_spec,
            "games": games,
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "stalls": stalls,
            "score": round(score, 4),
            "avgDecisions": round(total_decisions / float(max(1, games)), 1),
        }

    def evaluate_vs(self, bridge, opponent_spec, deck0, deck1, games=6,
                    seed=1000, max_turns=20, max_decisions=None,
                    max_turn_decisions=60, deck_pairs=None,
                    player_names=DEFAULT_PLAYER_NAMES):
        """Evaluate current policy deterministically (alternating seats)."""
        if max_decisions is None:
            max_decisions = max(800, int(max_turns or 20) * 80)
        self.model.eval()
        records = []
        for idx in range(games):
            rl_seat = idx % 2
            d0, d1 = deck_pairs[idx % len(deck_pairs)] if deck_pairs else (deck0, deck1)
            records.append(
                self._eval_one_game(
                    bridge, opponent_spec, d0, d1, rl_seat, seed + idx,
                    max_turns, max_decisions, max_turn_decisions, player_names,
                )
            )
        return self._aggregate_eval(opponent_spec, games, records)

    def evaluate_vs_parallel(self, pool, opponent_spec, deck0, deck1, games=6,
                             seed=1000, max_turns=20, max_decisions=None,
                             max_turn_decisions=60, deck_pairs=None,
                             player_names=DEFAULT_PLAYER_NAMES):
        """Evaluate current policy concurrently across ``pool``."""
        if max_decisions is None:
            max_decisions = max(800, int(max_turns or 20) * 80)
        self.model.eval()
        jobs = []
        for idx in range(games):
            rl_seat = idx % 2
            d0, d1 = deck_pairs[idx % len(deck_pairs)] if deck_pairs else (deck0, deck1)
            gseed = seed + idx
            jobs.append(
                lambda br, _d0=d0, _d1=d1, _rs=rl_seat, _gs=gseed: self._eval_one_game(
                    br, opponent_spec, _d0, _d1, _rs, _gs,
                    max_turns, max_decisions, max_turn_decisions, player_names,
                )
            )
        with _parallel_inference_threads(pool.num_workers > 1):
            records = pool.map_jobs(jobs)
        return self._aggregate_eval(opponent_spec, games, records)


def _normalize_tensor(t):
    if t.numel() > 1:
        std = t.std(unbiased=False)
        if std.item() > 1e-6:
            return (t - t.mean()) / (std + 1e-8)
    return t
