"""Permutation-invariant Entity Set-Transformer + Cross-Attention Option Scorer (V2).

Replaces the flat bag-of-words state hash with structured per-object entity
rows backed by cached semantic card oracle-text embeddings:

  1. Each stack object, battlefield permanent, own hand card, opponent revealed
     hand card, graveyard card, and exiled card becomes an entity row:
     ``[card_oracle_embedding (D_emb), zone/stats/types/combat/keywords (30)]``.
  2. A Pre-Norm TransformerEncoder runs multi-head self-attention across all
     entities so cards attend to each other (combo pieces, combat math,
     graveyard recursion, stack interactions).
  3. Each legal option row ``[option_semantic_embedding (D_emb), flags (20)]``
     cross-attends over the encoded entities AND explicitly binds to its
     ``targetId`` and ``sourceId`` entity embeddings via pointer gather,
     fusing ``[q_opt, opt_ctx, target_ent, source_ent, state_exp]`` to score
     choices dynamically with zero fixed action slots.
  4. Remains 100% backward-compatible with legacy V1 checkpoints
     (``globalFeatureDim=32, entityExtraDim=15, pointerBinding=False``).
"""

from __future__ import annotations

import math
import os
import re

from magic_cabt.agents.base import options_of, select_block
from magic_cabt.agents.heuristic_agent import build_object_index
from magic_cabt.rl.card_embeddings import (
    CardEmbeddingStore,
    STATIC_KEYWORD_NAMES,
    parse_card_keywords,
)
from magic_cabt.rl.causal_reward import CAUSAL_FACTOR_NAMES, StrategicCausalModel

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

try:
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

__all__ = [
    "GLOBAL_FEATURE_DIM",
    "LEGACY_GLOBAL_FEATURE_DIM",
    "ENTITY_EXTRA_DIM",
    "LEGACY_ENTITY_EXTRA_DIM",
    "OPTION_EXTRA_DIM",
    "GameMemory",
    "EntityActorCritic",
    "encode_entity_decision",
]

GLOBAL_FEATURE_DIM = 40
LEGACY_GLOBAL_FEATURE_DIM = 32
ENTITY_EXTRA_DIM = 30
LEGACY_ENTITY_EXTRA_DIM = 15
OPTION_EXTRA_DIM = 20

# Indices within the 30-dim V2 entity extras that correspond to the 15-dim V1 extras.
_V2_TO_V1_ENTITY_EXTRA_IDX = (
    0, 1, 2, 3,          # own_bf, opp_bf, own_hand, stack
    8, 9, 10, 11, 12,    # is_own, is_tapped, power/10, toughness/10, mana_value/10
    13, 14, 15, 16, 17,  # CREATURE, LAND, ARTIFACT, ENCHANTMENT, PLANESWALKER
    18,                  # has_counters
)

_PROMPT_TYPES = (
    "PRIORITY",
    "TARGET",
    "DECLARE_ATTACKERS",
    "DECLARE_BLOCKERS",
    "MULLIGAN",
    "MODE",
    "YES_NO",
)

_CARD_PREFIX_RE = re.compile(
    r"^(?:Cast|Play|Target|Choose|Block\s+.+?\s+with|Attack\s+.+?\s+with)\s+(.+)$",
    re.I,
)

_REMOVAL_TEXT_RE = re.compile(
    r"\b(?:destroy target|exile target|deals?\s+\d+\s+damage\s+to\s+(?:any|target)"
    r"|gets?\s+-\d+/-\d+|sacrifice a creature|return target\b.+\bto (?:its|their) owner)",
    re.I,
)
_COUNTER_TEXT_RE = re.compile(r"\bcounter target\b", re.I)


def _require_torch():
    if torch is None:
        raise ImportError(
            "magic_cabt.rl.entity_encoder requires PyTorch; install with: pip install torch"
        )


def _safe_float(val, default=0.0):
    if isinstance(val, bool) or val is None:
        return float(default)
    try:
        return float(val)
    except (TypeError, ValueError):
        return float(default)


def _clamp01(val):
    return min(1.0, max(0.0, float(val)))


def _obj_id(obj):
    if not isinstance(obj, dict):
        return None
    ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
    oid = ref.get("objectId")
    if oid is None:
        oid = obj.get("objectId")
    if oid is None:
        oid = obj.get("id")
    return str(oid) if oid is not None and oid != "" else None


def _obj_name(obj, default="Card"):
    if not isinstance(obj, dict):
        return default
    ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
    return str(obj.get("name") or ref.get("name") or default)


def _obj_types(obj, meta=None):
    types = {str(t).upper() for t in (obj.get("cardTypes") or obj.get("types") or [])}
    if not types and meta and meta.get("types"):
        types = {str(t).upper() for t in meta["types"]}
    return types


def _obj_rules_text(obj, meta=None):
    parts = []
    for key in ("rulesText", "oracleText", "text", "abilityRule"):
        val = obj.get(key)
        if val:
            parts.append(str(val))
    for key in ("rules", "abilities"):
        val = obj.get(key)
        if isinstance(val, (list, tuple)):
            parts.extend(str(x) for x in val if x)
    if not parts and meta and meta.get("rulesText"):
        parts.append(str(meta["rulesText"]))
    return "\n".join(parts)


def _resolve_players(observation, acting_id=None):
    current = (observation or {}).get("current") or {}
    select = select_block(observation)
    seat = select.get("playerIndex")
    players = [p for p in (current.get("players") or []) if isinstance(p, dict)]
    own_p, opp_p = {}, {}
    for p in players:
        if seat is not None and p.get("playerIndex") == seat:
            own_p = p
        elif acting_id is not None and p.get("playerId") == acting_id and not own_p:
            own_p = p
        elif not opp_p:
            opp_p = p
    if not own_p and players:
        own_p = players[0]
        opp_p = players[1] if len(players) > 1 else {}
    elif own_p and not opp_p:
        for p in players:
            if p is not own_p:
                opp_p = p
                break
    return current, select, own_p, opp_p


def _classify_card_roles(obj, card_store=None):
    name = _obj_name(obj, "")
    meta = card_store.card_meta(name) if (card_store is not None and name) else {}
    types = _obj_types(obj, meta)
    rules = _obj_rules_text(obj, meta)
    is_creature = "CREATURE" in types
    is_land = "LAND" in types
    is_counter = bool(rules and _COUNTER_TEXT_RE.search(rules))
    is_removal = bool(rules and _REMOVAL_TEXT_RE.search(rules))
    return is_removal, is_counter, is_creature, is_land


class GameMemory(object):
    """Lightweight per-game tracker of opponent's seen spells and permanents."""

    def __init__(self, card_store=None):
        self.card_store = card_store
        self._seen_removal = set()
        self._seen_counters = set()
        self._seen_creatures = set()
        self._seen_lands = set()

    def reset(self):
        self._seen_removal.clear()
        self._seen_counters.clear()
        self._seen_creatures.clear()
        self._seen_lands.clear()

    def _record_opp_obj(self, obj, fallback_key, store):
        if not isinstance(obj, dict):
            return
        oid = _obj_id(obj) or fallback_key
        is_rem, is_cnt, is_cre, is_lnd = _classify_card_roles(obj, store)
        if is_rem:
            self._seen_removal.add(oid)
        if is_cnt:
            self._seen_counters.add(oid)
        if is_cre:
            self._seen_creatures.add(oid)
        if is_lnd:
            self._seen_lands.add(oid)

    def update(self, observation, acting_id=None, card_store=None):
        """Record any opponent-controlled or opponent-visible objects from ``observation``."""
        store = card_store if card_store is not None else self.card_store
        if acting_id is None:
            from magic_cabt.rl.ppo import _acting_player_id_from_obs
            acting_id = _acting_player_id_from_obs(observation)
        current, _select, _own_p, opp_p = _resolve_players(observation, acting_id)
        opp_id = opp_p.get("playerId")

        def _is_opp(obj):
            if not isinstance(obj, dict):
                return False
            ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
            cid = obj.get("controllerId") or ref.get("controllerId")
            oid = obj.get("ownerId") or ref.get("ownerId")
            pid = cid or oid
            if pid is None:
                return False
            if opp_id is not None and pid == opp_id:
                return True
            if acting_id is not None and pid != acting_id:
                return True
            return False

        for idx, obj in enumerate(current.get("stack") or []):
            if _is_opp(obj):
                self._record_opp_obj(obj, ("stack", _obj_name(obj), idx), store)
        for idx, obj in enumerate(current.get("battlefield") or []):
            if _is_opp(obj):
                self._record_opp_obj(obj, ("bf", _obj_name(obj), idx), store)
        for idx, card in enumerate(opp_p.get("graveyard") or []):
            self._record_opp_obj(card, ("opp_gy", _obj_name(card), idx), store)
        for idx, card in enumerate(opp_p.get("revealedHand") or []):
            self._record_opp_obj(card, ("opp_rev", _obj_name(card), idx), store)
        for idx, card in enumerate(current.get("exile") or []):
            if _is_opp(card):
                self._record_opp_obj(card, ("exile", _obj_name(card), idx), store)
        return self

    def summary_features(self):
        """Return 4 normalized ``[0, 1]`` floats for opponent seen-card history."""
        return [
            min(1.0, len(self._seen_removal) / 6.0),
            min(1.0, len(self._seen_counters) / 4.0),
            min(1.0, len(self._seen_creatures) / 10.0),
            min(1.0, len(self._seen_lands) / 10.0),
        ]


def _extract_option_card_name(option):
    payload = (option or {}).get("payload") or {}
    if isinstance(payload, dict):
        for key in ("targetName", "sourceName", "objectName", "cardName", "name"):
            val = payload.get(key)
            if val and isinstance(val, str):
                return val
    label = str((option or {}).get("label") or "").strip()
    if ":" in label:
        head = label.split(":", 1)[0].strip()
        if head and len(head) < 48:
            return head
    match = _CARD_PREFIX_RE.match(label)
    if match:
        return match.group(1).strip()
    return None


def _entity_keyword_flags(obj, meta):
    """Build the 9 key combat/ability flags from cached 12-keyword metadata or text."""
    kw = meta.get("keywords") if isinstance(meta, dict) else None
    if not isinstance(kw, (list, tuple)) or len(kw) != len(STATIC_KEYWORD_NAMES):
        kw = parse_card_keywords(_obj_rules_text(obj, meta))
    else:
        # Also merge any live granted abilities/rules directly attached to the object.
        live_parts = []
        for key in ("rules", "abilities"):
            val = obj.get(key) if isinstance(obj, dict) else None
            if isinstance(val, (list, tuple)):
                live_parts.extend(str(x) for x in val if x)
        if live_parts:
            live_kw = parse_card_keywords("\n".join(live_parts))
            kw = [1.0 if (a > 0.5 or b > 0.5) else 0.0 for a, b in zip(kw, live_kw)]
    return (
        1.0 if kw[0] > 0.5 else 0.0,                        # flying
        1.0 if (kw[1] > 0.5 or kw[2] > 0.5) else 0.0,       # first_or_double_strike
        1.0 if kw[3] > 0.5 else 0.0,                        # deathtouch
        1.0 if kw[4] > 0.5 else 0.0,                        # trample
        1.0 if kw[5] > 0.5 else 0.0,                        # lifelink
        1.0 if kw[6] > 0.5 else 0.0,                        # haste
        1.0 if kw[7] > 0.5 else 0.0,                        # vigilance
        1.0 if (kw[8] > 0.5 or kw[9] > 0.5) else 0.0,       # reach_or_flash
        1.0 if (kw[10] > 0.5 or kw[11] > 0.5) else 0.0,     # hexproof_ward_indestructible
    )


def _entity_extras_v1(card_store, obj, name, zone_idx, is_own, is_tapped,
                      power, toughness, mana_value, card_types, has_counters):
    meta = card_store.card_meta(name)
    types = {str(t).upper() for t in (card_types or [])}
    if not types and meta.get("types"):
        types = {str(t).upper() for t in meta["types"]}
    pw = _safe_float(power, meta.get("power") or 0.0) if power is not None else _safe_float(meta.get("power"), 0.0)
    tg = _safe_float(toughness, meta.get("toughness") or 0.0) if toughness is not None else _safe_float(meta.get("toughness"), 0.0)
    mv = _safe_float(mana_value, meta.get("manaValue") or 0.0) if mana_value is not None else _safe_float(meta.get("manaValue"), 0.0)
    return (
        1.0 if zone_idx == 0 else 0.0,
        1.0 if zone_idx == 1 else 0.0,
        1.0 if zone_idx == 2 else 0.0,
        1.0 if zone_idx == 3 else 0.0,
        1.0 if is_own else 0.0,
        1.0 if is_tapped else 0.0,
        min(1.0, max(-0.2, pw / 10.0)),
        min(1.0, max(-0.2, tg / 10.0)),
        min(1.0, max(0.0, mv / 10.0)),
        1.0 if "CREATURE" in types else 0.0,
        1.0 if "LAND" in types else 0.0,
        1.0 if "ARTIFACT" in types else 0.0,
        1.0 if "ENCHANTMENT" in types else 0.0,
        1.0 if "PLANESWALKER" in types else 0.0,
        1.0 if has_counters else 0.0,
    )


def _entity_extras_v2(card_store, obj, name, zone_idx, is_own, is_tapped,
                      power, toughness, mana_value, card_types, has_counters):
    meta = card_store.card_meta(name)
    types = {str(t).upper() for t in (card_types or [])}
    if not types and meta.get("types"):
        types = {str(t).upper() for t in meta["types"]}
    raw_subtypes = (obj.get("subtypes") or []) if isinstance(obj, dict) else []
    subtypes = {str(s).upper() for s in raw_subtypes}
    if not subtypes and meta.get("subtypes"):
        subtypes = {str(s).upper() for s in meta["subtypes"]}
    pw = _safe_float(power, meta.get("power") or 0.0) if power is not None else _safe_float(meta.get("power"), 0.0)
    tg = _safe_float(toughness, meta.get("toughness") or 0.0) if toughness is not None else _safe_float(meta.get("toughness"), 0.0)
    mv = _safe_float(mana_value, meta.get("manaValue") or 0.0) if mana_value is not None else _safe_float(meta.get("manaValue"), 0.0)

    ref = obj.get("ref") if (isinstance(obj, dict) and isinstance(obj.get("ref"), dict)) else {}
    attached_to = (obj.get("attachedTo") or ref.get("attachedTo")) if isinstance(obj, dict) else None
    is_attached_or_aura = bool(
        attached_to or "AURA" in subtypes or "EQUIPMENT" in subtypes
    )
    if isinstance(obj, dict):
        dmg = _safe_float(obj.get("damage"), 0.0)
        is_in_combat = bool(
            obj.get("attacking")
            or obj.get("isAttacking")
            or obj.get("blocking")
            or obj.get("isBlocking")
            or dmg > 0.0
        )
    else:
        is_in_combat = False

    kw_flags = _entity_keyword_flags(obj, meta)
    return (
        1.0 if zone_idx == 0 else 0.0,  # own_bf
        1.0 if zone_idx == 1 else 0.0,  # opp_bf
        1.0 if zone_idx == 2 else 0.0,  # own_hand
        1.0 if zone_idx == 3 else 0.0,  # stack
        1.0 if zone_idx == 4 else 0.0,  # own_gy
        1.0 if zone_idx == 5 else 0.0,  # opp_gy
        1.0 if zone_idx == 6 else 0.0,  # exile
        1.0 if zone_idx == 7 else 0.0,  # opp_revealed_hand
        1.0 if is_own else 0.0,
        1.0 if is_tapped else 0.0,
        min(1.0, max(-0.2, pw / 10.0)),
        min(1.0, max(-0.2, tg / 10.0)),
        min(1.0, max(0.0, mv / 10.0)),
        1.0 if "CREATURE" in types else 0.0,
        1.0 if "LAND" in types else 0.0,
        1.0 if "ARTIFACT" in types else 0.0,
        1.0 if "ENCHANTMENT" in types else 0.0,
        1.0 if "PLANESWALKER" in types else 0.0,
        1.0 if has_counters else 0.0,
        1.0 if is_attached_or_aura else 0.0,
        1.0 if is_in_combat else 0.0,
    ) + kw_flags


def _compute_history_features(observation, acting_id, own_p, opp_p,
                              card_store, game_memory):
    """Compute the 8 normalized ``[0, 1]`` turn-history / opponent-memory features."""
    # Observation-derived fallback values for all 8 features.
    opp_revealed = opp_p.get("revealedHand") or []
    own_gy = own_p.get("graveyard") or []
    opp_gy = opp_p.get("graveyard") or []

    own_gy_inst_sorc = 0
    own_gy_creatures = 0
    for card in own_gy:
        if not isinstance(card, dict):
            continue
        meta = card_store.card_meta(_obj_name(card, ""))
        types = _obj_types(card, meta)
        if "INSTANT" in types or "SORCERY" in types:
            own_gy_inst_sorc += 1
        if "CREATURE" in types:
            own_gy_creatures += 1

    opp_gy_count = len(opp_gy) if opp_gy else int(opp_p.get("graveyardCount") or 0)

    obs_opp_revealed_f = min(1.0, float(len(opp_revealed)) / 7.0)
    obs_own_gy_is_f = min(1.0, float(own_gy_inst_sorc) / 10.0)
    obs_own_gy_cre_f = min(1.0, float(own_gy_creatures) / 10.0)
    obs_opp_gy_tot_f = min(1.0, float(opp_gy_count) / 15.0)

    if isinstance(game_memory, GameMemory):
        m4 = game_memory.summary_features()
        return [
            _clamp01(m4[0]),
            _clamp01(m4[1]),
            _clamp01(m4[2]),
            _clamp01(m4[3]),
            obs_opp_revealed_f,
            obs_own_gy_is_f,
            obs_own_gy_cre_f,
            obs_opp_gy_tot_f,
        ]

    # Compute observation-only opponent seen stats if needed (game_memory is None or partial dict).
    need_obs_mem = not isinstance(game_memory, dict) or any(
        k not in game_memory
        for k in ("opp_seen_removal", "opp_seen_counters", "opp_seen_creatures", "opp_seen_lands")
    )
    if need_obs_mem:
        tmp_mem = GameMemory(card_store=card_store)
        tmp_mem.update(observation, acting_id=acting_id, card_store=card_store)
        obs_m4 = tmp_mem.summary_features()
    else:
        obs_m4 = (0.0, 0.0, 0.0, 0.0)

    if isinstance(game_memory, dict):
        return [
            _clamp01(game_memory["opp_seen_removal"]) if "opp_seen_removal" in game_memory else obs_m4[0],
            _clamp01(game_memory["opp_seen_counters"]) if "opp_seen_counters" in game_memory else obs_m4[1],
            _clamp01(game_memory["opp_seen_creatures"]) if "opp_seen_creatures" in game_memory else obs_m4[2],
            _clamp01(game_memory["opp_seen_lands"]) if "opp_seen_lands" in game_memory else obs_m4[3],
            _clamp01(game_memory["opp_revealed_count"]) if "opp_revealed_count" in game_memory else obs_opp_revealed_f,
            _clamp01(game_memory["own_gy_instants_sorceries"]) if "own_gy_instants_sorceries" in game_memory else obs_own_gy_is_f,
            _clamp01(game_memory["own_gy_creatures"]) if "own_gy_creatures" in game_memory else obs_own_gy_cre_f,
            _clamp01(game_memory["opp_gy_total"]) if "opp_gy_total" in game_memory else obs_opp_gy_tot_f,
        ]

    return [
        obs_m4[0],
        obs_m4[1],
        obs_m4[2],
        obs_m4[3],
        obs_opp_revealed_f,
        obs_own_gy_is_f,
        obs_own_gy_cre_f,
        obs_opp_gy_tot_f,
    ]


def _resolve_option_pointers(opt, obj_id_to_ent_idx):
    payload = (opt or {}).get("payload")
    if not isinstance(payload, dict) or not obj_id_to_ent_idx:
        return -1, -1
    target_idx = -1
    tid = payload.get("targetId")
    if tid is not None and tid != "":
        target_idx = obj_id_to_ent_idx.get(str(tid), -1)

    source_idx = -1
    for key in ("sourceId", "objectId", "attackerId", "blockerId"):
        sid = payload.get(key)
        if sid is not None and sid != "":
            found = obj_id_to_ent_idx.get(str(sid))
            if found is not None:
                source_idx = found
                break
    return target_idx, source_idx


def encode_entity_decision(observation, causal_model, card_store,
                           max_entities=64, game_memory=None,
                           legacy_v1=False):
    """Encode a live CABT observation into global, entity-set, option, and pointer arrays."""
    # Import helpers lazily to avoid circular imports with ppo.py.
    from magic_cabt.rl.ppo import (
        _CHOOSE_NONE_OPTION,
        _acting_player_id_from_obs,
        _option_type_flags,
        _prompt_mode,
        _rich_option_text,
    )

    select = select_block(observation)
    options = options_of(select)
    option_count = len(options)
    mode, min_count, max_count = _prompt_mode(select, option_count)

    factors = causal_model.extract(observation)
    fvec = [float(factors[name]) for name in CAUSAL_FACTOR_NAMES]

    acting_id = _acting_player_id_from_obs(observation)
    current, _select, own_p, opp_p = _resolve_players(observation, acting_id)

    phase = str(current.get("phase") or "").upper()
    stack = current.get("stack") or []
    prompt_type = str(select.get("type") or "").upper()

    global_list = [
        min(1.0, float(current.get("turnNumber") or 0) / 20.0),
        min(1.5, max(0.0, float(own_p.get("life") or 20) / 20.0)),
        min(1.5, max(0.0, float(opp_p.get("life") or 20) / 20.0)),
        min(1.0, float(own_p.get("handCount") or 0) / 10.0),
        min(1.0, float(opp_p.get("handCount") or 0) / 10.0),
        min(1.0, float(own_p.get("libraryCount") or 0) / 60.0),
        min(1.0, float(opp_p.get("libraryCount") or 0) / 60.0),
        min(1.0, float(own_p.get("graveyardCount") or 0) / 20.0),
        min(1.0, float(opp_p.get("graveyardCount") or 0) / 20.0),
        1.0 if (acting_id is not None and current.get("activePlayerId") == acting_id) else 0.0,
        1.0 if "MAIN" in phase else 0.0,
        1.0 if "COMBAT" in phase else 0.0,
        1.0 if ("MAIN" not in phase and "COMBAT" not in phase) else 0.0,
        min(1.0, float(len(stack)) / 6.0),
    ] + fvec + [
        1.0 if prompt_type == pt else 0.0 for pt in _PROMPT_TYPES
    ] + [
        1.0 if prompt_type not in _PROMPT_TYPES else 0.0,
        min(1.0, float(min_count) / 8.0),
        min(1.0, float(max_count) / 8.0),
        min(1.0, float(option_count) / 16.0),
        1.0 if min_count == 0 else 0.0,
    ]
    if not legacy_v1:
        global_list.extend(
            _compute_history_features(
                observation, acting_id, own_p, opp_p, card_store, game_memory
            )
        )

    # Collect entity specs in priority order, recording objectId -> entity index.
    # Each spec is (name, extras_tuple).
    extras_fn = _entity_extras_v1 if legacy_v1 else _entity_extras_v2
    extra_dim = LEGACY_ENTITY_EXTRA_DIM if legacy_v1 else ENTITY_EXTRA_DIM
    entity_specs = []
    obj_id_to_ent_idx = {}

    def _add_entity(obj, name, zone_idx, is_own, is_tapped, power, toughness,
                    mana_value, card_types, has_counters):
        row_idx = len(entity_specs)
        oid = _obj_id(obj)
        if oid is not None and oid not in obj_id_to_ent_idx:
            obj_id_to_ent_idx[oid] = row_idx
        entity_specs.append((
            name,
            extras_fn(
                card_store, obj, name, zone_idx, is_own, is_tapped,
                power, toughness, mana_value, card_types, has_counters,
            ),
        ))

    # 1. Stack objects first (highest tactical priority!)
    for obj in stack:
        if len(entity_specs) >= max_entities:
            break
        if not isinstance(obj, dict):
            continue
        ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
        name = _obj_name(obj, "StackObject")
        cid = obj.get("controllerId") or ref.get("controllerId")
        _add_entity(
            obj, name, 3,
            is_own=(acting_id is not None and cid == acting_id),
            is_tapped=False,
            power=obj.get("power"), toughness=obj.get("toughness"),
            mana_value=obj.get("manaValue"), card_types=obj.get("cardTypes"),
            has_counters=bool(obj.get("counters")),
        )

    # 2. Battlefield permanents (non-lands first so creatures/engines are never clipped)
    bf = current.get("battlefield") or []
    nonlands, lands = [], []
    for obj in bf:
        if not isinstance(obj, dict):
            continue
        types = [str(t).upper() for t in (obj.get("cardTypes") or [])]
        if "LAND" in types and "CREATURE" not in types:
            lands.append(obj)
        else:
            nonlands.append(obj)

    own_hand = [c for c in (own_p.get("hand") or []) if isinstance(c, dict)]
    hand_reserve = min(len(own_hand), 8) if max_entities > 8 else 0
    bf_limit = max(0, max_entities - hand_reserve)
    for obj in nonlands + lands:
        if len(entity_specs) >= bf_limit:
            break
        ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
        name = _obj_name(obj, "Permanent")
        cid = obj.get("controllerId") or ref.get("controllerId")
        is_own = acting_id is not None and cid == acting_id
        _add_entity(
            obj, name, 0 if is_own else 1,
            is_own=is_own,
            is_tapped=bool(obj.get("tapped")),
            power=obj.get("power"), toughness=obj.get("toughness"),
            mana_value=obj.get("manaValue"), card_types=obj.get("cardTypes"),
            has_counters=bool(obj.get("counters")),
        )

    # 3. Acting player's own visible hand (perspective-safe)
    for card in own_hand:
        if len(entity_specs) >= max_entities:
            break
        name = _obj_name(card, "Card")
        _add_entity(
            card, name, 2,
            is_own=True, is_tapped=False,
            power=card.get("power"), toughness=card.get("toughness"),
            mana_value=card.get("manaValue"), card_types=card.get("cardTypes"),
            has_counters=False,
        )

    if not legacy_v1:
        # 4. Opponent revealed hand (perspective-safe — only explicitly revealed cards!)
        for card in (opp_p.get("revealedHand") or []):
            if len(entity_specs) >= max_entities:
                break
            if not isinstance(card, dict):
                continue
            name = _obj_name(card, "Card")
            _add_entity(
                card, name, 7,
                is_own=False, is_tapped=False,
                power=card.get("power"), toughness=card.get("toughness"),
                mana_value=card.get("manaValue"), card_types=card.get("cardTypes"),
                has_counters=False,
            )

        # 5. Own graveyard (up to 8 most recent cards — Snapcaster/Delve/Persist!)
        own_gy = [c for c in (own_p.get("graveyard") or []) if isinstance(c, dict)]
        for card in list(reversed(own_gy))[:8]:
            if len(entity_specs) >= max_entities:
                break
            name = _obj_name(card, "Card")
            _add_entity(
                card, name, 4,
                is_own=True, is_tapped=False,
                power=card.get("power"), toughness=card.get("toughness"),
                mana_value=card.get("manaValue"), card_types=card.get("cardTypes"),
                has_counters=bool(card.get("counters")),
            )

        # 6. Opponent graveyard (up to 6 most recent cards)
        opp_gy = [c for c in (opp_p.get("graveyard") or []) if isinstance(c, dict)]
        for card in list(reversed(opp_gy))[:6]:
            if len(entity_specs) >= max_entities:
                break
            name = _obj_name(card, "Card")
            _add_entity(
                card, name, 5,
                is_own=False, is_tapped=False,
                power=card.get("power"), toughness=card.get("toughness"),
                mana_value=card.get("manaValue"), card_types=card.get("cardTypes"),
                has_counters=bool(card.get("counters")),
            )

        # 7. Exile (up to 4 cards)
        exile_cards = [c for c in (current.get("exile") or []) if isinstance(c, dict)]
        if not exile_cards:
            exile_cards = [
                c for c in (own_p.get("exile") or []) + (opp_p.get("exile") or [])
                if isinstance(c, dict)
            ]
        for card in list(reversed(exile_cards))[:4]:
            if len(entity_specs) >= max_entities:
                break
            ref = card.get("ref") if isinstance(card.get("ref"), dict) else {}
            cid = (
                card.get("ownerId")
                or ref.get("ownerId")
                or card.get("controllerId")
                or ref.get("controllerId")
            )
            name = _obj_name(card, "Card")
            _add_entity(
                card, name, 6,
                is_own=(acting_id is not None and cid == acting_id),
                is_tapped=False,
                power=card.get("power"), toughness=card.get("toughness"),
                mana_value=card.get("manaValue"), card_types=card.get("cardTypes"),
                has_counters=bool(card.get("counters")),
            )

    # Assemble entity_rows (contiguous float32 ndarray when numpy available)
    emb_dim = int(card_store.dimension)
    num_entities = max(1, len(entity_specs))
    if np is not None:
        entity_rows = np.zeros((num_entities, emb_dim + extra_dim), dtype=np.float32)
        for i, (name, extras) in enumerate(entity_specs):
            entity_rows[i, :emb_dim] = card_store.card_vector_np(name)
            entity_rows[i, emb_dim:] = extras
    else:
        if entity_specs:
            entity_rows = [
                card_store.card_vector(name) + list(extras)
                for name, extras in entity_specs
            ]
        else:
            entity_rows = [[0.0] * (emb_dim + extra_dim)]

    # Dynamic legal option rows + Option -> Entity pointer indices
    obj_index = build_object_index(current)
    target_indices = []
    source_indices = []
    option_specs = []  # (vec_or_np, flags)

    for opt in options:
        otype = str((opt or {}).get("type") or "")
        payload = (opt or {}).get("payload") or {}
        cname = _extract_option_card_name(opt)
        ability_rule = payload.get("abilityRule") if isinstance(payload, dict) else None
        if np is not None:
            if otype == "ACTIVATE_ABILITY" and ability_rule:
                ovec = card_store.text_vector_np(
                    "%s | %s" % (cname or otype, str(ability_rule))
                )
            elif cname and (
                cname in card_store._card_vectors_np or cname in card_store._card_vectors
            ):
                ovec = card_store.card_vector_np(cname)
            else:
                ovec = card_store.text_vector_np(_rich_option_text(opt))
        else:
            if otype == "ACTIVATE_ABILITY" and ability_rule:
                ovec = card_store.text_vector(
                    "%s | %s" % (cname or otype, str(ability_rule))
                )
            elif cname and cname in card_store._card_vectors:
                ovec = card_store.card_vector(cname)
            else:
                ovec = card_store.text_vector(_rich_option_text(opt))
        option_specs.append((ovec, _option_type_flags(opt, acting_id, obj_index)))
        t_idx, s_idx = _resolve_option_pointers(opt, obj_id_to_ent_idx)
        target_indices.append(t_idx)
        source_indices.append(s_idx)

    if mode == "optional_single":
        ovec = (
            card_store.text_vector_np("choose none pass optional prompt")
            if np is not None
            else card_store.text_vector("choose none pass optional prompt")
        )
        option_specs.append(
            (ovec, _option_type_flags(_CHOOSE_NONE_OPTION, acting_id, obj_index))
        )
        target_indices.append(-1)
        source_indices.append(-1)

    if not option_specs:
        target_indices.append(-1)
        source_indices.append(-1)

    num_options = max(1, len(option_specs))
    if np is not None:
        option_rows = np.zeros((num_options, emb_dim + OPTION_EXTRA_DIM), dtype=np.float32)
        for j, (ovec, flags) in enumerate(option_specs):
            option_rows[j, :emb_dim] = ovec
            option_rows[j, emb_dim:] = flags
        global_vec = np.asarray(global_list, dtype=np.float32)
    else:
        if option_specs:
            option_rows = [ovec + flags for ovec, flags in option_specs]
        else:
            option_rows = [[0.0] * (emb_dim + OPTION_EXTRA_DIM)]
        global_vec = global_list

    return {
        "arch": "entity",
        "global_vec": global_vec,
        "entity_rows": entity_rows,
        "option_vecs": option_rows,
        "target_entity_idx": target_indices,
        "source_entity_idx": source_indices,
        "factors": factors,
        "factor_vec": fvec,
        "mode": mode,
        "min_count": min_count,
        "max_count": max_count,
        "option_count": option_count,
        "select": select,
    }


def _infer_checkpoint_config(cfg, state_dict):
    """Detect V1 vs V2 entity architecture dims directly from checkpoint weights."""
    merged = dict(cfg or {})
    if not isinstance(state_dict, dict):
        return merged
    if "globalFeatureDim" not in merged and "global_proj.0.weight" in state_dict:
        merged["globalFeatureDim"] = int(state_dict["global_proj.0.weight"].shape[1])
    if "entityExtraDim" not in merged and "entity_feat_proj.0.weight" in state_dict:
        merged["entityExtraDim"] = int(state_dict["entity_feat_proj.0.weight"].shape[1])
    if "pointerBinding" not in merged and "option_combine.0.weight" in state_dict:
        comb_w = state_dict["option_combine.0.weight"]
        hidden = int(comb_w.shape[0])
        in_dim = int(comb_w.shape[1])
        merged["pointerBinding"] = (in_dim == hidden * 5)
    return merged


def _to_float_tensor(arr, device):
    if np is not None and isinstance(arr, np.ndarray):
        t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if str(device) != "cpu":
            t = t.to(device)
        return t
    return torch.tensor(arr, dtype=torch.float32, device=device)


def _gather_entity_pointer(e_enc, idx, num_options):
    """Gather entity embeddings ``e_enc[b, idx[b, m], :]`` zeroed where ``idx < 0``."""
    bsz, num_ent, hidden = e_enc.shape
    if idx is None:
        return torch.zeros((bsz, num_options, hidden), dtype=e_enc.dtype, device=e_enc.device)
    if idx.dim() == 1:
        idx = idx.unsqueeze(0)
    if idx.shape[1] < num_options:
        pad = torch.full(
            (idx.shape[0], num_options - idx.shape[1]),
            -1,
            dtype=idx.dtype,
            device=idx.device,
        )
        idx = torch.cat([idx, pad], dim=1)
    elif idx.shape[1] > num_options:
        idx = idx[:, :num_options]
    valid = (idx >= 0) & (idx < num_ent)
    safe_idx = idx.clamp(min=0, max=max(0, num_ent - 1)).to(torch.long)
    gather_idx = safe_idx.unsqueeze(-1).expand(-1, -1, hidden)
    gathered = torch.gather(e_enc, 1, gather_idx)
    return gathered * valid.unsqueeze(-1).to(e_enc.dtype)


class EntityActorCritic(nn.Module if nn is not None else object):
    """Set-Transformer entity encoder + cross-attention + pointer-binding CGFA-PPO."""

    def __init__(self, config=None, prior_weights=None):
        _require_torch()
        super(EntityActorCritic, self).__init__()
        from magic_cabt.rl.ppo import DEFAULT_PPO_CONFIG

        merged = dict(DEFAULT_PPO_CONFIG)
        if config:
            merged.update(config)
        merged["arch"] = "entity"

        self.emb_dim = int(merged.get("embeddingDim") or 384)
        self.global_dim = int(merged.get("globalFeatureDim") or GLOBAL_FEATURE_DIM)
        self.entity_extra_dim = int(merged.get("entityExtraDim") or ENTITY_EXTRA_DIM)
        self.pointer_binding = bool(merged.get("pointerBinding", True))

        merged["globalFeatureDim"] = self.global_dim
        merged["entityExtraDim"] = self.entity_extra_dim
        merged["pointerBinding"] = self.pointer_binding
        self.config = merged

        self.entity_in_dim = self.emb_dim + self.entity_extra_dim
        self.option_in_dim = self.emb_dim + OPTION_EXTRA_DIM
        self.num_factors = len(CAUSAL_FACTOR_NAMES)

        hidden = int(merged.get("hiddenDim") or 128)
        nhead = int(merged.get("attentionHeads") or 4)
        if hidden % nhead != 0:
            nhead = 4 if hidden % 4 == 0 else 2
        num_layers = max(1, int(merged.get("transformerLayers") or 2))

        half = hidden // 2
        self.hidden_dim = hidden
        self.half_dim = half

        self.global_proj = nn.Sequential(
            nn.Linear(self.global_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        # Dual-stream projections: give 50% dedicated capacity to structural
        # game/option features so the 384-dim semantic text vector never drowns
        # out action type, zone, controller, or combat stats!
        self.entity_emb_proj = nn.Sequential(
            nn.Linear(self.emb_dim, half),
            nn.LayerNorm(half),
            nn.GELU(),
        )
        self.entity_feat_proj = nn.Sequential(
            nn.Linear(self.entity_extra_dim, hidden - half),
            nn.LayerNorm(hidden - half),
            nn.GELU(),
        )
        self.entity_fuse = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=nhead,
            dim_feedforward=hidden * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.entity_transformer = nn.TransformerEncoder(
            enc_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.pool_attn = nn.MultiheadAttention(
            embed_dim=hidden, num_heads=nhead, dropout=0.0, batch_first=True
        )
        self.state_norm = nn.LayerNorm(hidden)

        # Cross-attention dynamic option scorer (dual-stream + concat/pointer fusion)
        self.option_emb_proj = nn.Sequential(
            nn.Linear(self.emb_dim, half),
            nn.LayerNorm(half),
            nn.GELU(),
        )
        self.option_feat_proj = nn.Sequential(
            nn.Linear(OPTION_EXTRA_DIM, hidden - half),
            nn.LayerNorm(hidden - half),
            nn.GELU(),
        )
        self.option_fuse = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.option_cross_attn = nn.MultiheadAttention(
            embed_dim=hidden, num_heads=nhead, dropout=0.0, batch_first=True
        )
        combine_mult = 5 if self.pointer_binding else 3
        self.option_combine = nn.Sequential(
            nn.Linear(hidden * combine_mult, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
        )
        self.actor_mlp = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )

        # CGFA-PPO Critic heads (identical interface to CausalOptionActorCritic)
        self.scalar_value_head = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.Tanh(),
            nn.Linear(hidden // 2, 1),
        )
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

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        """Adapt V1/V2 projection heads automatically if loading a legacy checkpoint."""
        if isinstance(state_dict, dict):
            device = self.global_proj[0].weight.device
            dtype = self.global_proj[0].weight.dtype
            if "global_proj.0.weight" in state_dict:
                g_in = int(state_dict["global_proj.0.weight"].shape[1])
                if g_in != self.global_dim:
                    self.global_dim = g_in
                    self.config["globalFeatureDim"] = g_in
                    self.global_proj = nn.Sequential(
                        nn.Linear(self.global_dim, self.hidden_dim),
                        nn.LayerNorm(self.hidden_dim),
                        nn.GELU(),
                    ).to(device=device, dtype=dtype)
            if "entity_feat_proj.0.weight" in state_dict:
                e_in = int(state_dict["entity_feat_proj.0.weight"].shape[1])
                if e_in != self.entity_extra_dim:
                    self.entity_extra_dim = e_in
                    self.entity_in_dim = self.emb_dim + self.entity_extra_dim
                    self.config["entityExtraDim"] = e_in
                    self.entity_feat_proj = nn.Sequential(
                        nn.Linear(self.entity_extra_dim, self.hidden_dim - self.half_dim),
                        nn.LayerNorm(self.hidden_dim - self.half_dim),
                        nn.GELU(),
                    ).to(device=device, dtype=dtype)
            if "option_combine.0.weight" in state_dict:
                c_in = int(state_dict["option_combine.0.weight"].shape[1])
                expected = self.hidden_dim * (5 if self.pointer_binding else 3)
                if c_in != expected and c_in in (self.hidden_dim * 3, self.hidden_dim * 5):
                    self.pointer_binding = (c_in == self.hidden_dim * 5)
                    self.config["pointerBinding"] = self.pointer_binding
                    self.option_combine = nn.Sequential(
                        nn.Linear(c_in, self.hidden_dim),
                        nn.LayerNorm(self.hidden_dim),
                        nn.GELU(),
                    ).to(device=device, dtype=dtype)
        return super(EntityActorCritic, self).load_state_dict(
            state_dict, strict=strict, **kwargs
        )

    def factor_weights(self):
        return torch.softmax(self.factor_weight_logits, dim=0)

    def forward_entity_batch(self, globals_t, entities_t, entity_pad_mask,
                             options_t, target_idx=None, source_idx=None):
        """Batched forward:
          globals_t       : [B, D_g]
          entities_t      : [B, E, D_e]
          entity_pad_mask : [B, E] bool (True where padded!)
          options_t       : [B, M, D_o]
          target_idx      : optional [B, M] long (-1 where no entity target)
          source_idx      : optional [B, M] long (-1 where no entity source)
        """
        # Seamless V1/V2 feature dimension adaptation
        if globals_t.shape[-1] > self.global_dim:
            globals_t = globals_t[..., :self.global_dim]
        elif globals_t.shape[-1] < self.global_dim:
            pad_g = torch.zeros(
                globals_t.shape[:-1] + (self.global_dim - globals_t.shape[-1],),
                dtype=globals_t.dtype,
                device=globals_t.device,
            )
            globals_t = torch.cat([globals_t, pad_g], dim=-1)

        e_emb_in = entities_t[..., :self.emb_dim]
        e_flt_in = entities_t[..., self.emb_dim:]
        if (
            e_flt_in.shape[-1] == ENTITY_EXTRA_DIM
            and self.entity_extra_dim == LEGACY_ENTITY_EXTRA_DIM
        ):
            e_flt_in = e_flt_in[..., _V2_TO_V1_ENTITY_EXTRA_IDX]
        elif e_flt_in.shape[-1] > self.entity_extra_dim:
            e_flt_in = e_flt_in[..., :self.entity_extra_dim]
        elif e_flt_in.shape[-1] < self.entity_extra_dim:
            pad_e = torch.zeros(
                e_flt_in.shape[:-1] + (self.entity_extra_dim - e_flt_in.shape[-1],),
                dtype=e_flt_in.dtype,
                device=e_flt_in.device,
            )
            e_flt_in = torch.cat([e_flt_in, pad_e], dim=-1)

        g_h = self.global_proj(globals_t)                    # [B, H]
        e_emb = self.entity_emb_proj(e_emb_in)
        e_flt = self.entity_feat_proj(e_flt_in)
        e_h = self.entity_fuse(torch.cat([e_emb, e_flt], dim=-1))  # [B, E, H]
        e_enc = self.entity_transformer(
            e_h, src_key_padding_mask=entity_pad_mask
        )                                                    # [B, E, H]
        pooled, _ = self.pool_attn(
            g_h.unsqueeze(1), e_enc, e_enc,
            key_padding_mask=entity_pad_mask,
            need_weights=False,
        )
        h_state = self.state_norm(g_h + pooled.squeeze(1))   # [B, H]

        o_emb = self.option_emb_proj(options_t[..., :self.emb_dim])
        o_flt = self.option_feat_proj(options_t[..., self.emb_dim:])
        q_opt = self.option_fuse(torch.cat([o_emb, o_flt], dim=-1))  # [B, M, H]
        opt_ctx, _ = self.option_cross_attn(
            q_opt, e_enc, e_enc,
            key_padding_mask=entity_pad_mask,
            need_weights=False,
        )
        num_opts = q_opt.shape[1]
        state_exp = h_state.unsqueeze(1).expand(-1, num_opts, -1)
        if self.pointer_binding:
            target_ent = _gather_entity_pointer(e_enc, target_idx, num_opts)
            source_ent = _gather_entity_pointer(e_enc, source_idx, num_opts)
            h_opt = self.option_combine(
                torch.cat([q_opt, opt_ctx, target_ent, source_ent, state_exp], dim=-1)
            )
        else:
            h_opt = self.option_combine(
                torch.cat([q_opt, opt_ctx, state_exp], dim=-1)
            )
        logits = self.actor_mlp(h_opt).squeeze(-1)           # [B, M]

        scalar_v = self.scalar_value_head(h_state).squeeze(-1)
        factor_v = self.factor_value_head(h_state)
        gates = torch.sigmoid(self.value_gate(h_state)).squeeze(-1)
        return h_state, h_opt, logits, scalar_v, factor_v, gates

    def _prepare_single_inputs(self, encoded, device):
        g_t = _to_float_tensor(encoded["global_vec"], device).unsqueeze(0)
        e_t = _to_float_tensor(encoded["entity_rows"], device).unsqueeze(0)
        e_mask = torch.zeros((1, e_t.shape[1]), dtype=torch.bool, device=device)
        o_t = _to_float_tensor(encoded["option_vecs"], device).unsqueeze(0)
        t_raw = encoded.get("target_entity_idx")
        s_raw = encoded.get("source_entity_idx")
        t_idx = (
            torch.tensor([t_raw], dtype=torch.long, device=device)
            if t_raw is not None else None
        )
        s_idx = (
            torch.tensor([s_raw], dtype=torch.long, device=device)
            if s_raw is not None else None
        )
        return g_t, e_t, e_mask, o_t, t_idx, s_idx

    def act(self, encoded, deterministic=False, device="cpu"):
        from magic_cabt.rl.ppo import _sample_without_replacement

        g_t, e_t, e_mask, o_t, t_idx, s_idx = self._prepare_single_inputs(encoded, device)

        _hs, _ho, logits_b, scalar_v_b, factor_v_b, gate_b = self.forward_entity_batch(
            g_t, e_t, e_mask, o_t, target_idx=t_idx, source_idx=s_idx
        )
        logits = logits_b[0]
        scalar_v = scalar_v_b[0]
        factor_v = factor_v_b[0]
        gate = gate_b[0]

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

    def score_options(self, encoded, device="cpu"):
        g_t, e_t, e_mask, o_t, t_idx, s_idx = self._prepare_single_inputs(encoded, device)
        _, _, logits_b, _, _, _ = self.forward_entity_batch(
            g_t, e_t, e_mask, o_t, target_idx=t_idx, source_idx=s_idx
        )
        return [float(x) for x in logits_b[0, :encoded["option_count"]].cpu().tolist()]

    def save_checkpoint(self, path, metadata=None, card_store=None):
        _require_torch()
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(
            {
                "kind": (
                    "magic_cabt_entity_cgfa_ppo_v2"
                    if self.pointer_binding
                    else "magic_cabt_entity_cgfa_ppo_v1"
                ),
                "arch": "entity",
                "config": self.config,
                "stateDict": self.state_dict(),
                "cardStore": card_store.export_state() if card_store is not None else None,
                "metadata": metadata or {},
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path, map_location="cpu"):
        _require_torch()
        payload = torch.load(path, map_location=map_location, weights_only=False)
        state_dict = payload["stateDict"]
        cfg = _infer_checkpoint_config(payload.get("config") or {}, state_dict)
        model = cls(cfg)
        model.load_state_dict(state_dict)
        model.eval()
        return model, payload
