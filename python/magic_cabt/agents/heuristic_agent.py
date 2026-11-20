"""Deck-agnostic heuristic baseline agent for live XMage CABT play.

Plays functional Magic across arbitrary decks, including multicolor painlands
and convoke/modal spells: plays lands, casts spells, matches unpaid mana colors
cleanly (avoiding colorless-pool no-op loops on painlands), avoids pointless
floating mana, aims removal/burn at opponents and buffs at own creatures,
attacks, and blocks.
"""

from __future__ import annotations

import re

from .base import Agent, clamp_selection, options_of, select_block

__all__ = [
    "HeuristicAgent",
    "mana_option_matches_unpaid",
    "special_mana_key",
    "build_object_index",
]

_BUFF_SPELL_HINTS = (
    "monstrous rage", "giant growth", "pump", "role", "blessing",
    "might", "invigorate", "aura", "equipment", "equip", "wandering emperor",
)
_MANA_SYMBOL_RE = re.compile(r"\{([^}]+)\}")
_COLOR_WORD_RE = re.compile(r"\b(white|blue|black|red|green|colorless)\b", re.I)
_MANA_TYPE_TO_SYMBOL = {
    "WHITE": "W",
    "BLUE": "U",
    "BLACK": "B",
    "RED": "R",
    "GREEN": "G",
    "COLORLESS": "C",
}


def special_mana_key(option):
    """Stable key for detecting no-op / cancelled PROMPT_SPECIAL_MANA loops.

    Keyed by ``(unpaid, abilityId_or_objectId, label)`` so paying down a cost
    (changing ``unpaid`` from ``{4}{W}`` to ``{3}{W}``) allows subsequent
    Convoke/Delve payments, while returning to the exact same ``unpaid`` cost
    after a cancel/no-op immediately blocks re-selecting the same option.
    """
    payload = (option or {}).get("payload") or {}
    unpaid = str(payload.get("unpaid") or "")
    ident = str(payload.get("abilityId") or payload.get("objectId") or "")
    label = str((option or {}).get("label") or "")
    return (unpaid, ident, label)


def build_object_index(current):
    """Map every visible objectId/playerId in ``current`` to its public metadata.

    XMage's ``CabtTargetOptionFactory`` puts ``targetId`` (not ``controllerId``)
    in ``TARGET`` option payloads; resolving ``targetId`` against the visible
    battlefield/stack/players lets both heuristic and RL agents tell own vs
    opponent permanents and read creature power/toughness accurately.
    """
    index = {}
    if not isinstance(current, dict):
        return index
    for p in current.get("players") or []:
        if not isinstance(p, dict):
            continue
        pid = p.get("playerId")
        if pid:
            index[pid] = {
                "controllerId": pid,
                "ownerId": pid,
                "isPlayer": True,
                "life": p.get("life"),
                "power": 0,
                "toughness": 0,
                "cardTypes": ["PLAYER"],
                "zone": "PLAYER",
            }
        for card in p.get("hand") or []:
            if not isinstance(card, dict):
                continue
            ref = card.get("ref") if isinstance(card.get("ref"), dict) else {}
            oid = ref.get("objectId")
            if oid:
                index[oid] = {
                    "controllerId": pid,
                    "ownerId": pid,
                    "isPlayer": False,
                    "power": card.get("power") or 0,
                    "toughness": card.get("toughness") or 0,
                    "cardTypes": card.get("cardTypes") or [],
                    "zone": "HAND",
                }
    for zone_key in ("battlefield", "stack"):
        for obj in current.get(zone_key) or []:
            if not isinstance(obj, dict):
                continue
            ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
            oid = ref.get("objectId") or obj.get("objectId")
            if not oid:
                continue
            cid = obj.get("controllerId") or ref.get("controllerId") or obj.get("ownerId") or ref.get("ownerId")
            index[oid] = {
                "controllerId": cid,
                "ownerId": obj.get("ownerId") or ref.get("ownerId"),
                "isPlayer": False,
                "power": obj.get("power") or 0,
                "toughness": obj.get("toughness") or 0,
                "cardTypes": obj.get("cardTypes") or [],
                "zone": zone_key.upper(),
            }
    return index


def mana_option_matches_unpaid(option):
    """Return match tier for a PAY_MANA option against ``payload["unpaid"]``.

      +2 : directly produces/pays a required COLORED mana symbol ({W}/{U}/{B}/{R}/{G})
      +1 : pays generic ({1}..{9}/{X}) or explicit {C}
       0 : unknown / missing unpaid text
      -1 : cannot pay anything in unpaid (no-op)
    """
    opt_type = str((option or {}).get("type") or "")
    payload = (option or {}).get("payload") or {}
    unpaid = str(payload.get("unpaid") or "")
    symbols = [s.upper() for s in _MANA_SYMBOL_RE.findall(unpaid)]
    if not symbols:
        return 0
    has_generic = any(s.isdigit() or s == "X" for s in symbols)
    colored_needed = {s for s in symbols if s in ("W", "U", "B", "R", "G")}
    has_phyrexian = any("/P" in s or s == "P" for s in symbols)
    for s in symbols:
        if "/" in s:
            for part in s.split("/"):
                if part in ("W", "U", "B", "R", "G"):
                    colored_needed.add(part)
                elif part.isdigit():
                    has_generic = True
    needs_c = "C" in symbols

    if opt_type == "PROMPT_MANA_POOL":
        mtype = str(payload.get("manaType") or "").upper()
        sym = _MANA_TYPE_TO_SYMBOL.get(mtype)
        if sym is None:
            return 0
        if sym in colored_needed:
            return 2
        if sym == "C":
            return 1 if (has_generic or needs_c) else -1
        if has_generic:
            return 1
        return -1

    if opt_type == "PROMPT_MANA_SOURCE":
        rule_text = str(payload.get("abilityRule") or "") + " " + str((option or {}).get("label") or "")
        add_idx = rule_text.lower().find("add")
        search_text = rule_text[add_idx:] if add_idx >= 0 else rule_text
        produced = {s.upper() for s in _MANA_SYMBOL_RE.findall(search_text)}
        if not produced:
            return 1
        if produced & colored_needed:
            return 2
        if needs_c and "C" in produced:
            return 2
        if has_generic and (produced & {"W", "U", "B", "R", "G", "C"}):
            return 1
        return -1

    if opt_type == "PROMPT_SPECIAL_MANA":
        rule_text = str(payload.get("abilityRule") or "") + " " + str((option or {}).get("label") or "")
        lower_text = rule_text.lower()
        produced = set()
        mtype = str(payload.get("manaType") or "").upper()
        if mtype in _MANA_TYPE_TO_SYMBOL:
            produced.add(_MANA_TYPE_TO_SYMBOL[mtype])
        for s in _MANA_SYMBOL_RE.findall(rule_text):
            su = s.upper()
            if su in ("W", "U", "B", "R", "G", "C"):
                produced.add(su)
            elif "/" in su:
                for part in su.split("/"):
                    if part in ("W", "U", "B", "R", "G", "C"):
                        produced.add(part)
        for word in _COLOR_WORD_RE.findall(lower_text):
            sym = _MANA_TYPE_TO_SYMBOL.get(word.upper())
            if sym:
                produced.add(sym)

        is_phyrexian = (
            "phyrexian" in lower_text
            or "2 life" in lower_text
            or "pay life" in lower_text
        )
        is_convoke = "convoke" in lower_text
        is_generic_only = "delve" in lower_text or "improvise" in lower_text

        if is_phyrexian:
            if has_phyrexian or (produced & colored_needed):
                return 2
            return 1 if (has_generic or colored_needed) else -1
        if produced & colored_needed:
            return 2
        if needs_c and "C" in produced:
            return 2
        if is_convoke:
            return 1 if (has_generic or colored_needed) else -1
        if is_generic_only:
            return 1 if has_generic else -1
        if produced:
            return 1 if has_generic else -1
        return 1 if (has_generic or colored_needed or needs_c) else -1

    return 0


class HeuristicAgent(Agent):
    """Simple, general Magic heuristic policy over CABT legal options."""

    name = "heuristic"

    def __init__(self, seed=None, name=None):
        super(HeuristicAgent, self).__init__(name)
        self.seed = seed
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

    def score(self, observation):
        select = select_block(observation)
        options = options_of(select)
        prompt_type = str(select.get("type") or "")
        current = observation.get("current") if isinstance(observation, dict) else {}
        sig = self._state_sig(observation)
        if sig != self._cancel_state_key:
            self._cancel_state_key = sig
            self._cancelled_sources = set()
            self._cancelled_labels = set()
            self._tried_special_mana = set()
            self._last_priority_action = None
        scores = []
        for option in options:
            val = self._score_option(prompt_type, option, current, select)
            if prompt_type == "PRIORITY":
                src = (option.get("payload") or {}).get("sourceId")
                lbl = str(option.get("label") or "")
                if (src and src in self._cancelled_sources) or (lbl and lbl in self._cancelled_labels):
                    val = -100.0
            scores.append(val)
        return scores

    def select(self, observation):
        select = select_block(observation)
        options = options_of(select)
        if not options:
            return []
        prompt_type = str(select.get("type") or "")
        min_count = select.get("minCount")
        max_count = select.get("maxCount")
        min_count = 0 if not isinstance(min_count, int) else min_count
        if not isinstance(max_count, int) or max_count <= 0:
            max_count = len(options)

        scores = self.score(observation)
        ranked = sorted(
            range(len(options)),
            key=lambda idx: (-scores[idx], idx),
        )

        if prompt_type == "DECLARE_ATTACKERS":
            chosen = [idx for idx in ranked if scores[idx] > 0.0][:max_count]
            return clamp_selection(chosen, select)

        if prompt_type == "DECLARE_BLOCKERS":
            chosen = [idx for idx in ranked if scores[idx] > 0.0][:max_count]
            return clamp_selection(chosen, select)

        target_count = min_count if min_count > 0 else (
            1 if scores[ranked[0]] > 0.0 else 0
        )
        target_count = min(target_count, max_count)
        chosen = clamp_selection(ranked[:target_count], select)
        if prompt_type == "PRIORITY" and chosen:
            opt = options[chosen[0]]
            if opt.get("type") in ("CAST_SPELL", "ACTIVATE_ABILITY"):
                self._last_priority_action = (
                    (opt.get("payload") or {}).get("sourceId"),
                    str(opt.get("label") or ""),
                )
        if prompt_type == "PAY_MANA" and chosen:
            opt = options[chosen[0]]
            if opt.get("type") == "PROMPT_SPECIAL_MANA":
                self._tried_special_mana.add(special_mana_key(opt))
            elif opt.get("type") == "PROMPT_CANCEL_PAYMENT":
                src = (opt.get("payload") or {}).get("sourceId")
                if src:
                    self._cancelled_sources.add(src)
                if self._last_priority_action is not None:
                    lsrc, llbl = self._last_priority_action
                    if lsrc:
                        self._cancelled_sources.add(lsrc)
                    if llbl:
                        self._cancelled_labels.add(llbl)
        return chosen

    def _score_option(self, prompt_type, option, current, select):
        opt_type = str(option.get("type") or "")
        label = str(option.get("label") or "")
        lower = label.lower()

        if prompt_type == "MULLIGAN":
            if opt_type == "PROMPT_KEEP":
                return 2.0 if self._should_keep(current, select) else -1.0
            return 0.0

        if prompt_type == "PRIORITY":
            if opt_type == "PLAY_LAND":
                return 10.0
            if opt_type == "CAST_SPELL":
                if self._is_counter_spell(lower) and not self._opp_spell_on_stack(current, select):
                    return 0.2
                return 8.0
            if opt_type == "SPECIAL_ACTION":
                return 5.0
            if opt_type == "ACTIVATE_ABILITY":
                if "add {" in lower or "add one mana" in lower:
                    return -5.0
                return 3.0
            if opt_type == "PASS_PRIORITY":
                return 1.0
            return 0.0

        if prompt_type == "PAY_MANA":
            match = mana_option_matches_unpaid(option)
            rule = str((option.get("payload") or {}).get("abilityRule") or "").lower()
            pain = -0.5 if "damage to you" in rule else 0.0
            if opt_type == "PROMPT_MANA_POOL":
                if match >= 2:
                    return 30.0
                return 18.0 if match >= 0 else -20.0
            if opt_type == "PROMPT_MANA_SOURCE":
                payload = option.get("payload") or {}
                if payload.get("objectId") and payload.get("objectId") == payload.get("sourceId"):
                    return -18.0
                if match >= 2:
                    return 25.0 + pain
                if match == 1:
                    return 12.0 + pain
                if match == 0:
                    return 8.0 + pain
                return -15.0
            if opt_type == "PROMPT_SPECIAL_MANA":
                payload = option.get("payload") or {}
                src = payload.get("sourceId")
                if (
                    special_mana_key(option) in self._tried_special_mana
                    or (src and src in self._cancelled_sources)
                ):
                    return -25.0
                if match >= 2:
                    return 22.0
                if match >= 0:
                    return 18.0
                return -15.0
            if opt_type == "PROMPT_CANCEL_PAYMENT":
                return -5.0
            return 1.0

        if prompt_type == "DECLARE_ATTACKERS":
            return 2.0 if opt_type == "PROMPT_ATTACKER" else 0.0

        if prompt_type == "DECLARE_BLOCKERS":
            return 1.5 if opt_type == "PROMPT_BLOCKER" else 0.0

        if prompt_type == "YES_NO":
            return 1.0 if opt_type == "PROMPT_YES" else 0.0

        if prompt_type == "TARGET":
            acting_id = self._acting_player_id(current, select.get("playerIndex"))
            payload = option.get("payload") or {}
            target_id = payload.get("targetId")
            obj_meta = build_object_index(current).get(target_id) or {}
            controller_id = payload.get("controllerId") or obj_meta.get("controllerId")
            is_own = acting_id is not None and (
                target_id == acting_id or controller_id == acting_id
            )
            if self._top_stack_is_buff(current, acting_id):
                if is_own:
                    return 3.0 + 0.2 * float(obj_meta.get("power") or 0)
                return 0.1
            if not is_own:
                # Prefer removing bigger opponent creatures or hitting opponent directly.
                return 2.5 + 0.2 * float(obj_meta.get("power") or 0)
            return 0.1

        return 0.5

    def _is_counter_spell(self, lower):
        return any(k in lower for k in ("no more lies", "make disappear", "counterspell", "negate"))

    def _opp_spell_on_stack(self, current, select):
        acting_id = self._acting_player_id(current, select.get("playerIndex"))
        stack = (current or {}).get("stack") or []
        if not stack:
            return False
        top = stack[-1] if isinstance(stack[-1], dict) else {}
        cid = top.get("controllerId") or (top.get("ref") or {}).get("controllerId")
        return acting_id is not None and cid is not None and cid != acting_id

    def _top_stack_is_buff(self, current, acting_id):
        stack = (current or {}).get("stack") or []
        if not stack:
            return False
        top = stack[-1] if isinstance(stack[-1], dict) else {}
        cid = top.get("controllerId") or (top.get("ref") or {}).get("controllerId")
        if acting_id is not None and cid is not None and cid != acting_id:
            return False
        ref = top.get("ref") if isinstance(top.get("ref"), dict) else {}
        name = str(top.get("name") or ref.get("name") or "").lower()
        return any(h in name for h in _BUFF_SPELL_HINTS)

    def _should_keep(self, current, select):
        seat = select.get("playerIndex")
        players = (current or {}).get("players") or []
        acting = None
        for p in players:
            if isinstance(p, dict) and p.get("playerIndex") == seat:
                acting = p
                break
        if not acting:
            return True
        hand = acting.get("hand") or []
        hand_count = acting.get("handCount")
        if isinstance(hand_count, int) and hand_count <= 5:
            return True
        if not hand:
            return True
        lands = 0
        for card in hand:
            if not isinstance(card, dict):
                continue
            types = [str(t).upper() for t in (card.get("cardTypes") or [])]
            if "LAND" in types:
                lands += 1
        return 2 <= lands <= 5

    def _acting_player_id(self, current, seat):
        for p in (current or {}).get("players") or []:
            if isinstance(p, dict) and p.get("playerIndex") == seat:
                return p.get("playerId")
        return None
