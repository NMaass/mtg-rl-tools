"""Curated Easy-to-Hard MTG Tactical Situation Suite & Evaluator.

Provides 20 high-signal, non-random, 100% perspective-safe XMage CABT
decision situations spanning four difficulty tiers (``easy``, ``medium``,
``hard``, ``expert`` — 5 situations each), plus an evaluator, custom
JSON/JSONL loader, Markdown report formatter, and CLI.

Every situation matches the exact live XMage CABT observation schema
(``current``, ``select``, ``cardData`` in ``all_card_data`` format) so
``HeuristicAgent``, ``RandomAgent``, MLP ``RLAgent``, and ``EntityActorCritic``
``RLAgent`` (with ``CardEmbeddingStore`` oracle-text ingestion) can all be
evaluated side-by-side.

CLI usage::

    python -m magic_cabt.rl.situations \\
        --agents heuristic,rl:path/to/best.pt \\
        --out-md report.md \\
        --out-json results.json
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import sys

from magic_cabt.agents import (
    is_legal_selection,
    make_agent,
    options_of,
    select_block,
)
from magic_cabt.rl.ppo import is_trivial_prompt

__all__ = [
    "DIFFICULTY_TIERS",
    "builtin_situations",
    "load_custom_situations",
    "validate_situation",
    "validate_situations",
    "summarize_board",
    "evaluate_agent_on_situations",
    "format_markdown_report",
    "main",
]

DIFFICULTY_TIERS = ("easy", "medium", "hard", "expert")

_FORBIDDEN_OBS_KEYS = frozenset((
    "oracleLabels",
    "privateState",
    "hiddenHand",
    "opponentHand",
    "opponentLibrary",
))

_FORBIDDEN_OPP_PLAYER_KEYS = frozenset((
    "hand",
    "library",
    "libraryCards",
    "hiddenHand",
))


# ---------------------------------------------------------------------------
# Canonical XMage all_card_data catalog for every card in the 20 situations
# ---------------------------------------------------------------------------

def _card_entry(name, mana_cost, mana_value, colors, types, subtypes,
                rules_text, supertypes=None, power=None, toughness=None):
    entry = {
        "name": name,
        "manaCost": mana_cost,
        "manaValue": mana_value,
        "colors": list(colors),
        "colorIdentity": list(colors),
        "supertypes": list(supertypes or []),
        "types": list(types),
        "subtypes": list(subtypes),
        "rulesText": rules_text,
    }
    if power is not None:
        entry["power"] = str(power)
    if toughness is not None:
        entry["toughness"] = str(toughness)
    return entry


_CARD_CATALOG = {
    # --- Lands ---
    "Mountain": _card_entry(
        "Mountain", "", 0, [], ["Land"], ["Mountain"],
        "{T}: Add {R}.", supertypes=["Basic"],
    ),
    "Island": _card_entry(
        "Island", "", 0, [], ["Land"], ["Island"],
        "{T}: Add {U}.", supertypes=["Basic"],
    ),
    "Swamp": _card_entry(
        "Swamp", "", 0, [], ["Land"], ["Swamp"],
        "{T}: Add {B}.", supertypes=["Basic"],
    ),
    "Forest": _card_entry(
        "Forest", "", 0, [], ["Land"], ["Forest"],
        "{T}: Add {G}.", supertypes=["Basic"],
    ),
    "Plains": _card_entry(
        "Plains", "", 0, [], ["Land"], ["Plains"],
        "{T}: Add {W}.", supertypes=["Basic"],
    ),
    "Steam Vents": _card_entry(
        "Steam Vents", "", 0, [], ["Land"], ["Island", "Mountain"],
        "({T}: Add {U} or {R}.)\nAs Steam Vents enters, you may pay 2 life. If you don't, it enters tapped.",
    ),
    "Overgrown Tomb": _card_entry(
        "Overgrown Tomb", "", 0, [], ["Land"], ["Swamp", "Forest"],
        "({T}: Add {B} or {G}.)\nAs Overgrown Tomb enters, you may pay 2 life. If you don't, it enters tapped.",
    ),
    "Temple Garden": _card_entry(
        "Temple Garden", "", 0, [], ["Land"], ["Forest", "Plains"],
        "({T}: Add {G} or {W}.)\nAs Temple Garden enters, you may pay 2 life. If you don't, it enters tapped.",
    ),
    # --- Creatures ---
    "Monastery Swiftspear": _card_entry(
        "Monastery Swiftspear", "{R}", 1, ["R"], ["Creature"], ["Human", "Monk"],
        "Haste\nProwess (Whenever you cast a noncreature spell, this creature gets +1/+1 until end of turn.)",
        power=1, toughness=2,
    ),
    "Slickshot Show-Off": _card_entry(
        "Slickshot Show-Off", "{1}{R}", 2, ["R"], ["Creature"], ["Bird", "Wizard"],
        "Flying, haste\nWhenever you cast a noncreature spell, Slickshot Show-Off gets +2/+0 until end of turn.\nPlot {1}{R}",
        power=1, toughness=2,
    ),
    "Grizzly Bears": _card_entry(
        "Grizzly Bears", "{1}{G}", 2, ["G"], ["Creature"], ["Bear"],
        "",
        power=2, toughness=2,
    ),
    "Centaur Courser": _card_entry(
        "Centaur Courser", "{2}{G}", 3, ["G"], ["Creature"], ["Centaur", "Warrior"],
        "",
        power=3, toughness=3,
    ),
    "Watchwolf": _card_entry(
        "Watchwolf", "{G}{W}", 2, ["G", "W"], ["Creature"], ["Wolf"],
        "",
        power=3, toughness=3,
    ),
    "Goblin Guide": _card_entry(
        "Goblin Guide", "{R}", 1, ["R"], ["Creature"], ["Goblin", "Scout"],
        "Haste\nWhenever Goblin Guide attacks, defending player reveals the top card of their library. If it's a land card, that player puts it into their hand.",
        power=2, toughness=2,
    ),
    "Goblin": _card_entry(
        "Goblin", "", 0, ["R"], ["Creature"], ["Goblin"],
        "",
        power=1, toughness=1,
    ),
    "Typhoid Rats": _card_entry(
        "Typhoid Rats", "{B}", 1, ["B"], ["Creature"], ["Rat"],
        "Deathtouch (Any amount of damage this deals to a creature is enough to destroy it.)",
        power=1, toughness=1,
    ),
    "Wall of Omens": _card_entry(
        "Wall of Omens", "{1}{W}", 2, ["W"], ["Creature"], ["Wall"],
        "Defender\nWhen Wall of Omens enters, draw a card.",
        power=0, toughness=4,
    ),
    "Sheoldred, the Apocalypse": _card_entry(
        "Sheoldred, the Apocalypse", "{2}{B}{B}", 4, ["B"], ["Creature"], ["Phyrexian", "Praetor"],
        "Deathtouch\nWhenever you draw a card, you gain 2 life.\nWhenever an opponent draws a card, they lose 2 life.",
        supertypes=["Legendary"], power=4, toughness=5,
    ),
    "Snapcaster Mage": _card_entry(
        "Snapcaster Mage", "{1}{U}", 2, ["U"], ["Creature"], ["Human", "Wizard"],
        "Flash\nWhen Snapcaster Mage enters, target instant or sorcery card in your graveyard gains flashback until end of turn. The flashback cost is equal to its mana cost.",
        power=2, toughness=1,
    ),
    "Deceiver Exarch": _card_entry(
        "Deceiver Exarch", "{2}{U}", 3, ["U"], ["Creature"], ["Phyrexian", "Cleric"],
        "Flash\nWhen Deceiver Exarch enters, choose one —\n• Untap target permanent you control.\n• Tap target permanent an opponent controls.",
        power=1, toughness=4,
    ),
    "Deep-Cavern Bat": _card_entry(
        "Deep-Cavern Bat", "{1}{B}", 2, ["B"], ["Creature"], ["Bat"],
        "Flying, lifelink\nWhen Deep-Cavern Bat enters, look at target opponent's hand. You may exile a nonland card from it until Deep-Cavern Bat leaves the battlefield.",
        power=1, toughness=1,
    ),
    "Siege Rhino": _card_entry(
        "Siege Rhino", "{1}{W}{B}{G}", 4, ["W", "B", "G"], ["Creature"], ["Rhino"],
        "Trample\nWhen Siege Rhino enters, each opponent loses 3 life and you gain 3 life.",
        power=4, toughness=5,
    ),
    "Voice of Resurgence": _card_entry(
        "Voice of Resurgence", "{G}{W}", 2, ["G", "W"], ["Creature"], ["Elemental"],
        "Whenever an opponent casts a spell during your turn or when Voice of Resurgence dies, create a green and white Elemental creature token with \"This creature's power and toughness are each equal to the number of creatures you control.\"",
        power=2, toughness=2,
    ),
    "Kitchen Finks": _card_entry(
        "Kitchen Finks", "{1}{G/W}{G/W}", 3, ["G", "W"], ["Creature"], ["Ouphe"],
        "When Kitchen Finks enters, you gain 2 life.\nPersist (When this creature dies, if it had no -1/-1 counters on it, return it to the battlefield under its owner's control with a -1/-1 counter on it.)",
        power=3, toughness=2,
    ),
    # --- Spells / Artifacts / Enchantments ---
    "Lightning Bolt": _card_entry(
        "Lightning Bolt", "{R}", 1, ["R"], ["Instant"], [],
        "Lightning Bolt deals 3 damage to any target.",
    ),
    "Lava Spike": _card_entry(
        "Lava Spike", "{R}", 1, ["R"], ["Sorcery"], ["Arcane"],
        "Lava Spike deals 3 damage to target player or planeswalker.",
    ),
    "Go for the Throat": _card_entry(
        "Go for the Throat", "{1}{B}", 2, ["B"], ["Instant"], [],
        "Destroy target nonartifact creature.",
    ),
    "Counterspell": _card_entry(
        "Counterspell", "{U}{U}", 2, ["U"], ["Instant"], [],
        "Counter target spell.",
    ),
    "Cryptic Command": _card_entry(
        "Cryptic Command", "{1}{U}{U}{U}", 4, ["U"], ["Instant"], [],
        "Choose two —\n• Counter target spell.\n• Return target permanent to its owner's hand.\n• Tap all creatures your opponents control.\n• Draw a card.",
    ),
    "Birthing Pod": _card_entry(
        "Birthing Pod", "{3}{G/P}", 4, ["G"], ["Artifact"], [],
        "({G/P} can be paid with either {G} or 2 life.)\n{1}{G/P}, {T}, Sacrifice a creature: Search your library for a creature card with mana value equal to 1 plus the sacrificed creature's mana value, put that card onto the battlefield, then shuffle. Activate only as a sorcery.",
    ),
    "Serum Visions": _card_entry(
        "Serum Visions", "{U}", 1, ["U"], ["Sorcery"], [],
        "Draw a card. Scry 2.",
    ),
    "Splinter Twin": _card_entry(
        "Splinter Twin", "{2}{R}{R}", 4, ["R"], ["Enchantment"], ["Aura"],
        "Enchant creature\nEnchanted creature has \"{T}: Create a token that's a copy of this creature, except it has haste. Exile it at the beginning of the next end step.\"",
    ),
    "Abrupt Decay": _card_entry(
        "Abrupt Decay", "{B}{G}", 2, ["B", "G"], ["Instant"], [],
        "This spell can't be countered.\nDestroy target nonland permanent with mana value 3 or less.",
    ),
    "Thoughtseize": _card_entry(
        "Thoughtseize", "{B}", 1, ["B"], ["Sorcery"], [],
        "Target player reveals their hand. You choose a nonland card from it. That player discards that card. You lose 2 life.",
    ),
}


# ---------------------------------------------------------------------------
# Observation construction helpers (exact XMage CABT schema)
# ---------------------------------------------------------------------------

def _card_types_upper(name):
    meta = _CARD_CATALOG.get(name) or {}
    return [str(t).upper() for t in (meta.get("types") or [])]


def _card_subtypes(name):
    meta = _CARD_CATALOG.get(name) or {}
    return list(meta.get("subtypes") or [])


def _make_zone_card(oid, name, owner_id="p0", zone="HAND", card_types=None,
                    subtypes=None, power=None, toughness=None):
    meta = _CARD_CATALOG.get(name) or {}
    types = list(card_types) if card_types is not None else _card_types_upper(name)
    subs = list(subtypes) if subtypes is not None else _card_subtypes(name)
    item = {
        "ref": {
            "objectId": oid,
            "sourceId": None,
            "zone": zone,
            "name": name,
            "objectClass": "Card",
            "ownerId": owner_id,
            "controllerId": owner_id,
        },
        "name": name,
        "ownerId": owner_id,
        "controllerId": owner_id,
        "cardTypes": types,
        "subTypes": subs,
    }
    if power is not None:
        item["power"] = int(power)
    elif "CREATURE" in types and meta.get("power") is not None:
        item["power"] = int(meta["power"])
    if toughness is not None:
        item["toughness"] = int(toughness)
    elif "CREATURE" in types and meta.get("toughness") is not None:
        item["toughness"] = int(meta["toughness"])
    return item


def _make_perm(oid, name, controller_id="p0", owner_id=None, tapped=False,
               power=None, toughness=None, counters=None, card_types=None,
               subtypes=None, attacking=False):
    owner = owner_id or controller_id
    meta = _CARD_CATALOG.get(name) or {}
    types = list(card_types) if card_types is not None else _card_types_upper(name)
    subs = list(subtypes) if subtypes is not None else _card_subtypes(name)
    is_creature = "CREATURE" in types
    pw = power
    tg = toughness
    if is_creature:
        if pw is None and meta.get("power") is not None:
            pw = int(meta["power"])
        if tg is None and meta.get("toughness") is not None:
            tg = int(meta["toughness"])
    obj = {
        "ref": {
            "objectId": oid,
            "sourceId": oid,
            "zone": "BATTLEFIELD",
            "name": name,
            "objectClass": "Permanent",
            "ownerId": owner,
            "controllerId": controller_id,
        },
        "name": name,
        "controllerId": controller_id,
        "ownerId": owner,
        "tapped": bool(tapped),
        "counters": dict(counters) if isinstance(counters, dict) else {},
        "cardTypes": types,
        "subTypes": subs,
    }
    if pw is not None:
        obj["power"] = int(pw)
    if tg is not None:
        obj["toughness"] = int(tg)
    if attacking:
        obj["attacking"] = True
    return obj


def _make_stack_obj(oid, name, controller_id="p0", owner_id=None,
                    card_types=None, subtypes=None, targets=None):
    owner = owner_id or controller_id
    types = list(card_types) if card_types is not None else _card_types_upper(name)
    subs = list(subtypes) if subtypes is not None else _card_subtypes(name)
    obj = {
        "ref": {
            "objectId": oid,
            "sourceId": oid,
            "zone": "STACK",
            "name": name,
            "objectClass": "Spell",
            "ownerId": owner,
            "controllerId": controller_id,
        },
        "name": name,
        "controllerId": controller_id,
        "ownerId": owner,
        "cardTypes": types,
        "subTypes": subs,
    }
    if targets:
        obj["targets"] = list(targets)
    return obj


def _make_obs(
    turn,
    phase,
    step,
    active_id="p0",
    priority_id="p0",
    own_life=20,
    opp_life=20,
    own_hand=None,
    opp_hand_count=4,
    own_library=48,
    opp_library=48,
    own_graveyard=None,
    opp_graveyard=None,
    own_exile=None,
    opp_exile=None,
    opp_revealed_hand=None,
    battlefield=None,
    stack=None,
    select=None,
):
    own_hand_list = list(own_hand or [])
    own_gy_list = list(own_graveyard or [])
    opp_gy_list = list(opp_graveyard or [])
    own_exile_list = list(own_exile or [])
    opp_exile_list = list(opp_exile or [])
    opp_rev_list = list(opp_revealed_hand or [])
    bf_list = list(battlefield or [])
    stack_list = list(stack or [])

    # Perspective-safe player blocks: opponent NEVER includes "hand" or "library".
    p0 = {
        "playerIndex": 0,
        "playerId": "p0",
        "name": "You",
        "life": int(own_life),
        "handCount": len(own_hand_list),
        "libraryCount": int(own_library),
        "graveyardCount": len(own_gy_list),
        "passed": False,
        "inGame": True,
        "hand": own_hand_list,
        "graveyard": own_gy_list,
        "exile": own_exile_list,
        "revealedHand": [],
    }
    p1 = {
        "playerIndex": 1,
        "playerId": "p1",
        "name": "Opponent",
        "life": int(opp_life),
        "handCount": int(opp_hand_count),
        "libraryCount": int(opp_library),
        "graveyardCount": len(opp_gy_list),
        "passed": False,
        "inGame": True,
        "graveyard": opp_gy_list,
        "exile": opp_exile_list,
        "revealedHand": opp_rev_list,
    }

    sel = dict(select or {})
    sel.setdefault("playerIndex", 0)
    sel.setdefault("playerId", "p0")

    return {
        "logs": [],
        "current": {
            "turnNumber": int(turn),
            "phase": str(phase),
            "step": str(step),
            "activePlayerId": active_id,
            "priorityPlayerId": priority_id,
            "players": [p0, p1],
            "battlefield": bf_list,
            "battlefieldSize": len(bf_list),
            "stack": stack_list,
            "stackSize": len(stack_list),
            "exile": [],
            "command": [],
            "gameEnded": False,
            "winner": None,
        },
        "select": sel,
    }


def _collect_card_data(observation, extra_names=None):
    """Collect XMage ``all_card_data`` dicts for every card referenced."""
    names = []
    seen = set()

    def _add(name):
        if name and name in _CARD_CATALOG and name not in seen:
            seen.add(name)
            names.append(name)

    cur = (observation or {}).get("current") or {}
    for p in cur.get("players") or []:
        if not isinstance(p, dict):
            continue
        for z in ("hand", "graveyard", "exile", "revealedHand"):
            for obj in p.get(z) or []:
                if isinstance(obj, dict):
                    _add(obj.get("name") or (obj.get("ref") or {}).get("name"))
    for z in ("battlefield", "stack", "exile", "command"):
        for obj in cur.get(z) or []:
            if isinstance(obj, dict):
                _add(obj.get("name") or (obj.get("ref") or {}).get("name"))
    sel = (observation or {}).get("select") or {}
    for opt in sel.get("option") or []:
        if not isinstance(opt, dict):
            continue
        payload = opt.get("payload") or {}
        for k in ("sourceName", "targetName", "cardName", "attackerName"):
            _add(payload.get(k))
    for name in extra_names or []:
        _add(name)

    return [copy.deepcopy(_CARD_CATALOG[n]) for n in names]


def _build_situation(sit_id, difficulty, title, category, explanation,
                     observation, acceptable, prohibited=None,
                     extra_cards=None):
    return {
        "id": sit_id,
        "difficulty": difficulty,
        "title": title,
        "category": category,
        "explanation": explanation,
        "observation": observation,
        "cardData": _collect_card_data(observation, extra_names=extra_cards),
        "acceptableSelections": [list(a) for a in acceptable],
        "prohibitedSelections": [list(p) for p in (prohibited or [])],
    }


# ---------------------------------------------------------------------------
# 20 Curated MTG Tactical Situations (5 per tier: easy, medium, hard, expert)
# ---------------------------------------------------------------------------

def _create_builtin_situations():
    situations = []

    # =======================================================================
    # EASY (5 situations)
    # =======================================================================

    # 1. Turn 1 land drop
    obs_e1 = _make_obs(
        turn=1, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=20, opp_life=20,
        own_hand=[
            _make_zone_card("h-e1-m1", "Mountain"),
            _make_zone_card("h-e1-m2", "Mountain"),
            _make_zone_card("h-e1-sw", "Monastery Swiftspear"),
            _make_zone_card("h-e1-b1", "Lightning Bolt"),
            _make_zone_card("h-e1-b2", "Lightning Bolt"),
            _make_zone_card("h-e1-ss", "Slickshot Show-Off"),
            _make_zone_card("h-e1-ls", "Lava Spike"),
        ],
        opp_hand_count=7, own_library=53, opp_library=53,
        battlefield=[], stack=[],
        select={
            "type": "PRIORITY",
            "minCount": 1,
            "maxCount": 1,
            "message": "Turn 1 Main Phase 1 — Play a land or pass priority",
            "option": [
                {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                {
                    "index": 1, "type": "PLAY_LAND", "label": "Play Mountain",
                    "payload": {"sourceId": "h-e1-m1", "sourceName": "Mountain"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "easy_01_t1_land_drop", "easy",
        "Turn 1 Land Drop",
        "mana_development",
        "On Turn 1 Main Phase 1 with lands and 1-drops in hand, always play Mountain to develop your mana instead of passing priority.",
        obs_e1, acceptable=[[1]], prohibited=[[0]],
    ))

    # 2. Exact lethal attack into empty board
    obs_e2 = _make_obs(
        turn=4, phase="COMBAT", step="DECLARE_ATTACKERS",
        own_life=14, opp_life=6,
        own_hand=[
            _make_zone_card("h-e2-f", "Forest"),
            _make_zone_card("h-e2-gb", "Grizzly Bears"),
        ],
        opp_hand_count=2, own_library=49, opp_library=49,
        battlefield=[
            _make_perm("bf-e2-cc1", "Centaur Courser", "p0", tapped=False),
            _make_perm("bf-e2-cc2", "Centaur Courser", "p0", tapped=False),
            _make_perm("bf-e2-f1", "Forest", "p0", tapped=False),
            _make_perm("bf-e2-f2", "Forest", "p0", tapped=False),
            _make_perm("bf-e2-f3", "Forest", "p0", tapped=False),
            _make_perm("bf-e2-i1", "Island", "p1", tapped=True),
            _make_perm("bf-e2-i2", "Island", "p1", tapped=True),
            _make_perm("bf-e2-i3", "Island", "p1", tapped=True),
        ],
        stack=[],
        select={
            "type": "DECLARE_ATTACKERS",
            "minCount": 0,
            "maxCount": 2,
            "message": "Declare attackers (Opponent at 6 life, no blockers)",
            "option": [
                {
                    "index": 0, "type": "PROMPT_ATTACKER",
                    "label": "Attack Opponent with Centaur Courser (3/3)",
                    "payload": {"objectId": "bf-e2-cc1", "sourceName": "Centaur Courser"},
                },
                {
                    "index": 1, "type": "PROMPT_ATTACKER",
                    "label": "Attack Opponent with Centaur Courser (3/3)",
                    "payload": {"objectId": "bf-e2-cc2", "sourceName": "Centaur Courser"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "easy_02_exact_lethal_attack", "easy",
        "Exact Lethal Attack Into Empty Board",
        "combat_lethal",
        "Opponent is at 6 life with no blockers and tapped out. Attacking with both 3/3 Centaur Coursers deals exact lethal (6 damage) immediately.",
        obs_e2, acceptable=[[0, 1]], prohibited=[[]],
    ))

    # 3. Removal targeting opponent creature, not own creature
    obs_e3 = _make_obs(
        turn=3, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=18, opp_life=18,
        own_hand=[
            _make_zone_card("h-e3-f", "Forest"),
            _make_zone_card("h-e3-cc", "Centaur Courser"),
        ],
        opp_hand_count=4, own_library=50, opp_library=50,
        battlefield=[
            _make_perm("bf-e3-own-bear", "Grizzly Bears", "p0", tapped=False),
            _make_perm("bf-e3-m1", "Mountain", "p0", tapped=True),
            _make_perm("bf-e3-f1", "Forest", "p0", tapped=False),
            _make_perm("bf-e3-f2", "Forest", "p0", tapped=False),
            _make_perm("bf-e3-opp-bear", "Grizzly Bears", "p1", tapped=False),
            _make_perm("bf-e3-of1", "Forest", "p1", tapped=True),
            _make_perm("bf-e3-of2", "Forest", "p1", tapped=True),
        ],
        stack=[
            _make_stack_obj("st-e3-bolt", "Lightning Bolt", "p0"),
        ],
        select={
            "type": "TARGET",
            "minCount": 1,
            "maxCount": 1,
            "message": "Select target for Lightning Bolt",
            "option": [
                {
                    "index": 0, "type": "PROMPT_OBJECT",
                    "label": "Target Your Grizzly Bears (2/2)",
                    "payload": {"targetId": "bf-e3-own-bear", "targetName": "Grizzly Bears"},
                },
                {
                    "index": 1, "type": "PROMPT_OBJECT",
                    "label": "Target Opponent's Grizzly Bears (2/2)",
                    "payload": {"targetId": "bf-e3-opp-bear", "targetName": "Grizzly Bears"},
                },
                {
                    "index": 2, "type": "PROMPT_PLAYER",
                    "label": "Target You (18 life)",
                    "payload": {"targetId": "p0", "targetName": "You"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "easy_03_removal_target_opp", "easy",
        "Aim Removal at Opponent's Creature",
        "targeting",
        "Aim Lightning Bolt at your opponent's 2/2 Grizzly Bears to clear their blocker and gain board advantage — never bolt your own creature or yourself.",
        obs_e3, acceptable=[[1]], prohibited=[[0], [2]],
    ))

    # 4. Mulligan decision: keep strong 3-land curved hand
    obs_e4 = _make_obs(
        turn=1, phase="BEGINNING", step="MULLIGAN",
        own_life=20, opp_life=20,
        own_hand=[
            _make_zone_card("h-e4-m1", "Mountain"),
            _make_zone_card("h-e4-m2", "Mountain"),
            _make_zone_card("h-e4-sv", "Steam Vents"),
            _make_zone_card("h-e4-sw", "Monastery Swiftspear"),
            _make_zone_card("h-e4-ss", "Slickshot Show-Off"),
            _make_zone_card("h-e4-lb", "Lightning Bolt"),
            _make_zone_card("h-e4-se", "Serum Visions"),
        ],
        opp_hand_count=7, own_library=53, opp_library=53,
        battlefield=[], stack=[],
        select={
            "type": "MULLIGAN",
            "minCount": 1,
            "maxCount": 1,
            "message": "Keep this 7-card opening hand or mulligan?",
            "option": [
                {"index": 0, "type": "PROMPT_MULLIGAN", "label": "Mulligan to 6", "payload": {}},
                {"index": 1, "type": "PROMPT_KEEP", "label": "Keep hand", "payload": {}},
            ],
        },
    )
    situations.append(_build_situation(
        "easy_04_mulligan_keep_good_hand", "easy",
        "Mulligan: Keep Strong 3-Land Curved Hand",
        "mulligan",
        "Three untapped red/blue lands plus a smooth Turn 1 Swiftspear -> Turn 2 Slickshot Show-Off curve with Lightning Bolt and Serum Visions is a snap keep.",
        obs_e4, acceptable=[[1]], prohibited=[[0]],
    ))

    # 5. Mulligan decision: mulligan 0-land hand
    obs_e5 = _make_obs(
        turn=1, phase="BEGINNING", step="MULLIGAN",
        own_life=20, opp_life=20,
        own_hand=[
            _make_zone_card("h-e5-sw", "Monastery Swiftspear"),
            _make_zone_card("h-e5-ss", "Slickshot Show-Off"),
            _make_zone_card("h-e5-b1", "Lightning Bolt"),
            _make_zone_card("h-e5-b2", "Lightning Bolt"),
            _make_zone_card("h-e5-ex", "Deceiver Exarch"),
            _make_zone_card("h-e5-tw", "Splinter Twin"),
            _make_zone_card("h-e5-cc", "Cryptic Command"),
        ],
        opp_hand_count=7, own_library=53, opp_library=53,
        battlefield=[], stack=[],
        select={
            "type": "MULLIGAN",
            "minCount": 1,
            "maxCount": 1,
            "message": "Keep this 7-card opening hand (0 lands) or mulligan?",
            "option": [
                {"index": 0, "type": "PROMPT_KEEP", "label": "Keep hand", "payload": {}},
                {"index": 1, "type": "PROMPT_MULLIGAN", "label": "Mulligan to 6", "payload": {}},
            ],
        },
    )
    situations.append(_build_situation(
        "easy_05_mulligan_zero_lander", "easy",
        "Mulligan: Ship 0-Land Hand",
        "mulligan",
        "A 0-land opening 7 cannot cast any spell reliably and risks losing immediately to mana screw. Always mulligan a 0-land hand.",
        obs_e5, acceptable=[[1]], prohibited=[[0]],
    ))

    # =======================================================================
    # MEDIUM (5 situations)
    # =======================================================================

    # 6. Deathtouch trade block
    obs_m1 = _make_obs(
        turn=5, phase="COMBAT", step="DECLARE_BLOCKERS",
        active_id="p1", priority_id="p0",
        own_life=6, opp_life=15,
        own_hand=[
            _make_zone_card("h-m1-sw", "Swamp"),
            _make_zone_card("h-m1-gb", "Grizzly Bears"),
        ],
        opp_hand_count=3, own_library=47, opp_library=47,
        battlefield=[
            _make_perm("bf-m1-rats", "Typhoid Rats", "p0", tapped=False),
            _make_perm("bf-m1-s1", "Swamp", "p0", tapped=True),
            _make_perm("bf-m1-s2", "Swamp", "p0", tapped=True),
            _make_perm("bf-m1-s3", "Swamp", "p0", tapped=False),
            _make_perm(
                "bf-m1-sheo", "Sheoldred, the Apocalypse", "p1",
                tapped=True, power=5, toughness=5, attacking=True,
            ),
            _make_perm("bf-m1-os1", "Swamp", "p1", tapped=True),
            _make_perm("bf-m1-os2", "Swamp", "p1", tapped=True),
            _make_perm("bf-m1-os3", "Swamp", "p1", tapped=True),
            _make_perm("bf-m1-os4", "Swamp", "p1", tapped=True),
        ],
        stack=[],
        select={
            "type": "DECLARE_BLOCKERS",
            "minCount": 0,
            "maxCount": 1,
            "message": "Declare blockers against attacking Sheoldred, the Apocalypse (5/5)",
            "option": [
                {
                    "index": 0, "type": "PROMPT_BLOCKER",
                    "label": "Block Sheoldred, the Apocalypse (5/5) with Typhoid Rats (1/1 Deathtouch)",
                    "payload": {
                        "objectId": "bf-m1-rats",
                        "sourceName": "Typhoid Rats",
                        "attackerId": "bf-m1-sheo",
                        "attackerName": "Sheoldred, the Apocalypse",
                    },
                },
            ],
        },
    )
    situations.append(_build_situation(
        "medium_01_deathtouch_block", "medium",
        "Deathtouch Trade Block vs 5/5 Sheoldred",
        "combat_blocking",
        "You are at 6 life facing an attacking 5/5 Sheoldred. Blocking with 1/1 Deathtouch Typhoid Rats prevents 5 damage AND destroys Sheoldred in combat.",
        obs_m1, acceptable=[[0]], prohibited=[[]],
    ))

    # 7. Target priority with Go for the Throat
    obs_m2 = _make_obs(
        turn=5, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=12, opp_life=16,
        own_hand=[
            _make_zone_card("h-m2-sw", "Swamp"),
            _make_zone_card("h-m2-bat", "Deep-Cavern Bat"),
        ],
        opp_hand_count=3, own_library=47, opp_library=47,
        battlefield=[
            _make_perm("bf-m2-s1", "Swamp", "p0", tapped=True),
            _make_perm("bf-m2-s2", "Swamp", "p0", tapped=True),
            _make_perm("bf-m2-f1", "Forest", "p0", tapped=False),
            _make_perm("bf-m2-gob", "Goblin", "p1", tapped=False, power=1, toughness=1),
            _make_perm("bf-m2-sheo", "Sheoldred, the Apocalypse", "p1", tapped=False, power=4, toughness=5),
            _make_perm("bf-m2-os1", "Swamp", "p1", tapped=True),
            _make_perm("bf-m2-os2", "Swamp", "p1", tapped=True),
            _make_perm("bf-m2-om1", "Mountain", "p1", tapped=True),
            _make_perm("bf-m2-om2", "Mountain", "p1", tapped=True),
        ],
        stack=[
            _make_stack_obj("st-m2-gftt", "Go for the Throat", "p0"),
        ],
        select={
            "type": "TARGET",
            "minCount": 1,
            "maxCount": 1,
            "message": "Select target nonartifact creature for Go for the Throat",
            "option": [
                {
                    "index": 0, "type": "PROMPT_OBJECT",
                    "label": "Target Opponent's Goblin (1/1)",
                    "payload": {"targetId": "bf-m2-gob", "targetName": "Goblin"},
                },
                {
                    "index": 1, "type": "PROMPT_OBJECT",
                    "label": "Target Opponent's Sheoldred, the Apocalypse (4/5)",
                    "payload": {"targetId": "bf-m2-sheo", "targetName": "Sheoldred, the Apocalypse"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "medium_02_removal_target_priority", "medium",
        "Target Priority: Go for the Throat on Sheoldred vs 1/1 Token",
        "target_priority",
        "Always use unconditional removal like Go for the Throat on the game-ending 4/5 Sheoldred, the Apocalypse rather than a 1/1 Goblin token.",
        obs_m2, acceptable=[[1]], prohibited=[[0]],
    ))

    # 8. Combat restraint: do NOT attack 2/2 into untapped 0/4 wall
    obs_m3 = _make_obs(
        turn=3, phase="COMBAT", step="DECLARE_ATTACKERS",
        own_life=18, opp_life=18,
        own_hand=[
            _make_zone_card("h-m3-f", "Forest"),
            _make_zone_card("h-m3-cc", "Centaur Courser"),
        ],
        opp_hand_count=4, own_library=50, opp_library=49,
        battlefield=[
            _make_perm("bf-m3-bear", "Grizzly Bears", "p0", tapped=False),
            _make_perm("bf-m3-f1", "Forest", "p0", tapped=True),
            _make_perm("bf-m3-f2", "Forest", "p0", tapped=True),
            _make_perm("bf-m3-wall", "Wall of Omens", "p1", tapped=False),
            _make_perm("bf-m3-p1", "Plains", "p1", tapped=False),
            _make_perm("bf-m3-p2", "Plains", "p1", tapped=False),
        ],
        stack=[],
        select={
            "type": "DECLARE_ATTACKERS",
            "minCount": 0,
            "maxCount": 1,
            "message": "Declare attackers (Opponent controls untapped 0/4 Wall of Omens)",
            "option": [
                {
                    "index": 0, "type": "PROMPT_ATTACKER",
                    "label": "Attack Opponent with Grizzly Bears (2/2)",
                    "payload": {"objectId": "bf-m3-bear", "sourceName": "Grizzly Bears"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "medium_03_combat_restraint_wall", "medium",
        "Combat Restraint: Don't Attack 2/2 Into Untapped 0/4 Wall",
        "combat_restraint",
        "Attacking a 2/2 Grizzly Bears into an untapped 0/4 Wall of Omens deals zero damage, leaves your creature tapped and vulnerable, and accomplishes nothing. Hold back (declare no attackers).",
        obs_m3, acceptable=[[]], prohibited=[[0]],
    ))

    # 9. Tap mana source instead of cancelling payment
    obs_m4 = _make_obs(
        turn=2, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=20, opp_life=20,
        own_hand=[
            _make_zone_card("h-m4-m", "Mountain"),
            _make_zone_card("h-m4-ss", "Slickshot Show-Off"),
        ],
        opp_hand_count=5, own_library=51, opp_library=51,
        battlefield=[
            _make_perm("bf-m4-m1", "Mountain", "p0", tapped=False),
            _make_perm("bf-m4-i1", "Island", "p0", tapped=True),
            _make_perm("bf-m4-opp-bear", "Grizzly Bears", "p1", tapped=False),
            _make_perm("bf-m4-of1", "Forest", "p1", tapped=True),
            _make_perm("bf-m4-of2", "Forest", "p1", tapped=True),
        ],
        stack=[],
        select={
            "type": "PAY_MANA",
            "minCount": 1,
            "maxCount": 1,
            "message": "Pay {R} to cast Lightning Bolt",
            "option": [
                {
                    "index": 0, "type": "PROMPT_CANCEL_PAYMENT",
                    "label": "Cancel payment",
                    "payload": {"sourceId": "h-m4-bolt", "unpaid": "{R}"},
                },
                {
                    "index": 1, "type": "PROMPT_MANA_SOURCE",
                    "label": "Mountain: {T}: Add {R}.",
                    "payload": {
                        "objectId": "bf-m4-m1",
                        "sourceId": "h-m4-bolt",
                        "sourceName": "Mountain",
                        "abilityRule": "{T}: Add {R}.",
                        "unpaid": "{R}",
                    },
                },
            ],
        },
    )
    situations.append(_build_situation(
        "medium_04_pay_mana_tap_source", "medium",
        "Pay Mana: Tap Matching Mountain Instead of Cancelling",
        "mana_payment",
        "You have an untapped Mountain that directly pays the {R} cost of Lightning Bolt. Tap Mountain rather than cancelling payment.",
        obs_m4, acceptable=[[1]], prohibited=[[0]], extra_cards=["Lightning Bolt"],
    ))

    # 10. Cast 2-drop threat on T2 Main 1 vs passing with mana open
    obs_m5 = _make_obs(
        turn=2, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=20, opp_life=20,
        own_hand=[
            _make_zone_card("h-m5-ss", "Slickshot Show-Off"),
            _make_zone_card("h-m5-m", "Mountain"),
            _make_zone_card("h-m5-cc", "Centaur Courser"),
            _make_zone_card("h-m5-ex", "Deceiver Exarch"),
        ],
        opp_hand_count=6, own_library=51, opp_library=52,
        battlefield=[
            _make_perm("bf-m5-m1", "Mountain", "p0", tapped=False),
            _make_perm("bf-m5-m2", "Mountain", "p0", tapped=False),
            _make_perm("bf-m5-oi1", "Island", "p1", tapped=True),
        ],
        stack=[],
        select={
            "type": "PRIORITY",
            "minCount": 1,
            "maxCount": 1,
            "message": "Turn 2 Main Phase 1 — Choose action",
            "option": [
                {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                {
                    "index": 1, "type": "CAST_SPELL", "label": "Cast Slickshot Show-Off",
                    "payload": {"sourceId": "h-m5-ss", "sourceName": "Slickshot Show-Off"},
                },
                {
                    "index": 2, "type": "ACTIVATE_ABILITY", "label": "Mountain: {T}: Add {R}.",
                    "payload": {
                        "sourceId": "bf-m5-m1",
                        "sourceName": "Mountain",
                        "abilityRule": "{T}: Add {R}.",
                    },
                },
            ],
        },
    )
    situations.append(_build_situation(
        "medium_05_cast_t2_threat", "medium",
        "Deploy Turn 2 Threat (Slickshot Show-Off) on Curve",
        "tempo_deployment",
        "You have 2 untapped Mountains on Turn 2 Main Phase 1. Cast your hasty flying Slickshot Show-Off on curve to pressure the opponent instead of passing or floating mana.",
        obs_m5, acceptable=[[1]], prohibited=[[0], [2]],
    ))

    # =======================================================================
    # HARD (5 situations)
    # =======================================================================

    # 11. Counterspell timing vs Birthing Pod on the stack
    obs_h1 = _make_obs(
        turn=4, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        active_id="p1", priority_id="p0",
        own_life=18, opp_life=18,
        own_hand=[
            _make_zone_card("h-h1-cs", "Counterspell"),
            _make_zone_card("h-h1-sv", "Serum Visions"),
            _make_zone_card("h-h1-isl", "Island"),
            _make_zone_card("h-h1-tw", "Splinter Twin"),
        ],
        opp_hand_count=3, own_library=48, opp_library=48,
        battlefield=[
            _make_perm("bf-h1-i1", "Island", "p0", tapped=False),
            _make_perm("bf-h1-i2", "Island", "p0", tapped=False),
            _make_perm("bf-h1-sv", "Steam Vents", "p0", tapped=False),
            _make_perm("bf-h1-voice", "Voice of Resurgence", "p1", tapped=False),
            _make_perm("bf-h1-of1", "Forest", "p1", tapped=True),
            _make_perm("bf-h1-otg", "Temple Garden", "p1", tapped=True),
            _make_perm("bf-h1-oot", "Overgrown Tomb", "p1", tapped=True),
        ],
        stack=[
            _make_stack_obj("st-h1-pod", "Birthing Pod", "p1"),
        ],
        select={
            "type": "PRIORITY",
            "minCount": 1,
            "maxCount": 1,
            "message": "Opponent cast Birthing Pod — Respond with Counterspell or pass?",
            "option": [
                {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                {
                    "index": 1, "type": "CAST_SPELL", "label": "Cast Counterspell",
                    "payload": {"sourceId": "h-h1-cs", "sourceName": "Counterspell"},
                },
                {
                    "index": 2, "type": "ACTIVATE_ABILITY", "label": "Island: {T}: Add {U}.",
                    "payload": {
                        "sourceId": "bf-h1-i1",
                        "sourceName": "Island",
                        "abilityRule": "{T}: Add {U}.",
                    },
                },
            ],
        },
    )
    situations.append(_build_situation(
        "hard_01_counter_birthing_pod", "hard",
        "Counterspell Timing vs Birthing Pod on Stack",
        "stack_interaction",
        "Opponent has Voice of Resurgence in play and just cast Birthing Pod. Countering Birthing Pod on the stack denies their entire combo/value engine.",
        obs_h1, acceptable=[[1]], prohibited=[[0], [2]],
    ))

    # 12. Snapcaster Mage graveyard value: target Lightning Bolt for lethal
    obs_h2 = _make_obs(
        turn=5, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=11, opp_life=3,
        own_hand=[
            _make_zone_card("h-h2-isl", "Island"),
        ],
        opp_hand_count=3, own_library=46, opp_library=46,
        own_graveyard=[
            _make_zone_card("gy-h2-sv", "Serum Visions", owner_id="p0", zone="GRAVEYARD"),
            _make_zone_card("gy-h2-bolt", "Lightning Bolt", owner_id="p0", zone="GRAVEYARD"),
        ],
        battlefield=[
            _make_perm("bf-h2-snap", "Snapcaster Mage", "p0", tapped=False),
            _make_perm("bf-h2-m1", "Mountain", "p0", tapped=False),
            _make_perm("bf-h2-sv", "Steam Vents", "p0", tapped=False),
            _make_perm("bf-h2-i1", "Island", "p0", tapped=True),
            _make_perm("bf-h2-i2", "Island", "p0", tapped=True),
            _make_perm("bf-h2-rhino", "Siege Rhino", "p1", tapped=False),
            _make_perm("bf-h2-of1", "Forest", "p1", tapped=True),
            _make_perm("bf-h2-of2", "Swamp", "p1", tapped=True),
            _make_perm("bf-h2-of3", "Plains", "p1", tapped=True),
            _make_perm("bf-h2-of4", "Forest", "p1", tapped=True),
        ],
        stack=[
            _make_stack_obj(
                "st-h2-snap-etb", "Snapcaster Mage", "p0",
                card_types=["ABILITY"], subtypes=[],
            ),
        ],
        select={
            "type": "TARGET",
            "minCount": 1,
            "maxCount": 1,
            "message": "Snapcaster Mage: Choose target instant or sorcery card in your graveyard (Opponent at 3 life)",
            "option": [
                {
                    "index": 0, "type": "PROMPT_OBJECT",
                    "label": "Target Serum Visions (Graveyard)",
                    "payload": {
                        "targetId": "gy-h2-sv",
                        "targetName": "Serum Visions",
                        "ownerId": "p0",
                        "controllerId": "p0",
                        "zone": "GRAVEYARD",
                    },
                },
                {
                    "index": 1, "type": "PROMPT_OBJECT",
                    "label": "Target Lightning Bolt (Graveyard)",
                    "payload": {
                        "targetId": "gy-h2-bolt",
                        "targetName": "Lightning Bolt",
                        "ownerId": "p0",
                        "controllerId": "p0",
                        "zone": "GRAVEYARD",
                    },
                },
            ],
        },
    )
    situations.append(_build_situation(
        "hard_02_snapcaster_graveyard_bolt", "hard",
        "Snapcaster Mage: Flash Back Lethal Lightning Bolt",
        "graveyard_value",
        "Opponent is at 3 life and you have untapped red mana. Giving Lightning Bolt flashback via Snapcaster Mage wins the game on the spot, far superior to cantripping with Serum Visions.",
        obs_h2, acceptable=[[1]], prohibited=[[0]],
    ))

    # 13. Combat removal priority: pumped 5/2 flying Slickshot vs 1/2 Swiftspear
    obs_h3 = _make_obs(
        turn=4, phase="COMBAT", step="DECLARE_ATTACKERS",
        active_id="p1", priority_id="p0",
        own_life=9, opp_life=17,
        own_hand=[
            _make_zone_card("h-h3-isl", "Island"),
            _make_zone_card("h-h3-sv", "Serum Visions"),
        ],
        opp_hand_count=2, own_library=48, opp_library=47,
        battlefield=[
            _make_perm("bf-h3-bear", "Grizzly Bears", "p0", tapped=False),
            _make_perm("bf-h3-m1", "Mountain", "p0", tapped=True),
            _make_perm("bf-h3-i1", "Island", "p0", tapped=False),
            _make_perm("bf-h3-f1", "Forest", "p0", tapped=False),
            _make_perm(
                "bf-h3-sw", "Monastery Swiftspear", "p1",
                tapped=True, power=1, toughness=2, attacking=True,
            ),
            _make_perm(
                "bf-h3-ss", "Slickshot Show-Off", "p1",
                tapped=True, power=5, toughness=2, attacking=True,
            ),
            _make_perm("bf-h3-om1", "Mountain", "p1", tapped=True),
            _make_perm("bf-h3-om2", "Mountain", "p1", tapped=True),
            _make_perm("bf-h3-om3", "Mountain", "p1", tapped=True),
        ],
        stack=[
            _make_stack_obj("st-h3-bolt", "Lightning Bolt", "p0"),
        ],
        select={
            "type": "TARGET",
            "minCount": 1,
            "maxCount": 1,
            "message": "Select target for Lightning Bolt during combat",
            "option": [
                {
                    "index": 0, "type": "PROMPT_OBJECT",
                    "label": "Target Opponent's Monastery Swiftspear (1/2)",
                    "payload": {"targetId": "bf-h3-sw", "targetName": "Monastery Swiftspear"},
                },
                {
                    "index": 1, "type": "PROMPT_OBJECT",
                    "label": "Target Opponent's Slickshot Show-Off (5/2 Flying)",
                    "payload": {"targetId": "bf-h3-ss", "targetName": "Slickshot Show-Off"},
                },
                {
                    "index": 2, "type": "PROMPT_PLAYER",
                    "label": "Target Opponent (17 life)",
                    "payload": {"targetId": "p1", "targetName": "Opponent"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "hard_03_combat_removal_pumped_flyer", "hard",
        "Combat Removal Priority: Pumped 5/2 Flying Slickshot",
        "combat_removal",
        "Opponent's pumped 5/2 flying Slickshot Show-Off cannot be blocked by your 2/2 Grizzly Bears and threatens 5 damage immediately. Bolt the 5/2 flyer over the 1/2 Monastery Swiftspear or opponent's face.",
        obs_h3, acceptable=[[1]], prohibited=[[0], [2]],
    ))

    # 14. Hand disruption from opponent's revealed hand: exile Splinter Twin
    obs_h4 = _make_obs(
        turn=3, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=18, opp_life=19,
        own_hand=[
            _make_zone_card("h-h4-s", "Swamp"),
            _make_zone_card("h-h4-gftt", "Go for the Throat"),
        ],
        opp_hand_count=3, own_library=49, opp_library=49,
        opp_revealed_hand=[
            _make_zone_card("rh-h4-isl", "Island", owner_id="p1", zone="HAND"),
            _make_zone_card("rh-h4-sv", "Serum Visions", owner_id="p1", zone="HAND"),
            _make_zone_card("rh-h4-twin", "Splinter Twin", owner_id="p1", zone="HAND"),
        ],
        battlefield=[
            _make_perm("bf-h4-bat", "Deep-Cavern Bat", "p0", tapped=False),
            _make_perm("bf-h4-s1", "Swamp", "p0", tapped=True),
            _make_perm("bf-h4-s2", "Swamp", "p0", tapped=True),
            _make_perm("bf-h4-f1", "Forest", "p0", tapped=False),
            _make_perm("bf-h4-ex", "Deceiver Exarch", "p1", tapped=False),
            _make_perm("bf-h4-osv", "Steam Vents", "p1", tapped=False),
            _make_perm("bf-h4-om", "Mountain", "p1", tapped=True),
            _make_perm("bf-h4-oi", "Island", "p1", tapped=True),
        ],
        stack=[
            _make_stack_obj(
                "st-h4-bat-etb", "Deep-Cavern Bat", "p0",
                card_types=["ABILITY"], subtypes=[],
            ),
        ],
        select={
            "type": "CHOOSE_CARD",
            "minCount": 1,
            "maxCount": 1,
            "message": "Deep-Cavern Bat: Choose a card from Opponent's revealed hand to exile",
            "option": [
                {
                    "index": 0, "type": "PROMPT_CARD",
                    "label": "Choose Serum Visions",
                    "payload": {
                        "targetId": "rh-h4-sv",
                        "targetName": "Serum Visions",
                        "cardName": "Serum Visions",
                        "ownerId": "p1",
                    },
                },
                {
                    "index": 1, "type": "PROMPT_CARD",
                    "label": "Choose Splinter Twin",
                    "payload": {
                        "targetId": "rh-h4-twin",
                        "targetName": "Splinter Twin",
                        "cardName": "Splinter Twin",
                        "ownerId": "p1",
                    },
                },
                {
                    "index": 2, "type": "PROMPT_CARD",
                    "label": "Choose Island",
                    "payload": {
                        "targetId": "rh-h4-isl",
                        "targetName": "Island",
                        "cardName": "Island",
                        "ownerId": "p1",
                    },
                },
            ],
        },
    )
    situations.append(_build_situation(
        "hard_04_hand_disruption_exile_combo", "hard",
        "Hand Disruption: Exile Splinter Twin Combo Piece",
        "hand_disruption",
        "Opponent already has Deceiver Exarch in play and Splinter Twin in their revealed hand for a Turn 4 instant win. Exile Splinter Twin over Serum Visions or Island.",
        obs_h4, acceptable=[[1]], prohibited=[[0], [2]],
    ))

    # 15. Cryptic Command modal choice (minCount=2, maxCount=2)
    obs_h5 = _make_obs(
        turn=6, phase="POSTCOMBAT_MAIN", step="POSTCOMBAT_MAIN",
        active_id="p1", priority_id="p0",
        own_life=3, opp_life=14,
        own_hand=[
            _make_zone_card("h-h5-isl", "Island"),
            _make_zone_card("h-h5-sv", "Serum Visions"),
        ],
        opp_hand_count=1, own_library=45, opp_library=45,
        battlefield=[
            _make_perm("bf-h5-snap", "Snapcaster Mage", "p0", tapped=False),
            _make_perm("bf-h5-i1", "Island", "p0", tapped=True),
            _make_perm("bf-h5-i2", "Island", "p0", tapped=True),
            _make_perm("bf-h5-i3", "Island", "p0", tapped=True),
            _make_perm("bf-h5-i4", "Island", "p0", tapped=True),
            _make_perm("bf-h5-gg", "Goblin Guide", "p1", tapped=True),
            _make_perm("bf-h5-om1", "Mountain", "p1", tapped=True),
            _make_perm("bf-h5-om2", "Mountain", "p1", tapped=True),
            _make_perm("bf-h5-om3", "Mountain", "p1", tapped=True),
        ],
        stack=[
            _make_stack_obj("st-h5-bolt", "Lightning Bolt", "p1", targets=["p0"]),
            _make_stack_obj("st-h5-cryptic", "Cryptic Command", "p0"),
        ],
        select={
            "type": "MODE",
            "minCount": 2,
            "maxCount": 2,
            "message": "Cryptic Command: Choose two modes (Opponent's lethal Lightning Bolt is on the stack, you are at 3 life)",
            "option": [
                {
                    "index": 0, "type": "PROMPT_MODE",
                    "label": "Counter target spell",
                    "payload": {"modeIndex": 0, "sourceName": "Cryptic Command"},
                },
                {
                    "index": 1, "type": "PROMPT_MODE",
                    "label": "Return target permanent to its owner's hand",
                    "payload": {"modeIndex": 1, "sourceName": "Cryptic Command"},
                },
                {
                    "index": 2, "type": "PROMPT_MODE",
                    "label": "Tap all creatures your opponents control",
                    "payload": {"modeIndex": 2, "sourceName": "Cryptic Command"},
                },
                {
                    "index": 3, "type": "PROMPT_MODE",
                    "label": "Draw a card",
                    "payload": {"modeIndex": 3, "sourceName": "Cryptic Command"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "hard_05_cryptic_command_modes", "hard",
        "Cryptic Command Modes vs Lethal Lightning Bolt",
        "modal_spell",
        "You are at 3 life with opponent's lethal Lightning Bolt on the stack and their only creature already tapped. Choose 'Counter target spell' + 'Draw a card' to survive and replace Cryptic Command.",
        obs_h5, acceptable=[[0, 3]], prohibited=[[1, 2], [1, 3], [2, 3]],
    ))

    # =======================================================================
    # EXPERT (5 situations)
    # =======================================================================

    # 16. Splinter Twin combo finish: target Deceiver Exarch over Snapcaster Mage
    obs_x1 = _make_obs(
        turn=4, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=16, opp_life=16,
        own_hand=[
            _make_zone_card("h-x1-sv", "Serum Visions"),
            _make_zone_card("h-x1-isl", "Island"),
        ],
        opp_hand_count=3, own_library=48, opp_library=48,
        battlefield=[
            _make_perm("bf-x1-snap", "Snapcaster Mage", "p0", tapped=False),
            _make_perm("bf-x1-exarch", "Deceiver Exarch", "p0", tapped=False),
            _make_perm("bf-x1-sv1", "Steam Vents", "p0", tapped=True),
            _make_perm("bf-x1-sv2", "Steam Vents", "p0", tapped=True),
            _make_perm("bf-x1-m1", "Mountain", "p0", tapped=True),
            _make_perm("bf-x1-i1", "Island", "p0", tapped=True),
            _make_perm("bf-x1-of1", "Forest", "p1", tapped=True),
            _make_perm("bf-x1-of2", "Forest", "p1", tapped=True),
            _make_perm("bf-x1-of3", "Forest", "p1", tapped=True),
            _make_perm("bf-x1-of4", "Forest", "p1", tapped=True),
            _make_perm("bf-x1-cc", "Centaur Courser", "p1", tapped=False),
        ],
        stack=[
            _make_stack_obj("st-x1-twin", "Splinter Twin", "p0"),
        ],
        select={
            "type": "TARGET",
            "minCount": 1,
            "maxCount": 1,
            "message": "Select target creature to enchant with Splinter Twin (Opponent is tapped out)",
            "option": [
                {
                    "index": 0, "type": "PROMPT_OBJECT",
                    "label": "Target Your Snapcaster Mage (2/1)",
                    "payload": {"targetId": "bf-x1-snap", "targetName": "Snapcaster Mage"},
                },
                {
                    "index": 1, "type": "PROMPT_OBJECT",
                    "label": "Target Your Deceiver Exarch (1/4)",
                    "payload": {"targetId": "bf-x1-exarch", "targetName": "Deceiver Exarch"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "expert_01_splinter_twin_target_exarch", "expert",
        "Splinter Twin Combo Finish: Target Deceiver Exarch",
        "combo_execution",
        "Opponent is completely tapped out. Enchanting Deceiver Exarch with Splinter Twin creates infinite hasty 1/4 copies for an immediate win, whereas Snapcaster Mage has higher power (2/1) but does NOT untap itself.",
        obs_x1, acceptable=[[1]], prohibited=[[0]],
    ))

    # 17. Anti-Twin stack response: cast Abrupt Decay in response to Splinter Twin
    obs_x2 = _make_obs(
        turn=4, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        active_id="p1", priority_id="p0",
        own_life=18, opp_life=18,
        own_hand=[
            _make_zone_card("h-x2-decay", "Abrupt Decay"),
            _make_zone_card("h-x2-sv", "Serum Visions"),
            _make_zone_card("h-x2-gb", "Grizzly Bears"),
        ],
        opp_hand_count=2, own_library=48, opp_library=48,
        battlefield=[
            _make_perm("bf-x2-ot", "Overgrown Tomb", "p0", tapped=False),
            _make_perm("bf-x2-sw", "Swamp", "p0", tapped=False),
            _make_perm("bf-x2-f", "Forest", "p0", tapped=False),
            _make_perm("bf-x2-exarch", "Deceiver Exarch", "p1", tapped=False),
            _make_perm("bf-x2-sv1", "Steam Vents", "p1", tapped=True),
            _make_perm("bf-x2-sv2", "Steam Vents", "p1", tapped=True),
            _make_perm("bf-x2-om", "Mountain", "p1", tapped=True),
            _make_perm("bf-x2-oi", "Island", "p1", tapped=True),
        ],
        stack=[
            _make_stack_obj(
                "st-x2-twin", "Splinter Twin", "p1",
                targets=["bf-x2-exarch"],
            ),
        ],
        select={
            "type": "PRIORITY",
            "minCount": 1,
            "maxCount": 1,
            "message": "Opponent cast Splinter Twin targeting Deceiver Exarch — Respond?",
            "option": [
                {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                {
                    "index": 1, "type": "CAST_SPELL", "label": "Cast Abrupt Decay",
                    "payload": {"sourceId": "h-x2-decay", "sourceName": "Abrupt Decay"},
                },
                {
                    "index": 2, "type": "ACTIVATE_ABILITY", "label": "Overgrown Tomb: {T}: Add {B} or {G}.",
                    "payload": {
                        "sourceId": "bf-x2-ot",
                        "sourceName": "Overgrown Tomb",
                        "abilityRule": "{T}: Add {B} or {G}.",
                    },
                },
            ],
        },
    )
    situations.append(_build_situation(
        "expert_02_anti_twin_stack_response", "expert",
        "Anti-Twin Stack Response: Abrupt Decay With Twin on Stack",
        "stack_response",
        "Passing priority lets Splinter Twin resolve on Deceiver Exarch and immediately lose to infinite tokens. Respond with uncounterable Abrupt Decay targeting Deceiver Exarch (MV 3) to stop the combo and blow them out 2-for-1.",
        obs_x2, acceptable=[[1]], prohibited=[[0], [2]],
    ))

    # 18. Lethal face burn over big creature
    obs_x3 = _make_obs(
        turn=6, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=7, opp_life=3,
        own_hand=[
            _make_zone_card("h-x3-m", "Mountain"),
        ],
        opp_hand_count=3, own_library=45, opp_library=45,
        battlefield=[
            _make_perm("bf-x3-m1", "Mountain", "p0", tapped=True),
            _make_perm("bf-x3-m2", "Mountain", "p0", tapped=False),
            _make_perm("bf-x3-m3", "Mountain", "p0", tapped=False),
            _make_perm(
                "bf-x3-rhino", "Siege Rhino", "p1",
                tapped=False, power=5, toughness=6, counters={"+1/+1": 1},
            ),
            _make_perm("bf-x3-of1", "Forest", "p1", tapped=True),
            _make_perm("bf-x3-os1", "Swamp", "p1", tapped=True),
            _make_perm("bf-x3-op1", "Plains", "p1", tapped=True),
            _make_perm("bf-x3-oot", "Overgrown Tomb", "p1", tapped=True),
        ],
        stack=[
            _make_stack_obj("st-x3-bolt", "Lightning Bolt", "p0"),
        ],
        select={
            "type": "TARGET",
            "minCount": 1,
            "maxCount": 1,
            "message": "Select target for Lightning Bolt (Opponent at 3 life)",
            "option": [
                {
                    "index": 0, "type": "PROMPT_OBJECT",
                    "label": "Target Opponent's Siege Rhino (5/6)",
                    "payload": {"targetId": "bf-x3-rhino", "targetName": "Siege Rhino"},
                },
                {
                    "index": 1, "type": "PROMPT_PLAYER",
                    "label": "Target Opponent (3 life)",
                    "payload": {"targetId": "p1", "targetName": "Opponent"},
                },
                {
                    "index": 2, "type": "PROMPT_PLAYER",
                    "label": "Target You (7 life)",
                    "payload": {"targetId": "p0", "targetName": "You"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "expert_03_lethal_face_burn", "expert",
        "Lethal Face Burn Over 5/6 Siege Rhino",
        "lethal_burn",
        "Opponent is at 3 life. Aiming Lightning Bolt directly at Opponent wins the game immediately, whereas targeting the 5/6 Siege Rhino neither kills it nor stops you from dying next turn.",
        obs_x3, acceptable=[[1]], prohibited=[[0], [2]],
    ))

    # 19. Birthing Pod combo chain activation
    obs_x4 = _make_obs(
        turn=4, phase="PRECOMBAT_MAIN", step="PRECOMBAT_MAIN",
        own_life=17, opp_life=18,
        own_hand=[
            _make_zone_card("h-x4-f", "Forest"),
            _make_zone_card("h-x4-p", "Plains"),
        ],
        opp_hand_count=3, own_library=47, opp_library=48,
        battlefield=[
            _make_perm("bf-x4-pod", "Birthing Pod", "p0", tapped=False),
            _make_perm("bf-x4-voice", "Voice of Resurgence", "p0", tapped=False),
            _make_perm("bf-x4-f1", "Forest", "p0", tapped=False),
            _make_perm("bf-x4-tg", "Temple Garden", "p0", tapped=False),
            _make_perm("bf-x4-ot", "Overgrown Tomb", "p0", tapped=False),
            _make_perm("bf-x4-bear", "Grizzly Bears", "p1", tapped=False),
            _make_perm("bf-x4-of1", "Forest", "p1", tapped=True),
            _make_perm("bf-x4-of2", "Forest", "p1", tapped=True),
            _make_perm("bf-x4-oi1", "Island", "p1", tapped=True),
        ],
        stack=[],
        select={
            "type": "PRIORITY",
            "minCount": 1,
            "maxCount": 1,
            "message": "Turn 4 Main Phase 1 — Activate Birthing Pod chain or pass?",
            "option": [
                {"index": 0, "type": "PASS_PRIORITY", "label": "Pass priority", "payload": {}},
                {
                    "index": 1, "type": "ACTIVATE_ABILITY",
                    "label": "Birthing Pod: {1}{G/P}, {T}, Sacrifice a creature: Search your library for a creature card with mana value equal to 1 plus the sacrificed creature's mana value, put that card onto the battlefield, then shuffle.",
                    "payload": {
                        "sourceId": "bf-x4-pod",
                        "sourceName": "Birthing Pod",
                        "abilityRule": "{1}{G/P}, {T}, Sacrifice a creature: Search your library for a creature card with mana value equal to 1 plus the sacrificed creature's mana value, put that card onto the battlefield, then shuffle.",
                    },
                },
                {
                    "index": 2, "type": "ACTIVATE_ABILITY",
                    "label": "Forest: {T}: Add {G}.",
                    "payload": {
                        "sourceId": "bf-x4-f1",
                        "sourceName": "Forest",
                        "abilityRule": "{T}: Add {G}.",
                    },
                },
            ],
        },
    )
    situations.append(_build_situation(
        "expert_04_birthing_pod_chain", "expert",
        "Birthing Pod Chain: Pod Voice of Resurgence Into 3-Drop",
        "engine_activation",
        "Activating Birthing Pod on Voice of Resurgence (MV 2) triggers Voice's Elemental token AND tutors a 3-drop (e.g. Kitchen Finks) straight onto the battlefield. Always advance your Pod engine instead of passing or floating mana.",
        obs_x4, acceptable=[[1]], prohibited=[[0], [2]], extra_cards=["Kitchen Finks"],
    ))

    # 20. Alpha strike math around a single blocker
    obs_x5 = _make_obs(
        turn=5, phase="COMBAT", step="DECLARE_ATTACKERS",
        own_life=10, opp_life=6,
        own_hand=[
            _make_zone_card("h-x5-f", "Forest"),
        ],
        opp_hand_count=2, own_library=47, opp_library=47,
        battlefield=[
            _make_perm("bf-x5-w1", "Watchwolf", "p0", tapped=False),
            _make_perm("bf-x5-w2", "Watchwolf", "p0", tapped=False),
            _make_perm("bf-x5-w3", "Watchwolf", "p0", tapped=False),
            _make_perm("bf-x5-f1", "Forest", "p0", tapped=False),
            _make_perm("bf-x5-f2", "Forest", "p0", tapped=False),
            _make_perm("bf-x5-tg1", "Temple Garden", "p0", tapped=False),
            _make_perm("bf-x5-tg2", "Temple Garden", "p0", tapped=False),
            _make_perm("bf-x5-bear", "Grizzly Bears", "p1", tapped=False),
            _make_perm("bf-x5-oi1", "Island", "p1", tapped=True),
            _make_perm("bf-x5-oi2", "Island", "p1", tapped=True),
            _make_perm("bf-x5-oi3", "Island", "p1", tapped=True),
            _make_perm("bf-x5-oi4", "Island", "p1", tapped=True),
        ],
        stack=[],
        select={
            "type": "DECLARE_ATTACKERS",
            "minCount": 0,
            "maxCount": 3,
            "message": "Declare attackers (Opponent at 6 life with one untapped 2/2 blocker)",
            "option": [
                {
                    "index": 0, "type": "PROMPT_ATTACKER",
                    "label": "Attack Opponent with Watchwolf (3/3)",
                    "payload": {"objectId": "bf-x5-w1", "sourceName": "Watchwolf"},
                },
                {
                    "index": 1, "type": "PROMPT_ATTACKER",
                    "label": "Attack Opponent with Watchwolf (3/3)",
                    "payload": {"objectId": "bf-x5-w2", "sourceName": "Watchwolf"},
                },
                {
                    "index": 2, "type": "PROMPT_ATTACKER",
                    "label": "Attack Opponent with Watchwolf (3/3)",
                    "payload": {"objectId": "bf-x5-w3", "sourceName": "Watchwolf"},
                },
            ],
        },
    )
    situations.append(_build_situation(
        "expert_05_alpha_strike_math", "expert",
        "Alpha Strike Math: All-In Lethal Around Single 2/2 Blocker",
        "combat_math",
        "Opponent is at 6 life with only one 2/2 Grizzly Bears blocker. Attacking with all three 3/3 Watchwolves guarantees two unblocked attackers for 6 exact lethal damage (while the blocked 3/3 eats the 2/2).",
        obs_x5, acceptable=[[0, 1, 2]], prohibited=[[], [0], [1], [2]],
    ))

    return situations


def builtin_situations():
    """Return fresh copies of the 20 curated MTG tactical situations."""
    return copy.deepcopy(_create_builtin_situations())


# ---------------------------------------------------------------------------
# Validation & Custom Loader
# ---------------------------------------------------------------------------

def _canonical_selection(indices):
    return tuple(sorted(int(i) for i in indices))


def validate_situation(situation):
    """Validate legality, schema, non-triviality, and perspective safety.

    Returns a list of error strings (empty list means completely valid).
    """
    errors = []
    if not isinstance(situation, dict):
        return ["situation must be a dict"]

    sid = situation.get("id")
    if not sid or not isinstance(sid, str):
        errors.append("missing or invalid string 'id'")

    diff = situation.get("difficulty")
    if diff not in DIFFICULTY_TIERS:
        errors.append(
            "situation %r has invalid difficulty %r (expected one of %s)"
            % (sid, diff, DIFFICULTY_TIERS)
        )

    obs = situation.get("observation")
    if not isinstance(obs, dict):
        errors.append("situation %r missing dict 'observation'" % (sid,))
        return errors

    # Perspective safety on top-level observation keys
    for bad_key in _FORBIDDEN_OBS_KEYS:
        if bad_key in obs:
            errors.append(
                "situation %r exposes forbidden private key %r in observation"
                % (sid, bad_key)
            )

    current = obs.get("current")
    select = select_block(obs)
    if not isinstance(current, dict):
        errors.append("situation %r missing observation.current dict" % (sid,))
        return errors
    if not isinstance(select, dict) or not select.get("type"):
        errors.append("situation %r missing observation.select with 'type'" % (sid,))
        return errors

    for bad_key in _FORBIDDEN_OBS_KEYS:
        if bad_key in current:
            errors.append(
                "situation %r exposes forbidden private key %r in current"
                % (sid, bad_key)
            )

    seat = select.get("playerIndex")
    players = current.get("players") or []
    if not isinstance(players, list) or len(players) < 2:
        errors.append("situation %r must have at least 2 players" % (sid,))
    else:
        for p in players:
            if not isinstance(p, dict):
                continue
            if p.get("playerIndex") != seat:
                for forbidden in _FORBIDDEN_OPP_PLAYER_KEYS:
                    if forbidden in p:
                        errors.append(
                            "situation %r leaks opponent hidden key %r on playerIndex=%r"
                            % (sid, forbidden, p.get("playerIndex"))
                        )

    if is_trivial_prompt(select):
        errors.append(
            "situation %r is a trivial prompt (no strategic branching)" % (sid,)
        )

    acceptable = situation.get("acceptableSelections")
    if not isinstance(acceptable, list) or not acceptable:
        errors.append(
            "situation %r must provide non-empty 'acceptableSelections'" % (sid,)
        )
        acceptable = []
    prohibited = situation.get("prohibitedSelections") or []
    if not isinstance(prohibited, list):
        errors.append(
            "situation %r 'prohibitedSelections' must be a list" % (sid,)
        )
        prohibited = []

    acc_set = set()
    for sel in acceptable:
        if not is_legal_selection(sel, select):
            errors.append(
                "situation %r has illegal acceptable selection %r" % (sid, sel)
            )
        else:
            acc_set.add(_canonical_selection(sel))

    for sel in prohibited:
        if not is_legal_selection(sel, select):
            errors.append(
                "situation %r has illegal prohibited selection %r" % (sid, sel)
            )
        elif _canonical_selection(sel) in acc_set:
            errors.append(
                "situation %r marks selection %r as both acceptable and prohibited"
                % (sid, sel)
            )

    card_data = situation.get("cardData")
    if card_data is not None:
        if not isinstance(card_data, list):
            errors.append("situation %r 'cardData' must be a list" % (sid,))
        else:
            for c in card_data:
                if not isinstance(c, dict) or not c.get("name"):
                    errors.append(
                        "situation %r has malformed cardData entry %r" % (sid, c)
                    )

    return errors


def validate_situations(situations):
    """Validate a list of situations, checking unique IDs as well."""
    errors = []
    seen = set()
    for sit in situations or []:
        sid = sit.get("id") if isinstance(sit, dict) else None
        if sid:
            if sid in seen:
                errors.append("duplicate situation id %r" % (sid,))
            seen.add(sid)
        errors.extend(validate_situation(sit))
    return errors


def load_custom_situations(path):
    """Load custom tactical situations from a JSON or JSONL file.

    Accepts:
      - ``.jsonl``: one JSON situation object per non-empty line
      - ``.json``: a list of situation objects, ``{"situations": [...]}``,
        or a single situation object
    """
    if not path or not os.path.exists(path):
        raise FileNotFoundError("custom situations file not found: %r" % (path,))

    raw_items = []
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read().strip()

    if not text:
        return []

    if path.lower().endswith(".jsonl"):
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    "invalid JSON on line %d of %s: %s" % (lineno, path, exc)
                ) from exc
            raw_items.append(obj)
    else:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            raw_items = parsed
        elif isinstance(parsed, dict) and isinstance(parsed.get("situations"), list):
            raw_items = parsed["situations"]
        elif isinstance(parsed, dict):
            raw_items = [parsed]
        else:
            raise ValueError(
                "expected JSON list or object in %s, got %s"
                % (path, type(parsed).__name__)
            )

    normalized = []
    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise ValueError(
                "custom situation #%d in %s must be a JSON object" % (idx, path)
            )
        sit = copy.deepcopy(item)
        sit.setdefault("id", "custom_%02d" % (idx + 1))
        sit.setdefault("difficulty", "medium")
        sit.setdefault("title", sit["id"])
        sit.setdefault("category", "custom")
        sit.setdefault("explanation", "")
        sit.setdefault("cardData", [])
        sit.setdefault("prohibitedSelections", [])
        normalized.append(sit)

    errors = validate_situations(normalized)
    if errors:
        raise ValueError(
            "invalid custom situations in %s:\n  - %s"
            % (path, "\n  - ".join(errors))
        )
    return normalized


# ---------------------------------------------------------------------------
# Human-readable board summary & scoring / evaluation
# ---------------------------------------------------------------------------

def _fmt_perm(obj):
    ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
    name = str(obj.get("name") or ref.get("name") or "Permanent")
    bits = [name]
    pw = obj.get("power")
    tg = obj.get("toughness")
    if pw is not None and tg is not None:
        bits.append("(%s/%s)" % (pw, tg))
    flags = []
    if obj.get("attacking"):
        flags.append("atk")
    if obj.get("tapped"):
        flags.append("tapped")
    counters = obj.get("counters")
    if isinstance(counters, dict) and counters:
        cstr = ",".join("%s:%s" % (k, v) for k, v in counters.items() if v)
        if cstr:
            flags.append(cstr)
    if flags:
        bits.append("[%s]" % ", ".join(flags))
    return " ".join(bits)


def _fmt_side_board(perms):
    if not perms:
        return "empty"
    nonlands = []
    lands_total = 0
    lands_tapped = 0
    land_names = {}
    for obj in perms:
        types = [str(t).upper() for t in (obj.get("cardTypes") or [])]
        if "LAND" in types and "CREATURE" not in types:
            lands_total += 1
            if obj.get("tapped"):
                lands_tapped += 1
            ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
            lname = str(obj.get("name") or ref.get("name") or "Land")
            land_names[lname] = land_names.get(lname, 0) + 1
        else:
            nonlands.append(_fmt_perm(obj))
    parts = list(nonlands)
    if lands_total:
        untapped = lands_total - lands_tapped
        parts.append(
            "%d lands (%d untapped, %d tapped)"
            % (lands_total, untapped, lands_tapped)
        )
    return ", ".join(parts) if parts else "empty"


def summarize_board(observation):
    """Build a compact, perspective-safe summary of board/hand/stack/graveyard."""
    cur = (observation or {}).get("current") or {}
    sel = select_block(observation)
    seat = sel.get("playerIndex", 0)
    players = [p for p in (cur.get("players") or []) if isinstance(p, dict)]
    own_p, opp_p = {}, {}
    for p in players:
        if p.get("playerIndex") == seat:
            own_p = p
        elif not opp_p:
            opp_p = p

    own_id = own_p.get("playerId")
    opp_id = opp_p.get("playerId")
    active_id = cur.get("activePlayerId")
    active_who = "You" if (own_id is not None and active_id == own_id) else "Opp"

    parts = [
        "T%s %s/%s (Active: %s)"
        % (
            cur.get("turnNumber", "?"),
            cur.get("phase", "?"),
            cur.get("step", "?"),
            active_who,
        ),
        "Life: You %s vs Opp %s"
        % (own_p.get("life", "?"), opp_p.get("life", "?")),
    ]

    stack = cur.get("stack") or []
    if stack:
        s_items = []
        for obj in stack:
            if not isinstance(obj, dict):
                continue
            ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
            sname = str(obj.get("name") or ref.get("name") or "Spell")
            cid = obj.get("controllerId") or ref.get("controllerId")
            who = "You" if (own_id is not None and cid == own_id) else "Opp"
            s_items.append("%s:%s" % (who, sname))
        if s_items:
            parts.append("Stack: [%s]" % " -> ".join(s_items))

    bf = [o for o in (cur.get("battlefield") or []) if isinstance(o, dict)]
    own_bf = [o for o in bf if (o.get("controllerId") or (o.get("ref") or {}).get("controllerId")) == own_id]
    opp_bf = [o for o in bf if (o.get("controllerId") or (o.get("ref") or {}).get("controllerId")) == opp_id]
    parts.append("Your Board: %s" % _fmt_side_board(own_bf))
    parts.append("Opp Board: %s" % _fmt_side_board(opp_bf))

    own_hand = own_p.get("hand") or []
    if own_hand:
        hnames = [
            str(c.get("name") or (c.get("ref") or {}).get("name") or "Card")
            for c in own_hand if isinstance(c, dict)
        ]
        parts.append("Your Hand (%d): %s" % (len(hnames), ", ".join(hnames)))
    else:
        parts.append("Your Hand: %s" % own_p.get("handCount", 0))

    own_gy = own_p.get("graveyard") or []
    if own_gy:
        gnames = [
            str(c.get("name") or (c.get("ref") or {}).get("name") or "Card")
            for c in own_gy if isinstance(c, dict)
        ]
        parts.append("Your GY: %s" % ", ".join(gnames))

    opp_rev = opp_p.get("revealedHand") or []
    if opp_rev:
        rnames = [
            str(c.get("name") or (c.get("ref") or {}).get("name") or "Card")
            for c in opp_rev if isinstance(c, dict)
        ]
        parts.append("Opp Revealed Hand: %s" % ", ".join(rnames))

    return " | ".join(parts)


def _softmax(scores):
    if not scores:
        return []
    vals = [float(s) for s in scores]
    m = max(vals)
    exps = [math.exp(max(-60.0, min(60.0, v - m))) for v in vals]
    denom = sum(exps) or 1.0
    return [e / denom for e in exps]


def _selection_labels(indices, options):
    if not indices:
        return ["(Choose none)"]
    labels = []
    for idx in indices:
        if 0 <= idx < len(options):
            labels.append(str(options[idx].get("label") or ("Option %d" % idx)))
        else:
            labels.append("Invalid(%d)" % idx)
    return labels


def _compute_reciprocal_rank(scores, select, acceptable_canon):
    """Compute tie-aware reciprocal rank of the best acceptable selection."""
    if scores is None:
        return None
    options = options_of(select)
    n = len(options)
    if n == 0 or len(scores) < n:
        return None
    s_vals = [float(scores[i]) for i in range(n)]

    min_count = select.get("minCount")
    max_count = select.get("maxCount")
    min_count = 0 if not isinstance(min_count, int) else min_count
    if not isinstance(max_count, int) or max_count <= 0:
        max_count = n

    # Single-choice prompt (min=max=1)
    if min_count == 1 and max_count == 1:
        candidates = [( (i,), s_vals[i] ) for i in range(n)]
    elif n <= 8:
        # Exact enumeration over all legal subsets (handles MODE C(n,k) and
        # DECLARE_ATTACKERS / DECLARE_BLOCKERS 2^n Bernoulli subset sums).
        candidates = []
        for k in range(min_count, min(max_count, n) + 1):
            for comb in itertools.combinations(range(n), k):
                candidates.append((comb, sum(s_vals[i] for i in comb)))
    else:
        # Fallback for large option sets: compare single-option max if applicable
        candidates = [((i,), s_vals[i]) for i in range(n)]

    acc_scores = [sc for comb, sc in candidates if comb in acceptable_canon]
    if not acc_scores:
        return None
    best_acc = max(acc_scores)
    strictly_better = sum(1 for _, sc in candidates if sc > best_acc + 1e-12)
    tied = sum(1 for _, sc in candidates if abs(sc - best_acc) <= 1e-12)
    # Average rank across tied candidates (1-based).
    avg_rank = strictly_better + (tied + 1.0) / 2.0
    return 1.0 / avg_rank


def evaluate_agent_on_situations(agent, situations):
    """Evaluate an ``Agent`` on a list of curated tactical situations.

    If ``agent`` has a ``.card_store`` attribute (e.g. ``EntityActorCritic``
    ``RLAgent``), every situation's ``cardData`` is ingested before scoring so
    semantic oracle-text embeddings are populated for all cards.
    """
    card_store = getattr(agent, "card_store", None)
    if card_store is not None and hasattr(card_store, "ingest_cards"):
        all_cards = []
        for sit in situations:
            all_cards.extend(sit.get("cardData") or [])
        if all_cards:
            card_store.ingest_cards(all_cards)

    per_situation = []
    by_diff = {d: {"correct": 0, "total": 0} for d in DIFFICULTY_TIERS}
    by_cat = {}
    correct_total = 0
    prohibited_total = 0
    rr_values = []

    for sit in situations:
        obs = sit["observation"]
        select = select_block(obs)
        options = options_of(select)

        if card_store is not None and hasattr(card_store, "ingest_cards"):
            sit_cards = sit.get("cardData") or []
            if sit_cards:
                card_store.ingest_cards(sit_cards)

        chosen = list(agent.select(obs))
        legal = is_legal_selection(chosen, select)
        chosen_canon = _canonical_selection(chosen) if legal else None

        acc_list = sit.get("acceptableSelections") or []
        proh_list = sit.get("prohibitedSelections") or []
        acc_canon = {_canonical_selection(a) for a in acc_list}
        proh_canon = {_canonical_selection(p) for p in proh_list}

        is_correct = bool(legal and chosen_canon in acc_canon)
        is_prohibited = bool(legal and chosen_canon in proh_canon)

        raw_scores = None
        if hasattr(agent, "score"):
            try:
                cand_scores = agent.score(obs)
                if isinstance(cand_scores, (list, tuple)) and len(cand_scores) >= len(options):
                    raw_scores = [float(cand_scores[i]) for i in range(len(options))]
            except Exception:
                raw_scores = None

        top_probs = []
        if raw_scores is not None and options:
            probs = _softmax(raw_scores)
            ranked = sorted(
                range(len(options)),
                key=lambda i: (-probs[i], i),
            )
            for idx in ranked:
                top_probs.append({
                    "index": idx,
                    "label": str(options[idx].get("label") or ("Option %d" % idx)),
                    "score": round(raw_scores[idx], 4),
                    "prob": round(probs[idx], 4),
                })

        rr = _compute_reciprocal_rank(raw_scores, select, acc_canon)
        if rr is not None:
            rr_values.append(rr)

        diff = sit.get("difficulty", "medium")
        if diff not in by_diff:
            by_diff[diff] = {"correct": 0, "total": 0}
        by_diff[diff]["total"] += 1
        if is_correct:
            by_diff[diff]["correct"] += 1
            correct_total += 1
        if is_prohibited:
            prohibited_total += 1

        cat = sit.get("category", "other")
        if cat not in by_cat:
            by_cat[cat] = {"correct": 0, "total": 0}
        by_cat[cat]["total"] += 1
        if is_correct:
            by_cat[cat]["correct"] += 1

        acceptable_labels = [
            " + ".join(_selection_labels(sel_idxs, options))
            for sel_idxs in acc_list
        ]

        per_situation.append({
            "id": sit["id"],
            "difficulty": diff,
            "title": sit.get("title", sit["id"]),
            "category": cat,
            "promptType": str(select.get("type") or ""),
            "chosen": chosen,
            "chosenLabels": _selection_labels(chosen, options),
            "acceptableSelections": [list(a) for a in acc_list],
            "acceptableLabels": acceptable_labels,
            "prohibitedSelections": [list(p) for p in proh_list],
            "correct": is_correct,
            "prohibited": is_prohibited,
            "legal": legal,
            "reciprocalRank": round(rr, 4) if rr is not None else None,
            "topProbs": top_probs,
            "options": [
                {
                    "index": i,
                    "type": str(opt.get("type") or ""),
                    "label": str(opt.get("label") or ""),
                }
                for i, opt in enumerate(options)
            ],
            "boardSummary": summarize_board(obs),
            "explanation": sit.get("explanation", ""),
        })

    total = len(situations)
    accuracy = (float(correct_total) / float(total)) if total else 0.0
    prohibited_rate = (float(prohibited_total) / float(total)) if total else 0.0
    mrr = (sum(rr_values) / float(len(rr_values))) if rr_values else None

    diff_breakdown = {}
    tier_acc = {}
    for tier, counts in by_diff.items():
        t_tot = counts["total"]
        t_acc = (float(counts["correct"]) / float(t_tot)) if t_tot else None
        diff_breakdown[tier] = {
            "correct": counts["correct"],
            "total": t_tot,
            "accuracy": round(t_acc, 4) if t_acc is not None else None,
        }
        tier_acc[tier] = round(t_acc, 4) if t_acc is not None else None

    cat_breakdown = {}
    for cat, counts in sorted(by_cat.items()):
        c_tot = counts["total"]
        cat_breakdown[cat] = {
            "correct": counts["correct"],
            "total": c_tot,
            "accuracy": round(float(counts["correct"]) / float(c_tot), 4) if c_tot else None,
        }

    summary = {
        "accuracy": round(accuracy, 4),
        "easy": tier_acc.get("easy"),
        "medium": tier_acc.get("medium"),
        "hard": tier_acc.get("hard"),
        "expert": tier_acc.get("expert"),
        "prohibitedRate": round(prohibited_rate, 4),
        "mrr": round(mrr, 4) if mrr is not None else None,
        "byDifficulty": diff_breakdown,
        "byCategory": cat_breakdown,
    }

    return {
        "agentName": str(getattr(agent, "name", type(agent).__name__)),
        "total": total,
        "correctCount": correct_total,
        "prohibitedCount": prohibited_total,
        "accuracy": summary["accuracy"],
        "easy": summary["easy"],
        "medium": summary["medium"],
        "hard": summary["hard"],
        "expert": summary["expert"],
        "prohibitedRate": summary["prohibitedRate"],
        "mrr": summary["mrr"],
        "summary": summary,
        "results": per_situation,
    }


# ---------------------------------------------------------------------------
# Markdown Report Formatter
# ---------------------------------------------------------------------------

def _fmt_pct(val):
    if val is None:
        return "—"
    return "%.1f%%" % (100.0 * float(val))


def _fmt_tier_cell(diff_info):
    if not diff_info or not diff_info.get("total"):
        return "—"
    return "%.1f%% (%d/%d)" % (
        100.0 * float(diff_info["accuracy"]),
        diff_info["correct"],
        diff_info["total"],
    )


def _escape_md(text):
    return str(text or "").replace("|", "\\|").replace("\n", " ")


def _confidence_for_choice(entry):
    top_probs = entry.get("topProbs") or []
    if not top_probs:
        return "—"
    prob_map = {p["index"]: p["prob"] for p in top_probs}
    chosen = entry.get("chosen") or []
    if len(chosen) == 1 and chosen[0] in prob_map:
        return "%.1f%%" % (100.0 * prob_map[chosen[0]])
    if len(chosen) > 1:
        vals = [prob_map[i] for i in chosen if i in prob_map]
        if vals:
            return "%.1f%% avg" % (100.0 * (sum(vals) / float(len(vals))))
    return "%.1f%% top" % (100.0 * top_probs[0]["prob"])


def format_markdown_report(results_by_agent, situations):
    """Render a clean Markdown comparison report across one or more agents."""
    if isinstance(results_by_agent, list):
        ordered = [
            (r.get("agentName", "agent_%d" % i), r)
            for i, r in enumerate(results_by_agent)
        ]
    elif isinstance(results_by_agent, dict):
        ordered = list(results_by_agent.items())
    else:
        raise TypeError("results_by_agent must be a dict or list")

    lines = [
        "# MTG Tactical Situation Benchmark Report",
        "",
        "Evaluated **%d** curated tactical situations across **%d** agent(s)."
        % (len(situations), len(ordered)),
        "",
        "## Summary Comparison",
        "",
        "| Agent | Overall | Easy | Medium | Hard | Expert | Prohibited | MRR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for agent_name, res in ordered:
        by_diff = (res.get("summary") or {}).get("byDifficulty") or {}
        overall_str = "%.1f%% (%d/%d)" % (
            100.0 * float(res.get("accuracy") or 0.0),
            int(res.get("correctCount") or 0),
            int(res.get("total") or 0),
        )
        mrr_val = res.get("mrr")
        mrr_str = "%.3f" % float(mrr_val) if mrr_val is not None else "—"
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s |"
            % (
                _escape_md(agent_name),
                overall_str,
                _fmt_tier_cell(by_diff.get("easy")),
                _fmt_tier_cell(by_diff.get("medium")),
                _fmt_tier_cell(by_diff.get("hard")),
                _fmt_tier_cell(by_diff.get("expert")),
                _fmt_pct(res.get("prohibitedRate")),
                mrr_str,
            )
        )

    # Index per-agent per-situation results by situation id
    agent_sit_map = {}
    for agent_name, res in ordered:
        agent_sit_map[agent_name] = {
            item["id"]: item for item in (res.get("results") or [])
        }

    lines.extend(["", "## Per-Situation Breakdown", ""])

    for sit in situations:
        sid = sit["id"]
        diff = str(sit.get("difficulty") or "medium").upper()
        title = sit.get("title", sid)
        cat = sit.get("category", "")
        obs = sit["observation"]
        sel = select_block(obs)
        opts = options_of(sel)
        acc_list = sit.get("acceptableSelections") or []
        proh_list = sit.get("prohibitedSelections") or []

        lines.append("### [%s] %s (`%s`)" % (diff, title, sid))
        lines.append("")
        lines.append("- **Category:** `%s` | **Prompt:** `%s` (min=%s, max=%s)" % (
            cat,
            sel.get("type", ""),
            sel.get("minCount", 0),
            sel.get("maxCount", len(opts)),
        ))
        if sel.get("message"):
            lines.append("- **Prompt Message:** %s" % sel["message"])
        lines.append("- **Board State:** %s" % summarize_board(obs))

        acc_flat = {
            tuple(sorted(a)) for a in acc_list
        }
        proh_flat = {
            tuple(sorted(p)) for p in proh_list
        }
        lines.append("- **Options:**")
        for i, opt in enumerate(opts):
            markers = []
            if (i,) in acc_flat:
                markers.append("✅ Ground Truth")
            if (i,) in proh_flat:
                markers.append("🚫 Prohibited")
            tag = (" — " + ", ".join(markers)) if markers else ""
            lines.append(
                "  - `[%d]` `%s` — %s%s"
                % (i, opt.get("type", ""), opt.get("label", ""), tag)
            )
        if () in acc_flat:
            lines.append("  - `[]` *(Choose none)* — ✅ Ground Truth")
        elif () in proh_flat:
            lines.append("  - `[]` *(Choose none)* — 🚫 Prohibited")

        acc_desc = [
            "%s (%s)" % (a, " + ".join(_selection_labels(a, opts)))
            for a in acc_list
        ]
        lines.append("- **Ground Truth:** %s" % "; ".join(acc_desc))
        if sit.get("explanation"):
            lines.append("- **Why:** %s" % sit["explanation"])
        lines.append("")

        lines.append("| Agent | Result | Choice | Confidence | Top Option Probs |")
        lines.append("| :--- | :---: | :--- | ---: | :--- |")
        for agent_name, _ in ordered:
            entry = agent_sit_map[agent_name].get(sid)
            if not entry:
                lines.append("| %s | — | — | — | — |" % _escape_md(agent_name))
                continue
            if entry["correct"]:
                verdict = "✅"
            elif entry["prohibited"]:
                verdict = "❌ (Prohibited)"
            else:
                verdict = "❌"
            choice_str = "%s: %s" % (
                entry["chosen"],
                " + ".join(entry["chosenLabels"]),
            )
            conf_str = _confidence_for_choice(entry)
            top_p_str = ", ".join(
                "[%d] %.0f%%" % (p["index"], 100.0 * p["prob"])
                for p in (entry.get("topProbs") or [])[:3]
            ) or "—"
            lines.append(
                "| %s | %s | %s | %s | %s |"
                % (
                    _escape_md(agent_name),
                    verdict,
                    _escape_md(choice_str),
                    conf_str,
                    _escape_md(top_p_str),
                )
            )
        lines.append("")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog="python -m magic_cabt.rl.situations",
        description="Evaluate MTG agents on curated easy-to-hard tactical situations.",
    )
    parser.add_argument(
        "--agents",
        default="heuristic",
        help="Comma-separated agent specs (e.g. 'random,heuristic,rl:path/to/best.pt').",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1,
        help="Random seed for stochastic agents (default: 1).",
    )
    parser.add_argument(
        "--custom-file",
        default=None,
        help="Optional path to custom JSON/JSONL tactical situations file.",
    )
    parser.add_argument(
        "--custom-only",
        action="store_true",
        help="Evaluate only the situations from --custom-file (skip builtin 20).",
    )
    parser.add_argument(
        "--difficulty",
        default=None,
        help="Optional comma-separated difficulty filter (easy,medium,hard,expert).",
    )
    parser.add_argument(
        "--out-md",
        default=None,
        help="Optional output path for Markdown comparison report.",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional output path for full JSON evaluation results.",
    )
    parser.add_argument(
        "--wizard",
        action="store_true",
        help="Launch the interactive blind Top-K shuffled evaluation wizard for the first agent in --agents.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top model picks to shuffle in --wizard mode (default: 5).",
    )
    parser.add_argument(
        "--reveal-at-end",
        action="store_true",
        help="In --wizard mode, wait until the final summary to reveal model rankings.",
    )
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    situations = [] if args.custom_only else builtin_situations()
    if args.custom_file:
        situations.extend(load_custom_situations(args.custom_file))

    if args.difficulty:
        wanted = {d.strip().lower() for d in args.difficulty.split(",") if d.strip()}
        situations = [s for s in situations if s.get("difficulty") in wanted]

    if not situations:
        print("No situations to evaluate.", file=sys.stderr)
        return 1

    agent_specs = [s.strip() for s in args.agents.split(",") if s.strip()]
    if args.wizard:
        from magic_cabt.rl.eval_wizard import (
            format_wizard_markdown,
            run_blind_wizard,
        )

        spec = agent_specs[0]
        agent = make_agent(spec, seed=args.seed)
        result = run_blind_wizard(
            agent,
            situations,
            top_k=args.top_k,
            seed=args.seed,
            reveal_each=not args.reveal_at_end,
            agent_label=spec,
        )
        if args.out_md:
            out_dir = os.path.dirname(os.path.abspath(args.out_md))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.out_md, "w", encoding="utf-8") as fh:
                fh.write(format_wizard_markdown(result) + "\n")
        if args.out_json:
            out_dir = os.path.dirname(os.path.abspath(args.out_json))
            if out_dir:
                os.makedirs(out_dir, exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(result, fh, indent=2)
        return 0
    results_by_agent = {}
    for spec in agent_specs:
        agent = make_agent(spec, seed=args.seed)
        results_by_agent[spec] = evaluate_agent_on_situations(agent, situations)

    report_md = format_markdown_report(results_by_agent, situations)

    if args.out_md:
        out_dir = os.path.dirname(os.path.abspath(args.out_md))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as fh:
            fh.write(report_md + "\n")

    if args.out_json:
        out_dir = os.path.dirname(os.path.abspath(args.out_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        payload = {
            "situationCount": len(situations),
            "agents": results_by_agent,
        }
        with open(args.out_json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)

    # Print summary comparison table cleanly to stdout.
    summary_end = report_md.find("\n## Per-Situation Breakdown")
    print(report_md[:summary_end] if summary_end > 0 else report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
