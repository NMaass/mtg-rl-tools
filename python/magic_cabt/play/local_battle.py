"""One-command local interactive play & spectator battle CLI for MTG CABT.

Supports two local workflows using XMage directly via ``CabtBridge`` (with
automatic classpath resolution via ``_default_classpath()``):

1. **Interactive Human vs Bot (``--human``):**
       python -m magic_cabt.play.local_battle --human \\
           --deck0 examples/causal_benchmark/mono_red_aggro.txt \\
           --deck1 examples/causal_benchmark/dimir_midrange.txt \\
           --agent1 search:target/rl/model.pt \\
           --coach target/rl/model.pt \\
           --record-replay target/replays/human_game.jsonl

   Auto-skips forced 1-option prompts and mana-only ``PRIORITY`` windows
   (MTG Arena style), renders a clean terminal HUD (turn/phase/step, life
   totals, both battlefields with P/T & tapped status, stack, graveyard,
   hand, and numbered options), prints optional ``--coach`` AI top-3 plays,
   and optionally records a standard CABT JSONL replay.

2. **Spectator Bot vs Bot + Optional HD MP4 Video (``--watch``):**
       python -m magic_cabt.play.local_battle --watch \\
           --deck0 examples/causal_benchmark/mono_red_aggro.txt \\
           --deck1 examples/causal_benchmark/dimir_midrange.txt \\
           --agent0 search:target/rl/model.pt --agent1 heuristic \\
           --games 3 --render-video target/videos/battle.mp4
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
import os
import tempfile

from magic_cabt.agents.base import (
    Agent,
    is_legal_selection,
    make_agent,
    options_of,
    select_block,
)
from magic_cabt.eval.play import (
    DEFAULT_PLAYER_NAMES,
    _GameRecordWriter,
    _winner_seat,
    play_game,
    resolve_acting_seat,
)
from magic_cabt.play.human_vs_agent import parse_selection
from magic_cabt.protocol import CabtBridge, CabtGameError, load_decklist
from magic_cabt.rl.ppo import auto_pay_mana_selection, trivial_prompt_selection
from magic_cabt.rl.train_ppo import _default_classpath

__all__ = [
    "InteractiveHumanAgent",
    "build_parser",
    "format_coach_advice",
    "format_hud",
    "load_coach_agent",
    "main",
    "play_human_game",
    "resolve_agent",
    "watch_battle",
]


def _default_input(prompt):
    return input(prompt)


def _deck_label(path, fallback):
    if not path:
        return fallback
    stem = os.path.splitext(os.path.basename(str(path)))[0].strip()
    return stem or fallback


def _distinct_player_names(name0, name1):
    n0 = str(name0 or "P0").strip() or "P0"
    n1 = str(name1 or "P1").strip() or "P1"
    if n0 == n1:
        return (n0 + " (P0)", n1 + " (P1)")
    return (n0, n1)


def resolve_agent(spec, seed=None, causal_weight=0.35, top_k=4, device="cpu"):
    """Resolve an agent spec (``heuristic``, ``random``, ``first``, ``rl:<ckpt>``,
    or ``search:<ckpt>``) or pass through an existing ``Agent`` instance."""
    if isinstance(spec, Agent):
        return spec
    if not isinstance(spec, str) or not spec.strip():
        raise ValueError("agent spec must be a non-empty string or Agent instance")
    spec = spec.strip()
    if spec.startswith("search:"):
        from magic_cabt.rl.search_agent import load_search_agent

        return load_search_agent(
            spec[7:],
            causal_weight=causal_weight,
            top_k=top_k,
            device=device,
            seed=seed,
        )
    if spec.startswith("rl:"):
        from magic_cabt.rl.ppo import load_rl_agent

        return load_rl_agent(spec[3:], device=device, seed=seed)
    return make_agent(spec, seed=seed)


def load_coach_agent(coach_spec, causal_weight=0.35, top_k=4, device="cpu"):
    """Load an RL/Search checkpoint as a ``LookaheadRLAgent`` for coaching."""
    if coach_spec is None:
        return None
    if hasattr(coach_spec, "explain_decision"):
        return coach_spec
    path = str(coach_spec).strip()
    if path.startswith("search:"):
        path = path[7:]
    elif path.startswith("rl:"):
        path = path[3:]
    from magic_cabt.rl.search_agent import load_search_agent

    return load_search_agent(
        path,
        causal_weight=causal_weight,
        top_k=max(3, int(top_k)),
        device=device,
    )


def _card_name(obj, default="Card"):
    if not isinstance(obj, dict):
        return str(obj or default)
    ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
    return str(obj.get("name") or ref.get("name") or default)


def _object_controller(obj):
    if not isinstance(obj, dict):
        return None
    ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
    return obj.get("controllerId") or ref.get("controllerId")


def _object_owner(obj):
    if not isinstance(obj, dict):
        return None
    ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
    return obj.get("ownerId") or ref.get("ownerId") or _object_controller(obj)


def _format_battlefield_side(battlefield, controller_id):
    """Format one player's battlefield (non-lands with P/T & tapped, grouped lands)."""
    nonlands = []
    lands = []
    for obj in battlefield or []:
        if not isinstance(obj, dict):
            continue
        if controller_id is not None and _object_controller(obj) != controller_id:
            continue
        name = _card_name(obj, "Permanent")
        types = [str(t).upper() for t in (obj.get("cardTypes") or [])]
        tapped = bool(obj.get("tapped"))
        if "LAND" in types and "CREATURE" not in types:
            lands.append((name, tapped))
        else:
            parts = [name]
            if "CREATURE" in types:
                pw = obj.get("power")
                tg = obj.get("toughness")
                if pw is not None or tg is not None:
                    parts.append("(%s/%s)" % (pw if pw is not None else "?", tg if tg is not None else "?"))
            counters = obj.get("counters") or {}
            if isinstance(counters, dict) and counters:
                ct = ",".join("%s:%s" % (k, v) for k, v in sorted(counters.items()))
                parts.append("[%s]" % ct)
            if tapped:
                parts.append("[TAPPED]")
            nonlands.append(" ".join(parts))

    lines = []
    if nonlands:
        lines.append("    Permanents: " + ", ".join(nonlands))
    else:
        lines.append("    Permanents: (none)")

    if lands:
        counts = Counter()
        tapped_counts = Counter()
        for lname, is_tapped in lands:
            counts[lname] += 1
            if is_tapped:
                tapped_counts[lname] += 1
        land_chips = []
        for lname, cnt in sorted(counts.items()):
            tcnt = tapped_counts[lname]
            if cnt > 1:
                suffix = " (%d tapped)" % tcnt if tcnt else ""
                land_chips.append("%s x%d%s" % (lname, cnt, suffix))
            else:
                suffix = " [TAPPED]" if tcnt else ""
                land_chips.append("%s%s" % (lname, suffix))
        lines.append("    Lands (%d): %s" % (len(lands), ", ".join(land_chips)))
    else:
        lines.append("    Lands (0): (none)")
    return lines


def _extract_graveyard_names(player, current):
    gy = (player or {}).get("graveyard")
    if isinstance(gy, list) and gy:
        return [_card_name(c) for c in gy]
    pid = (player or {}).get("playerId")
    top_gy = (current or {}).get("graveyard")
    if isinstance(top_gy, list) and top_gy and pid is not None:
        matched = [
            _card_name(c)
            for c in top_gy
            if isinstance(c, dict) and _object_owner(c) == pid
        ]
        if matched:
            return matched
    return []


def format_hud(observation, seat_name=None):
    """Render a clean, readable terminal HUD for a CABT decision observation.

    Shows Turn/Phase/Step, both life totals, Opponent Battlefield vs Your
    Battlefield (with P/T & tapped status), Stack, Your Graveyard, Your Hand,
    and numbered legal options.
    """
    select = select_block(observation)
    current = (observation or {}).get("current") if isinstance(observation, dict) else {}
    current = current if isinstance(current, dict) else {}
    players = [p for p in (current.get("players") or []) if isinstance(p, dict)]

    acting_idx = select.get("playerIndex")
    own_p = {}
    opp_p = {}
    for p in players:
        if p.get("playerIndex") == acting_idx and not own_p:
            own_p = p
        elif not opp_p:
            opp_p = p
    if not own_p and players:
        own_p = players[0]
        opp_p = players[1] if len(players) > 1 else {}

    own_id = own_p.get("playerId")
    opp_id = opp_p.get("playerId")
    active_id = current.get("activePlayerId")
    active_tag = ""
    if active_id is not None:
        if active_id == own_id:
            active_tag = " | Active: YOU"
        elif active_id == opp_id:
            active_tag = " | Active: OPP"

    turn = current.get("turnNumber", "?")
    phase = current.get("phase") or "?"
    step = current.get("step") or phase

    bar = "=" * 72
    lines = [
        bar,
        "TURN %s | %s / %s%s" % (turn, phase, step, active_tag),
        bar,
    ]

    opp_name = opp_p.get("name") or "Opponent"
    opp_life = opp_p.get("life", "?")
    opp_hand_cnt = opp_p.get("handCount", "?")
    opp_lib_cnt = opp_p.get("libraryCount", "?")
    opp_gy_cnt = opp_p.get("graveyardCount", 0)
    lines.append(
        "OPPONENT (%s): %s life | Hand: %s | Lib: %s | GY: %s"
        % (opp_name, opp_life, opp_hand_cnt, opp_lib_cnt, opp_gy_cnt)
    )
    lines.append("  Opponent Battlefield:")
    lines.extend(_format_battlefield_side(current.get("battlefield"), opp_id))

    # Stack
    stack = current.get("stack") or []
    if stack:
        stack_items = []
        for sobj in reversed(stack):
            sname = _card_name(sobj, "Spell/Ability")
            cid = _object_controller(sobj)
            who = "YOU" if (own_id is not None and cid == own_id) else "OPP"
            stack_items.append("%s (%s)" % (sname, who))
        lines.append("STACK (%d): %s" % (len(stack), " -> ".join(stack_items)))
    else:
        lines.append("STACK: (empty)")

    # Own status & battlefield
    own_name = seat_name or own_p.get("name") or "You"
    own_life = own_p.get("life", "?")
    own_hand_list = own_p.get("hand") if isinstance(own_p.get("hand"), list) else []
    own_hand_cnt = own_p.get("handCount", len(own_hand_list))
    own_lib_cnt = own_p.get("libraryCount", "?")
    own_gy_names = _extract_graveyard_names(own_p, current)
    own_gy_cnt = own_p.get("graveyardCount", len(own_gy_names))

    lines.append(
        "YOU (%s): %s life | Hand: %s | Lib: %s | GY: %s"
        % (own_name, own_life, own_hand_cnt, own_lib_cnt, own_gy_cnt)
    )
    lines.append("  Your Battlefield:")
    lines.extend(_format_battlefield_side(current.get("battlefield"), own_id))

    # Graveyard
    if own_gy_names:
        lines.append(
            "  Your Graveyard (%d): %s"
            % (max(len(own_gy_names), own_gy_cnt if isinstance(own_gy_cnt, int) else 0),
               ", ".join(own_gy_names))
        )
    elif isinstance(own_gy_cnt, int) and own_gy_cnt > 0:
        lines.append("  Your Graveyard (%d): (%d card(s))" % (own_gy_cnt, own_gy_cnt))
    else:
        lines.append("  Your Graveyard (0): (empty)")

    # Hand
    if own_hand_list:
        hand_names = [_card_name(c) for c in own_hand_list]
        lines.append("  Your Hand (%d): %s" % (len(hand_names), ", ".join(hand_names)))
    elif isinstance(own_hand_cnt, int) and own_hand_cnt > 0:
        lines.append("  Your Hand (%d): (%d card(s))" % (own_hand_cnt, own_hand_cnt))
    else:
        lines.append("  Your Hand (0): (empty)")

    # Legal options
    min_c = select.get("minCount")
    max_c = select.get("maxCount")
    prompt_type = select.get("type") or "DECISION"
    msg = select.get("message")
    lines.append("-" * 72)
    header = "OPTIONS [%s] (choose %s..%s):" % (prompt_type, min_c, max_c)
    if msg:
        header += " %s" % msg
    lines.append(header)
    for idx, opt in enumerate(options_of(select)):
        opt_idx = opt.get("index", idx)
        otype = opt.get("type") or ""
        label = opt.get("label") or ""
        if label and label != otype:
            lines.append("  [%s] %s - %s" % (opt_idx, otype, label))
        else:
            lines.append("  [%s] %s" % (opt_idx, otype or label))
    return "\n".join(lines)


def format_coach_advice(explanation, top_n=3):
    """Format a ``LookaheadRLAgent.explain_decision`` dict for terminal coaching."""
    if not isinstance(explanation, dict):
        return ""
    state_v = float(explanation.get("stateValue", 0.0))
    scm_pot = float(explanation.get("scmPotential", 0.0))
    lines = [
        "[COACH] State Value V(s)=%+.3f | Causal Potential Phi(s)=%+.3f"
        % (state_v, scm_pot)
    ]
    opts = explanation.get("options") or []
    for rank, opt in enumerate(opts[: max(1, int(top_n))], start=1):
        idx = opt.get("index")
        idx_tag = "[NONE]" if idx == -1 else "[%s]" % idx
        prob_pct = 100.0 * float(opt.get("policyProb", 0.0))
        c_score = float(opt.get("causalScore", 0.0))
        comb = float(opt.get("combinedScore", 0.0))
        label = opt.get("label") or opt.get("type") or ""
        lines.append(
            "  #%d %s %s  (policy=%.1f%%, causal=%+.3f, score=%+.3f)"
            % (rank, idx_tag, label, prob_pct, c_score, comb)
        )
    return "\n".join(lines)


class InteractiveHumanAgent(Agent):
    """Arena-style interactive terminal human agent with auto-skip & AI coach."""

    name = "human"

    def __init__(
        self,
        input_fn=None,
        output_fn=None,
        coach=None,
        auto_skip_trivial=True,
        auto_pay_mana=False,
        seat_name=None,
        name=None,
    ):
        super(InteractiveHumanAgent, self).__init__(name)
        self._input_fn = input_fn if input_fn is not None else _default_input
        self._output_fn = output_fn if output_fn is not None else print
        self.coach = coach
        self.auto_skip_trivial = bool(auto_skip_trivial)
        self.auto_pay_mana = bool(auto_pay_mana)
        self._seat_name = seat_name
        self.skipped_count = 0
        self.prompted_count = 0

    def _pass_priority_index(self, select):
        for idx, opt in enumerate(options_of(select)):
            if str((opt or {}).get("type") or "") == "PASS_PRIORITY":
                return idx
        return None

    def select(self, observation):
        select = select_block(observation)

        if self.auto_skip_trivial:
            triv = trivial_prompt_selection(select)
            if triv is not None:
                self.skipped_count += 1
                return triv

        if self.auto_pay_mana and select.get("type") == "PAY_MANA":
            sel = auto_pay_mana_selection(select)
            if is_legal_selection(sel, select):
                self.skipped_count += 1
                return sel

        self.prompted_count += 1
        self._output_fn(format_hud(observation, seat_name=self._seat_name))

        if self.coach is not None:
            try:
                explanation = self.coach.explain_decision(observation)
                advice = format_coach_advice(explanation, top_n=3)
                if advice:
                    self._output_fn(advice)
            except Exception as error:
                self._output_fn("[COACH] unavailable: %s" % error)

        while True:
            raw = self._input_fn("Your choice (index / indices, 'p' to pass, blank if optional): ")
            cleaned = str(raw).strip().lower()
            if cleaned in ("p", "pass"):
                pass_idx = self._pass_priority_index(select)
                if pass_idx is not None and is_legal_selection([pass_idx], select):
                    return [pass_idx]
                if is_legal_selection([], select):
                    return []
            try:
                return parse_selection(str(raw), select)
            except ValueError as error:
                self._output_fn("  Invalid input: %s" % error)


def play_human_game(
    bridge,
    deck0,
    deck1,
    human_seat=0,
    opponent_agent="heuristic",
    coach=None,
    input_fn=None,
    output_fn=print,
    record_replay_path=None,
    seed=None,
    max_turns=None,
    player_names=DEFAULT_PLAYER_NAMES,
    auto_skip_trivial=True,
    auto_pay_mana=False,
    causal_weight=0.35,
    top_k=4,
):
    """Run one interactive human-vs-agent game on an already-open ``bridge``."""
    human_seat = int(human_seat)
    if human_seat not in (0, 1):
        raise ValueError("human_seat must be 0 or 1")
    other_seat = 1 - human_seat

    coach_agent = load_coach_agent(
        coach, causal_weight=causal_weight, top_k=top_k
    ) if coach is not None else None
    opp = resolve_agent(
        opponent_agent,
        seed=seed,
        causal_weight=causal_weight,
        top_k=top_k,
    )
    human = InteractiveHumanAgent(
        input_fn=input_fn,
        output_fn=output_fn,
        coach=coach_agent,
        auto_skip_trivial=auto_skip_trivial,
        auto_pay_mana=auto_pay_mana,
        seat_name="%s (seat %d)" % (player_names[human_seat], human_seat),
    )

    agents = [None, None]
    agents[human_seat] = human
    agents[other_seat] = opp

    handle = None
    writer = None
    if record_replay_path:
        parent = os.path.dirname(os.path.abspath(record_replay_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        handle = open(record_replay_path, "w", encoding="utf-8")
        writer = _GameRecordWriter(handle, "human-local-battle")

    try:
        outcome = play_game(
            bridge,
            tuple(agents),
            deck0,
            deck1,
            seed=seed,
            max_turns=max_turns,
            player_names=player_names,
            record_writer=writer,
        )
    finally:
        if handle is not None:
            handle.close()

    outcome["humanSeat"] = human_seat
    outcome["humanPrompts"] = human.prompted_count
    outcome["humanAutoSkipped"] = human.skipped_count
    if record_replay_path:
        outcome["replayPath"] = record_replay_path

    winner = outcome.get("winnerSeat")
    if winner is None:
        output_fn("GAME OVER: Draw (%d decisions; %d human prompts, %d auto-skipped)"
                  % (outcome.get("decisions", 0), human.prompted_count, human.skipped_count))
    elif winner == human_seat:
        output_fn("GAME OVER: YOU WIN! (%d decisions; %d human prompts, %d auto-skipped)"
                  % (outcome.get("decisions", 0), human.prompted_count, human.skipped_count))
    else:
        output_fn("GAME OVER: %s (seat %d) wins. (%d decisions; %d human prompts, %d auto-skipped)"
                  % (opp.name, other_seat, outcome.get("decisions", 0),
                     human.prompted_count, human.skipped_count))
    if record_replay_path:
        output_fn("Replay saved to %s" % record_replay_path)
    return outcome


def _describe_selection(select, selection):
    opts = options_of(select)
    if not selection:
        return "Choose none / Pass"
    labels = []
    for idx in selection:
        if 0 <= idx < len(opts):
            opt = opts[idx]
            labels.append(str(opt.get("label") or opt.get("type") or idx))
    return ", ".join(labels) if labels else str(selection)


def _life_snapshot(current, player_names):
    players = (current or {}).get("players") or []
    lives = {}
    for p in players:
        if isinstance(p, dict) and p.get("name") in player_names:
            lives[p["name"]] = p.get("life", "?")
    if len(lives) == 2:
        return "%s %s vs %s %s" % (
            player_names[0], lives[player_names[0]],
            player_names[1], lives[player_names[1]],
        )
    parts = [
        "%s %s" % (p.get("name", "P%d" % i), p.get("life", "?"))
        for i, p in enumerate(players)
        if isinstance(p, dict)
    ]
    return " vs ".join(parts)


def watch_battle(
    bridge,
    agent_specs,
    deck0,
    deck1,
    games=1,
    seed=None,
    max_turns=30,
    player_names=DEFAULT_PLAYER_NAMES,
    render_video_path=None,
    record_replay_path=None,
    video_title=None,
    seconds_per_frame=1.0,
    output_fn=print,
    causal_weight=0.35,
    top_k=4,
    render_fn=None,
):
    """Run ``games`` spectator matches on an open ``bridge`` with turn summaries
    and optional 1280x720 HD MP4 video rendering."""
    games = max(1, int(games))
    max_decisions = max(1200, int(max_turns or 30) * 100)
    wins = [0, 0]
    draws = 0
    outcomes = []
    best_video_payload = None

    replay_handle = None
    if record_replay_path:
        parent = os.path.dirname(os.path.abspath(record_replay_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        replay_handle = open(record_replay_path, "w", encoding="utf-8")

    try:
        for game_idx in range(games):
            gseed = None if seed is None else int(seed) + game_idx
            a0 = resolve_agent(
                agent_specs[0],
                seed=gseed,
                causal_weight=causal_weight,
                top_k=top_k,
            )
            a1 = resolve_agent(
                agent_specs[1],
                seed=(None if gseed is None else gseed + 1),
                causal_weight=causal_weight,
                top_k=top_k,
            )
            agents = (a0, a1)
            writer = (
                _GameRecordWriter(replay_handle, "watch-game-%04d" % game_idx)
                if replay_handle is not None
                else None
            )

            output_fn(
                "=== Game %d/%d: %s [%s] vs %s [%s] (seed=%s) ==="
                % (game_idx + 1, games, player_names[0], a0.name,
                   player_names[1], a1.name, gseed)
            )
            frames = []
            all_frames = []
            decisions = 0
            last_turn = None
            error_msg = None

            try:
                response = bridge.game_start(
                    deck0,
                    deck1,
                    player_names=list(player_names),
                    seed=gseed,
                    max_turns=max_turns,
                )
                while not bridge.finished and decisions < max_decisions:
                    obs = response["observation"]
                    select = obs["select"]
                    seat = resolve_acting_seat(obs, player_names)
                    selection = agents[seat].select(obs)
                    if not is_legal_selection(selection, select):
                        raise ValueError(
                            "agent %s produced illegal selection %r"
                            % (agents[seat].name, selection)
                        )
                    if writer is not None:
                        writer.write_frame({
                            "gameId": writer.game_id,
                            "sequence": response.get("sequence"),
                            "player": seat,
                            "observation": obs,
                            "selected": selection,
                        })

                    cur = obs.get("current") or {}
                    turn = cur.get("turnNumber")
                    phase = cur.get("step") or cur.get("phase") or ""
                    is_triv = trivial_prompt_selection(select) is not None
                    is_pay_mana = select.get("type") == "PAY_MANA"

                    if turn != last_turn:
                        last_turn = turn
                        output_fn(
                            "  -- Turn %s | Life: %s --"
                            % (turn, _life_snapshot(cur, player_names))
                        )
                    if not is_triv and not is_pay_mana:
                        desc = _describe_selection(select, selection)
                        output_fn(
                            "    T%s %s (%s): %s"
                            % (turn, player_names[seat], phase, desc)
                        )
                        if render_video_path:
                            frames.append({
                                "observation": copy.deepcopy(obs),
                                "seat": seat,
                                "selected": list(selection),
                            })
                    if render_video_path and len(all_frames) < 200:
                        all_frames.append({
                            "observation": copy.deepcopy(obs),
                            "seat": seat,
                            "selected": list(selection),
                        })

                    response = bridge.game_select(selection)
                    decisions += 1

                if not bridge.finished:
                    try:
                        bridge.game_finish()
                    except Exception:
                        pass
            except CabtGameError as err:
                error_msg = str(err)
                try:
                    bridge.game_finish()
                except Exception:
                    pass

            result = copy.deepcopy(getattr(bridge, "result", None) or {})
            if writer is not None:
                writer.write_frame({"gameId": writer.game_id, "result": result})

            winner = _winner_seat(result, player_names)
            if winner == 0:
                wins[0] += 1
                winner_label = "%s [%s]" % (player_names[0], a0.name)
            elif winner == 1:
                wins[1] += 1
                winner_label = "%s [%s]" % (player_names[1], a1.name)
            else:
                draws += 1
                winner_label = "Draw"

            output_fn(
                "  Result: %s (%d decisions%s)"
                % (winner_label, decisions, (", error: " + error_msg) if error_msg else "")
            )
            outcome = {
                "gameIndex": game_idx,
                "winnerSeat": winner,
                "decisions": decisions,
                "result": result,
                "error": error_msg,
                "agentNames": [a0.name, a1.name],
            }
            outcomes.append(outcome)

            if render_video_path:
                chosen_frames = frames if frames else all_frames
                candidate_payload = {
                    "frames": chosen_frames,
                    "winner": winner,
                    "result": result,
                    "agentTags": (a0.name, a1.name),
                }
                if best_video_payload is None or (
                    best_video_payload.get("winner") is None and winner in (0, 1)
                ):
                    best_video_payload = candidate_payload
    finally:
        if replay_handle is not None:
            replay_handle.close()

    output_fn(
        "FINAL SCORE (%d game%s): %s %d - %d %s (Draws: %d)"
        % (games, "" if games == 1 else "s",
           player_names[0], wins[0], wins[1], player_names[1], draws)
    )

    video_out = None
    if render_video_path and best_video_payload and best_video_payload.get("frames"):
        renderer = render_fn
        if renderer is None:
            from magic_cabt.replay.render_video import render_match_video

            renderer = render_match_video
        title = video_title or (
            "%s vs %s" % (player_names[0], player_names[1])
        )
        tags = best_video_payload.get("agentTags") or (
            str(agent_specs[0]), str(agent_specs[1])
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "battle_replay.json")
            with open(json_path, "w", encoding="utf-8") as jf:
                json.dump(
                    {
                        "frames": best_video_payload["frames"],
                        "winner": best_video_payload["winner"],
                        "result": best_video_payload["result"],
                    },
                    jf,
                )
            video_out = renderer(
                json_path,
                render_video_path,
                title=title,
                seat_names=tuple(player_names),
                agent_tags=tuple(tags),
                seconds_per_frame=float(seconds_per_frame),
            )
        output_fn("HD battle video rendered to %s" % video_out)

    return {
        "games": games,
        "wins": {"0": wins[0], "1": wins[1]},
        "draws": draws,
        "outcomes": outcomes,
        "videoPath": video_out,
        "replayPath": record_replay_path,
    }


def build_parser():
    parser = argparse.ArgumentParser(
        prog="magic_cabt.play.local_battle",
        description="Local interactive MTG play (--human) or spectator bot battle (--watch).",
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--human",
        action="store_true",
        help="Play interactively in the terminal against a bot.",
    )
    mode.add_argument(
        "--watch",
        action="store_true",
        help="Watch two agents battle (optionally render a 1280x720 HD MP4).",
    )

    parser.add_argument("--deck0", required=True, help="Path to seat 0 decklist (.txt)")
    parser.add_argument("--deck1", required=True, help="Path to seat 1 decklist (.txt)")
    parser.add_argument(
        "--agent0",
        default="heuristic",
        help="Seat 0 agent: heuristic, random, first, rl:<ckpt>, or search:<ckpt>",
    )
    parser.add_argument(
        "--agent1",
        default="heuristic",
        help="Seat 1 agent: heuristic, random, first, rl:<ckpt>, or search:<ckpt>",
    )
    parser.add_argument(
        "--opponent",
        default=None,
        help="In --human mode, override the opponent agent spec.",
    )
    parser.add_argument(
        "--human-seat",
        type=int,
        choices=(0, 1),
        default=0,
        help="Seat index for the human player in --human mode (default: 0).",
    )
    parser.add_argument(
        "--coach",
        default=None,
        help="Optional RL checkpoint (.pt) to show top-3 AI recommendations in --human mode.",
    )
    parser.add_argument(
        "--record-replay",
        default=None,
        help="Optional output .jsonl path to save standard CABT replay frames.",
    )
    parser.add_argument(
        "--games",
        type=int,
        default=1,
        help="Number of games to play in --watch mode (default: 1).",
    )
    parser.add_argument(
        "--render-video",
        default=None,
        help="Optional output .mp4 path to render a 1280x720 HD battle video in --watch mode.",
    )
    parser.add_argument(
        "--video-title",
        default=None,
        help="Optional title banner for --render-video.",
    )
    parser.add_argument(
        "--seconds-per-frame",
        type=float,
        default=1.0,
        help="Frame duration in seconds for --render-video (default: 1.0).",
    )
    parser.add_argument("--seed", type=int, default=None, help="Random seed.")
    parser.add_argument("--max-turns", type=int, default=30, help="Turn limit (default: 30).")
    parser.add_argument(
        "--no-auto-skip",
        action="store_true",
        help="Disable auto-skipping forced 1-option & mana-only PRIORITY prompts in --human mode.",
    )
    parser.add_argument(
        "--auto-pay-mana",
        action="store_true",
        help="Enable Arena-style auto-tapper for PAY_MANA prompts in --human mode.",
    )
    parser.add_argument(
        "--causal-weight",
        type=float,
        default=0.35,
        help="Causal critic lookahead weight for search: agents and --coach (default: 0.35).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="Top-K policy candidates reranked by causal critic (default: 4).",
    )
    parser.add_argument(
        "--classpath",
        default=None,
        help="Java classpath (auto-detected via _default_classpath() if omitted).",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    deck0 = load_decklist(args.deck0)
    deck1 = load_decklist(args.deck1)
    classpath = args.classpath or _default_classpath()

    name0 = _deck_label(args.deck0, "P0")
    name1 = _deck_label(args.deck1, "P1")
    player_names = _distinct_player_names(name0, name1)

    with CabtBridge(classpath=classpath) as bridge:
        if args.human:
            other_seat = 1 - args.human_seat
            opp_spec = args.opponent or (args.agent1 if other_seat == 1 else args.agent0)
            play_human_game(
                bridge=bridge,
                deck0=deck0,
                deck1=deck1,
                human_seat=args.human_seat,
                opponent_agent=opp_spec,
                coach=args.coach,
                record_replay_path=args.record_replay,
                seed=args.seed,
                max_turns=args.max_turns,
                player_names=player_names,
                auto_skip_trivial=not args.no_auto_skip,
                auto_pay_mana=args.auto_pay_mana,
                causal_weight=args.causal_weight,
                top_k=args.top_k,
            )
        else:
            watch_battle(
                bridge=bridge,
                agent_specs=(args.agent0, args.agent1),
                deck0=deck0,
                deck1=deck1,
                games=args.games,
                seed=args.seed,
                max_turns=args.max_turns,
                player_names=player_names,
                render_video_path=args.render_video,
                record_replay_path=args.record_replay,
                video_title=args.video_title,
                seconds_per_frame=args.seconds_per_frame,
                causal_weight=args.causal_weight,
                top_k=args.top_k,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
