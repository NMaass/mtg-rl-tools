"""Pluggable causal credit-assignment and SCM functions for MTG RL.

Implements the 4-layer Strategic Causal Model (SCM) and 6 WinProb parent
factors from MTG-Causal-RL (da Costa Cunha et al., arXiv:2605.06066,
Appendices B & E), hardened for full-fidelity XMage where players can freely
tap lands for floating mana and cast spells onto the stack:

  1. card_adv       : total visible resources (hand + battlefield + own stack)
                      differential — playing a land or putting a spell on the
                      stack is card-neutral, not penalized!
  2. board_press    : total creature power differential (own - opp)
  3. tempo          : mana-base & board deployment differential (total lands +
                      nonland permanents + own stack spells) — immune to
                      pointless floating-mana reward hacking!
  4. life_buffer    : life differential + asymmetric low-life survival pressure
  5. threat_density : active threats (power>=2 / planeswalkers) + lethal clock
  6. removal_avail  : own interactive spells in hand backed by open mana
"""

from __future__ import annotations

import math

from magic_cabt.training.causal import causal_variables

__all__ = [
    "CAUSAL_FACTOR_NAMES",
    "CAUSAL_MODES",
    "DEFAULT_SCM_WEIGHTS",
    "StrategicCausalModel",
    "compute_backward_gae",
    "compute_per_factor_gae",
    "extract_causal_factors",
    "factor_vector",
    "pearson_corr",
    "summarize_game_attribution",
]

CAUSAL_MODES = (
    "terminal",
    "causal_potential",
    "causal_factored",
)

# Exact K = 6 WinProb parents from MTG-Causal-RL (arXiv:2605.06066, Appendix B).
CAUSAL_FACTOR_NAMES = (
    "card_adv",
    "board_press",
    "tempo",
    "life_buffer",
    "threat_density",
    "removal_avail",
)

DEFAULT_SCM_WEIGHTS = {
    "card_adv": 0.18,
    "board_press": 0.28,
    "tempo": 0.18,
    "life_buffer": 0.18,
    "threat_density": 0.12,
    "removal_avail": 0.06,
}

_INTERACTION_HINTS = (
    "bolt", "strike", "fire", "shock", "cut down", "throat", "sunfall",
    "binding", "no more lies", "disappear", "duress", "counter", "destroy",
    "exile", "doom", "murder", "emperor", "wrath", "sweep", "path", "swords",
    "abrade", "fatal push", "sheoldred's edict", "edict", "bounce",
)


def extract_causal_factors(observation_or_record, perspective_seat=None):
    """Extract the 6 normalized MTG-Causal-RL SCM parent factors in [-1, 1].

    Uses only public board state plus the acting player's own visible hand —
    never peeks at opponent hidden cards.
    """
    record = _as_record(observation_or_record, perspective_seat)
    base = causal_variables(record, use_next=False)
    current = _current_state(record)
    seat = record.get("playerIndex")
    acting_id, opponent_id, acting_player, opp_player = _resolve_players(
        current, seat
    )

    battlefield = _battlefield(current)
    stack = _stack(current)
    own = _board_stats(battlefield, acting_id)
    opp = _board_stats(battlefield, opponent_id)
    own_stack = _stack_count(stack, acting_id)
    opp_stack = _stack_count(stack, opponent_id)

    # 1. CardAdv: hand + all permanents + spells on stack differential.
    #    Playing a land (hand -1, lands +1) or casting a spell (hand -1, stack +1)
    #    is neutral instead of artificially penalized.
    hand_diff = _num(base.get("hand_diff"), 0.0)
    total_perm_diff = (own["lands"] + own["nonlands"]) - (opp["lands"] + opp["nonlands"])
    stack_diff = own_stack - opp_stack
    card_adv = math.tanh((hand_diff + total_perm_diff + stack_diff) / 5.0)

    # 2. BoardPress: own total creature power - opp total creature power.
    board_press = math.tanh((own["power"] - opp["power"]) / 8.0)

    # 3. Tempo: real board/resource deployment (lands + 2*nonlands + own stack).
    #    Deliberately does NOT count raw tapped lands so floating mana in
    #    full-fidelity XMage cannot reward-hack Tempo.
    own_deploy = own["lands"] + 2.0 * own["nonlands"] + 1.5 * own_stack
    opp_deploy = opp["lands"] + 2.0 * opp["nonlands"] + 1.5 * opp_stack
    tempo = math.tanh((own_deploy - opp_deploy) / 8.0)

    # 4. LifeBuffer: life differential + asymmetric low-life survival pressure.
    own_life = _num(acting_player.get("life"), 20.0)
    opp_life = _num(opp_player.get("life"), 20.0)
    own_surv = math.tanh(max(0.0, own_life) / 10.0)
    opp_surv = math.tanh(max(0.0, opp_life) / 10.0)
    life_diff_norm = math.tanh((own_life - opp_life) / 14.0)
    life_buffer = _clip(0.5 * life_diff_norm + 0.5 * (own_surv - opp_surv))

    # 5. ThreatDensity: active threats (power>=2 / planeswalkers) + lethal clock.
    own_density = own["threats"] / max(1.0, own["nonlands"] + 1.0)
    opp_density = opp["threats"] / max(1.0, opp["nonlands"] + 1.0)
    clock = math.tanh(
        (own["power"] / max(1.0, opp_life)) - (opp["power"] / max(1.0, own_life))
    )
    threat_density = _clip(0.5 * (own_density - opp_density) + 0.5 * clock)

    # 6. RemovalAvail: interactive spells visible in own hand backed by open mana.
    own_hand = acting_player.get("hand") or []
    interaction_cards = _count_interaction_in_hand(own_hand)
    open_mana_factor = math.tanh(own["untapped_lands"] / 2.0)
    removal_avail = math.tanh(
        (interaction_cards * (0.4 + 0.6 * open_mana_factor)) / 2.5
    )

    return {
        "card_adv": float(card_adv),
        "board_press": float(board_press),
        "tempo": float(tempo),
        "life_buffer": float(life_buffer),
        "threat_density": float(threat_density),
        "removal_avail": float(removal_avail),
    }


def factor_vector(factors):
    """Order a causal-factor dict into a stable float list of length K=6."""
    return [float(factors.get(name, 0.0)) for name in CAUSAL_FACTOR_NAMES]


class StrategicCausalModel(object):
    """4-layer MTG Strategic Causal Model with Pearl-style do(a) propagation."""

    def __init__(self, weights=None, potential_scale=1.0):
        merged = dict(DEFAULT_SCM_WEIGHTS)
        if weights:
            for key, value in weights.items():
                if key not in DEFAULT_SCM_WEIGHTS:
                    raise ValueError("unknown causal factor %r" % (key,))
                merged[key] = float(value)
        self.weights = merged
        self.potential_scale = float(potential_scale)
        self._weight_sum = sum(abs(v) for v in self.weights.values()) or 1.0

    def extract(self, observation_or_record, perspective_seat=None):
        return extract_causal_factors(
            observation_or_record, perspective_seat=perspective_seat
        )

    def vector(self, observation_or_record, perspective_seat=None):
        return factor_vector(
            self.extract(observation_or_record, perspective_seat=perspective_seat)
        )

    def prior_weight_vector(self):
        return [self.weights[name] / self._weight_sum for name in CAUSAL_FACTOR_NAMES]

    def potential(self, factors):
        """Map the 6 parent factors to a bounded WinProb potential in [-1, 1]."""
        score = sum(
            self.weights[name] * float(factors.get(name, 0.0))
            for name in CAUSAL_FACTOR_NAMES
        )
        return math.tanh(self.potential_scale * (score / self._weight_sum) * 2.5)

    def shaping_reward(self, before_factors, after_factors, gamma=0.99,
                       terminal=False):
        """Policy-invariant potential shaping: gamma * Phi(s') - Phi(s)."""
        phi_before = self.potential(before_factors)
        phi_after = 0.0 if terminal or after_factors is None else self.potential(
            after_factors
        )
        return float(gamma * phi_after - phi_before)

    def factor_deltas(self, before_factors, after_factors):
        """Observed per-factor rewards r^factor_{k,t} = phi_k(s') - phi_k(s)."""
        if after_factors is None:
            return [0.0] * len(CAUSAL_FACTOR_NAMES)
        return [
            float(after_factors.get(name, 0.0)) - float(before_factors.get(name, 0.0))
            for name in CAUSAL_FACTOR_NAMES
        ]

    def scm_intervention_effect(self, before_factors, action_type,
                                after_factors=None, chosen_label=""):
        """SCM-predicted intervention effect epsilon_k(s, do(a)) (Appendix B/E)."""
        obs_delta = self.factor_deltas(before_factors, after_factors)
        structural = {name: 0.0 for name in CAUSAL_FACTOR_NAMES}
        atype = str(action_type or "")
        label_l = str(chosen_label or "").lower()

        if atype == "PLAY_LAND":
            structural["tempo"] = 0.14
            structural["removal_avail"] = 0.05
        elif atype == "CAST_SPELL":
            structural["tempo"] = 0.14
            if any(h in label_l for h in _INTERACTION_HINTS):
                structural["board_press"] = 0.10
                structural["card_adv"] = 0.06
            else:
                structural["board_press"] = 0.16
                structural["threat_density"] = 0.12
        elif atype == "PROMPT_ATTACKER":
            structural["life_buffer"] = 0.12
            structural["threat_density"] = 0.08
        elif atype == "PROMPT_BLOCKER":
            structural["life_buffer"] = 0.10
        elif atype == "PROMPT_CANCEL_PAYMENT":
            structural["tempo"] = -0.18
        elif atype == "ACTIVATE_ABILITY" and ("add {" in label_l or "add one mana" in label_l):
            structural["tempo"] = -0.10
            structural["removal_avail"] = -0.06

        eps = []
        for idx, name in enumerate(CAUSAL_FACTOR_NAMES):
            eps.append(0.5 * obs_delta[idx] + 0.5 * structural[name])
        return eps

    def layer_scores(self, factors):
        return {
            "resources": (factors.get("card_adv", 0.0) + factors.get("removal_avail", 0.0)) / 2.0,
            "board": (factors.get("board_press", 0.0) + factors.get("threat_density", 0.0)) / 2.0,
            "position": (factors.get("tempo", 0.0) + factors.get("life_buffer", 0.0)) / 2.0,
            "potential": self.potential(factors),
        }


def compute_backward_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95,
                         endgame_weight=0.0):
    """Propagate rewards and terminal outcomes backward via GAE (t = T-1..0)."""
    n = len(rewards)
    if n == 0:
        return [], [], []
    advantages = [0.0] * n
    returns = [0.0] * n
    weights = [1.0] * n

    gae = 0.0
    next_value = 0.0
    for t in range(n - 1, -1, -1):
        done = bool(dones[t])
        mask = 0.0 if done else 1.0
        delta = float(rewards[t]) + gamma * next_value * mask - float(values[t])
        gae = delta + gamma * gae_lambda * mask * gae
        advantages[t] = gae
        returns[t] = gae + float(values[t])
        next_value = float(values[t])

    if endgame_weight > 0.0:
        start = 0
        for t in range(n):
            if bool(dones[t]) or t == n - 1:
                length = t - start + 1
                denom = max(1, length - 1)
                for i in range(start, t + 1):
                    progress = float(i - start) / float(denom) if length > 1 else 1.0
                    weights[i] = 1.0 + float(endgame_weight) * progress
                start = t + 1
        mean_w = sum(weights) / float(len(weights))
        if mean_w > 0.0:
            weights = [w / mean_w for w in weights]

    return advantages, returns, weights


def compute_per_factor_gae(factor_rewards, factor_values, dones,
                           gamma=0.99, gae_lambda=0.95):
    """CGFA-PPO Appendix E.2 per-factor backward GAE for all K factors."""
    n = len(factor_rewards)
    if n == 0:
        return [], []
    k = len(factor_rewards[0])
    advs = [[0.0] * k for _ in range(n)]
    rets = [[0.0] * k for _ in range(n)]

    for j in range(k):
        r_j = [factor_rewards[t][j] for t in range(n)]
        v_j = [factor_values[t][j] for t in range(n)]
        a_j, g_j, _ = compute_backward_gae(
            r_j, v_j, dones, gamma=gamma, gae_lambda=gae_lambda
        )
        for t in range(n):
            advs[t][j] = a_j[t]
            rets[t][j] = g_j[t]
    return advs, rets


def pearson_corr(xs, ys):
    """Safe Pearson correlation in [-1, 1] (returns 0.0 if variance is ~0)."""
    n = min(len(xs), len(ys))
    if n < 2:
        return 0.0
    mx = sum(xs[:n]) / float(n)
    my = sum(ys[:n]) / float(n)
    num = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
    dx = sum((xs[i] - mx) ** 2 for i in range(n))
    dy = sum((ys[i] - my) ** 2 for i in range(n))
    denom = math.sqrt(dx * dy)
    if denom < 1e-8:
        return 0.0
    return _clip(num / denom)


def summarize_game_attribution(steps, top_k=5):
    """Rank real (non-trivial) decisions by causal advantage and factor swing."""
    if not steps:
        return {"totalSteps": 0, "topPositive": [], "topNegative": []}

    def _entry(item):
        deltas = item.get("factorDeltas") or []
        named = {
            CAUSAL_FACTOR_NAMES[i]: round(float(deltas[i]), 4)
            for i in range(min(len(deltas), len(CAUSAL_FACTOR_NAMES)))
            if abs(float(deltas[i])) >= 1e-4
        }
        return {
            "step": item.get("step"),
            "turn": item.get("turn"),
            "promptType": item.get("promptType"),
            "chosen": item.get("chosenLabel"),
            "potentialDelta": round(float(item.get("potentialDelta", 0.0)), 4),
            "advantage": round(float(item.get("advantage", 0.0)), 4),
            "topFactorDeltas": named,
        }

    ranked = sorted(
        steps,
        key=lambda s: float(s.get("advantage", 0.0)) + float(s.get("potentialDelta", 0.0)),
        reverse=True,
    )
    return {
        "totalSteps": len(steps),
        "topPositive": [_entry(item) for item in ranked[:top_k]],
        "topNegative": [_entry(item) for item in reversed(ranked[-top_k:])],
    }


# --- internal helpers -------------------------------------------------------

def _as_record(observation_or_record, perspective_seat=None):
    if not isinstance(observation_or_record, dict):
        return {"observation": {}, "playerIndex": perspective_seat}
    if "observation" in observation_or_record:
        seat = perspective_seat
        if seat is None:
            seat = observation_or_record.get("playerIndex")
        if seat is None:
            select = (observation_or_record.get("observation") or {}).get("select") or {}
            seat = select.get("playerIndex")
        return {
            "observation": observation_or_record.get("observation") or {},
            "playerIndex": seat,
        }
    select = observation_or_record.get("select") or {}
    seat = perspective_seat if perspective_seat is not None else select.get("playerIndex")
    return {"observation": observation_or_record, "playerIndex": seat}


def _current_state(record):
    obs = record.get("observation") or {}
    if isinstance(obs, dict) and isinstance(obs.get("current"), dict):
        return obs["current"]
    if isinstance(record.get("current"), dict):
        return record["current"]
    return {}


def _resolve_players(current, seat):
    players = [p for p in (current.get("players") or []) if isinstance(p, dict)]
    acting = {}
    opponent = {}
    for player in players:
        p_seat = player.get("playerIndex")
        if p_seat is None:
            p_seat = player.get("seat")
        if seat is not None and p_seat == seat:
            acting = player
        elif not opponent:
            opponent = player
    if not acting and players:
        acting = players[0]
        opponent = players[1] if len(players) > 1 else {}
    acting_id = acting.get("playerId") if acting.get("playerId") is not None else acting.get("seat")
    opp_id = opponent.get("playerId") if opponent.get("playerId") is not None else opponent.get("seat")
    return acting_id, opp_id, acting, opponent


def _battlefield(current):
    bf = current.get("battlefield")
    if isinstance(bf, list):
        return bf
    zones = current.get("zones")
    if isinstance(zones, dict) and isinstance(zones.get("battlefield"), list):
        return zones["battlefield"]
    return []


def _stack(current):
    st = current.get("stack")
    if isinstance(st, list):
        return st
    zones = current.get("zones")
    if isinstance(zones, dict) and isinstance(zones.get("stack"), list):
        return zones["stack"]
    return []


def _stack_count(stack, controller_id):
    if controller_id is None:
        return 0.0
    count = 0.0
    for obj in stack:
        if not isinstance(obj, dict):
            continue
        cid = obj.get("controllerId") or (obj.get("ref") or {}).get("controllerId")
        if cid == controller_id:
            count += 1.0
    return count


def _board_stats(battlefield, controller_id):
    stats = {
        "power": 0.0,
        "toughness": 0.0,
        "lands": 0.0,
        "untapped_lands": 0.0,
        "tapped_lands": 0.0,
        "nonlands": 0.0,
        "threats": 0.0,
    }
    if controller_id is None:
        return stats
    for obj in battlefield:
        if not isinstance(obj, dict):
            continue
        cid = obj.get("controllerId")
        if cid is None:
            cid = obj.get("controllerSeat")
        if cid is None and isinstance(obj.get("ref"), dict):
            cid = obj["ref"].get("controllerId") or obj["ref"].get("controllerSeat")
        if cid != controller_id:
            continue
        types = [str(t).upper() for t in (obj.get("cardTypes") or obj.get("types") or [])]
        if "LAND" in types:
            stats["lands"] += 1.0
            if obj.get("tapped"):
                stats["tapped_lands"] += 1.0
            else:
                stats["untapped_lands"] += 1.0
        else:
            stats["nonlands"] += 1.0
        if "CREATURE" in types:
            pw = _num(obj.get("power"), 0.0)
            stats["power"] += pw
            stats["toughness"] += _num(obj.get("toughness"), 0.0)
            if pw >= 2.0:
                stats["threats"] += 1.0
        elif "PLANESWALKER" in types:
            stats["threats"] += 1.5
    return stats


def _count_interaction_in_hand(hand):
    count = 0.0
    for card in hand:
        if not isinstance(card, dict):
            continue
        types = [str(t).upper() for t in (card.get("cardTypes") or card.get("types") or [])]
        ref = card.get("ref") if isinstance(card.get("ref"), dict) else {}
        name = str(card.get("name") or ref.get("name") or "").lower()
        if any(h in name for h in _INTERACTION_HINTS):
            count += 1.0
        elif "INSTANT" in types:
            count += 0.5
    return count


def _num(value, default=0.0):
    if isinstance(value, bool):
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)
    return float(default)


def _clip(value, low=-1.0, high=1.0):
    return max(low, min(high, float(value)))
