"""Prioritized Fictitious Self-Play (PFSP) league with anchored Elo ratings.

Tracks the learning policy against fixed anchor baselines (``heuristic`` at
1000.0 Elo and ``random`` at 600.0 Elo), live self-play (``self``), and up to
``max_snapshots`` frozen historical model checkpoints (``snap_ep<N>``).

PFSP sampling focuses rollout budget on challenging ~30-70% win-rate snapshots
using::

    w = (1 - win_rate) ** 1.5 * max(0.15, win_rate) + 0.08

while preserving fixed exploration floors for live self-play, heuristic anchor,
and random anchor so Elo stays calibrated and strategies do not cycle.
"""

from __future__ import annotations

import copy
import random

__all__ = ["LeaguePool", "pfsp_weight"]

DEFAULT_HEURISTIC_ELO = 1000.0
DEFAULT_RANDOM_ELO = 600.0
DEFAULT_K_LEARNER = 24.0
DEFAULT_K_SNAPSHOT = 12.0


def pfsp_weight(win_rate):
    """PFSP sampling priority peaking on challenging ~30-70% win-rate opponents."""
    wr = max(0.0, min(1.0, float(win_rate)))
    return ((1.0 - wr) ** 1.5) * max(0.15, wr) + 0.08


def _expected_score(rating_a, rating_b):
    return 1.0 / (1.0 + 10.0 ** ((float(rating_b) - float(rating_a)) / 400.0))


def _outcome_to_score(outcome):
    if isinstance(outcome, (int, float)):
        val = float(outcome)
        if val >= 0.75:
            return 1.0, "win"
        if val <= 0.25:
            return 0.0, "loss"
        return 0.5, "draw"
    text = str(outcome or "").strip().lower()
    if text == "win":
        return 1.0, "win"
    if text == "loss":
        return 0.0, "loss"
    if text == "draw":
        return 0.5, "draw"
    return None, None


class LeaguePool(object):
    """PFSP opponent pool with calibrated Elo ratings."""

    def __init__(self, max_snapshots=8, initial_elo=1000.0,
                 k_learner=DEFAULT_K_LEARNER, k_snapshot=DEFAULT_K_SNAPSHOT):
        self.max_snapshots = max(1, int(max_snapshots))
        self.learner_elo = float(initial_elo)
        self.k_learner = float(k_learner)
        self.k_snapshot = float(k_snapshot)
        self._snap_counter = 0

        # Active snapshot order (oldest -> newest) and frozen CPU eval models.
        self._snapshot_order = []
        self._snapshot_models = {}

        # Per-opponent Elo and W/L/D statistics.
        self.opponents = {
            "heuristic": {
                "elo": DEFAULT_HEURISTIC_ELO,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "anchor": True,
            },
            "random": {
                "elo": DEFAULT_RANDOM_ELO,
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "anchor": True,
            },
            "self": {
                "elo": float(initial_elo),
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "anchor": False,
            },
        }

    @property
    def snapshot_ids(self):
        return list(self._snapshot_order)

    def get_snapshot(self, opponent_id):
        return self._snapshot_models.get(opponent_id)

    def win_rate(self, opponent_id):
        entry = self.opponents.get(opponent_id)
        if not entry:
            return 0.5
        games = entry["wins"] + entry["losses"] + entry["draws"]
        if games <= 0:
            return 0.5
        return (entry["wins"] + 0.5 * entry["draws"]) / float(games)

    def add_snapshot(self, model, label=None, initial_elo=None):
        """Store a frozen CPU eval deepcopy of ``model`` in the PFSP league."""
        self._snap_counter += 1
        snap_id = str(label) if label else ("snap_ep%d" % self._snap_counter)
        if snap_id in ("heuristic", "random", "self"):
            snap_id = "snap_%s_%d" % (snap_id, self._snap_counter)
        elif snap_id in self._snapshot_models:
            snap_id = "%s_%d" % (snap_id, self._snap_counter)

        snap = copy.deepcopy(model)
        if hasattr(snap, "to"):
            snap = snap.to("cpu")
        if hasattr(snap, "eval"):
            snap.eval()

        self._snapshot_models[snap_id] = snap
        self._snapshot_order.append(snap_id)
        self.opponents[snap_id] = {
            "elo": float(self.learner_elo if initial_elo is None else initial_elo),
            "wins": 0,
            "losses": 0,
            "draws": 0,
            "anchor": False,
        }

        while len(self._snapshot_order) > self.max_snapshots:
            evicted = self._snapshot_order.pop(0)
            self._snapshot_models.pop(evicted, None)
        return snap_id

    def record_result(self, opponent_id, outcome):
        """Record one learner game outcome ('win'/'loss'/'draw') and update Elo."""
        score, tag = _outcome_to_score(outcome)
        if score is None:
            return self.learner_elo

        if opponent_id not in self.opponents:
            self.opponents[opponent_id] = {
                "elo": float(self.learner_elo),
                "wins": 0,
                "losses": 0,
                "draws": 0,
                "anchor": False,
            }

        entry = self.opponents[opponent_id]
        if tag == "win":
            entry["wins"] += 1
        elif tag == "loss":
            entry["losses"] += 1
        else:
            entry["draws"] += 1

        if opponent_id == "self":
            entry["elo"] = self.learner_elo
            return self.learner_elo

        opp_elo = float(entry["elo"])
        expected = _expected_score(self.learner_elo, opp_elo)
        delta = score - expected

        self.learner_elo = float(self.learner_elo + self.k_learner * delta)
        if not entry.get("anchor", False):
            entry["elo"] = float(opp_elo - self.k_snapshot * delta)
        self.opponents["self"]["elo"] = self.learner_elo
        return self.learner_elo

    def snapshot_weights(self):
        """Return ``[(snap_id, weight), ...]`` over active PFSP snapshots."""
        out = []
        for sid in self._snapshot_order:
            out.append((sid, pfsp_weight(self.win_rate(sid))))
        return out

    def sample_opponent(self, rng=None):
        """Sample ``(opponent_id, snapshot_model_or_none)`` using PFSP weights.

        Distribution when snapshots exist:
          - 0.15 ``self`` (live self-play)
          - 0.20 ``heuristic`` (anchored at 1000 Elo)
          - 0.05 ``random`` (anchored at 600 Elo)
          - 0.60 PFSP-weighted active snapshots

        When no snapshots exist yet, the 0.60 snapshot budget is redistributed
        proportionally across the base floors (0.375 self, 0.50 heuristic,
        0.125 random).
        """
        gen = rng if rng is not None else random
        roll = gen.random()
        if self._snapshot_order:
            if roll < 0.15:
                return ("self", None)
            if roll < 0.35:
                return ("heuristic", None)
            if roll < 0.40:
                return ("random", None)
            weighted = self.snapshot_weights()
            total_w = sum(w for _, w in weighted)
            pick = gen.random() * total_w
            acc = 0.0
            chosen_id = weighted[-1][0]
            for sid, w in weighted:
                acc += w
                if pick <= acc:
                    chosen_id = sid
                    break
            return (chosen_id, self._snapshot_models[chosen_id])

        # No snapshots yet: proportional redistribution of (0.15, 0.20, 0.05)
        if roll < 0.375:
            return ("self", None)
        if roll < 0.875:
            return ("heuristic", None)
        return ("random", None)

    def summary(self):
        """Return a clean JSON-serializable Elo and win-rate summary table."""
        active_snaps = set(self._snapshot_order)
        opps = {}
        for opp_id, entry in self.opponents.items():
            games = int(entry["wins"] + entry["losses"] + entry["draws"])
            wr = (
                round((entry["wins"] + 0.5 * entry["draws"]) / float(games), 4)
                if games > 0 else None
            )
            is_active = opp_id in ("heuristic", "random", "self") or (opp_id in active_snaps)
            opps[opp_id] = {
                "elo": round(float(entry["elo"]), 1),
                "wins": int(entry["wins"]),
                "losses": int(entry["losses"]),
                "draws": int(entry["draws"]),
                "games": games,
                "winRate": wr,
                "anchor": bool(entry.get("anchor", False)),
                "active": is_active,
                "pfspWeight": round(pfsp_weight(self.win_rate(opp_id)), 4)
                if opp_id in active_snaps else None,
            }
        return {
            "learnerElo": round(float(self.learner_elo), 1),
            "maxSnapshots": self.max_snapshots,
            "activeSnapshots": list(self._snapshot_order),
            "opponents": opps,
        }
