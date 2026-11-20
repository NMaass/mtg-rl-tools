"""Blind Top-5 Interactive Evaluation Wizard for MTG RL Agents.

Evaluates a trained model against your own Magic: The Gathering judgment
without confirmation bias:

  1. For each curated tactical situation (Easy -> Expert, or your own custom
     JSON/JSONL puzzles — never random trivial ``PASS_PRIORITY`` filler),
     computes the model's **top-5 candidate legal plays**.
  2. **Shuffles** the top-5 choices and hides all ranks, probabilities, and
     ground-truth labels so you don't know which play the model ranked #1.
  3. Shows you the clean board state (life, battlefields, stack, graveyards,
     revealed opponent hand, your hand) and asks which play YOU would make.
  4. Compares your blind picks against the model's ranking to measure Top-1,
     Top-2, Top-3, In-Top-5 agreement, Mean Reciprocal Rank (MRR), per-tier
     breakdown, and exact disagreements (optionally saved to Markdown/JSON).

Usage::

    python -m magic_cabt.rl.eval_wizard \\
        --agent rl:target/rl/entity_v2_league_red_dimir/best.pt \\
        --out-md target/rl/blind_eval.md
"""

from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
import os
import random
import sys

from magic_cabt.agents.base import (
    clamp_selection,
    is_legal_selection,
    make_agent,
    options_of,
    select_block,
)
from magic_cabt.rl.situations import (
    builtin_situations,
    load_custom_situations,
    summarize_board,
)

DIFFICULTY_ORDER = ("easy", "medium", "hard", "expert")

__all__ = [
    "rank_top_k_candidates",
    "format_situation_prompt",
    "run_blind_wizard",
    "format_wizard_markdown",
    "main",
]


def _selection_key(selection):
    return tuple(sorted(int(i) for i in (selection or [])))


def _selection_label(selection, options):
    if not selection:
        return "(Choose none / decline)"
    parts = []
    for idx in selection:
        if 0 <= idx < len(options):
            opt = options[idx]
            lbl = str(opt.get("label") or opt.get("type") or ("Option %d" % idx))
            parts.append(lbl)
        else:
            parts.append("Option %d" % idx)
    return " + ".join(parts)


def _softmax(values):
    if not values:
        return []
    m = max(values)
    exps = [math.exp(max(-50.0, min(50.0, float(v) - m))) for v in values]
    total = sum(exps) or 1.0
    return [e / total for e in exps]


def _score_selection_subset(selection, scores, min_count):
    """Consistent additive score for multi-select subsets."""
    if not scores:
        return 0.0
    if not selection:
        # Neutral baseline for choosing none in multi-bernoulli / optional prompts.
        return 0.0
    return sum(
        float(scores[i]) for i in selection if 0 <= i < len(scores)
    )


def _enumerate_candidate_selections(select, chosen, scores, max_pool=64):
    """Build legal distinct candidate selections for single or multi-select prompts."""
    options = options_of(select)
    n = len(options)
    min_c = select.get("minCount")
    max_c = select.get("maxCount")
    min_c = 0 if not isinstance(min_c, int) else min_c
    if not isinstance(max_c, int) or max_c <= 0:
        max_c = n

    candidates = []
    seen = set()

    def _add(sel):
        clean = sorted(int(i) for i in sel)
        key = tuple(clean)
        if key in seen:
            return
        if is_legal_selection(clean, select):
            seen.add(key)
            candidates.append(clean)

    # Always include the model's exact chosen selection first.
    _add(chosen)

    if max_c == 1:
        if min_c == 0:
            _add([])
        for i in range(n):
            _add([i])
        return candidates

    # Multi-select prompt (e.g. DECLARE_ATTACKERS, DECLARE_BLOCKERS, MODE, CHOICE)
    if n <= 10:
        for k in range(min_c, min(max_c, n) + 1):
            for comb in combinations(range(n), k):
                _add(list(comb))
                if len(candidates) >= max_pool:
                    return candidates
        return candidates

    # Large multi-select fallback: rank individual options and build greedy subsets
    ranked_opts = (
        sorted(range(n), key=lambda i: (-float(scores[i]), i))
        if scores and len(scores) == n
        else list(range(n))
    )
    if min_c == 0:
        _add([])
    for k in range(max(1, min_c), min(max_c, n) + 1):
        _add(ranked_opts[:k])
        if k < n:
            # Also add single-swap variations around top-k
            for swap_out in range(min(k, 3)):
                alt = list(ranked_opts[:k])
                alt[swap_out] = ranked_opts[k]
                _add(alt)
        if len(candidates) >= max_pool:
            break
    return candidates


def rank_top_k_candidates(agent, situation, top_k=5):
    """Return the model's top-K distinct legal candidate plays for a situation.

    Returns a list of dicts sorted from best (``modelRank=1``) to worst:
      ``[{"selection": [...], "label": str, "modelRank": 1, "modelScore": float, "modelProb": float}, ...]``
    """
    obs = situation["observation"]
    select = select_block(obs)
    options = options_of(select)

    # Ensure EntityActorCritic / CardEmbeddingStore has real oracle text!
    card_store = getattr(agent, "card_store", None)
    if card_store is not None and situation.get("cardData"):
        card_store.ingest_cards(situation["cardData"])

    chosen = agent.select(obs)
    if not is_legal_selection(chosen, select):
        chosen = clamp_selection(chosen, select)
    chosen = sorted(int(i) for i in chosen)
    chosen_key = _selection_key(chosen)

    raw_scores = None
    if hasattr(agent, "score"):
        try:
            sc = agent.score(obs)
            if isinstance(sc, (list, tuple)) and len(sc) >= len(options):
                raw_scores = [float(x) for x in sc[:len(options)]]
        except Exception:
            raw_scores = None

    pool = _enumerate_candidate_selections(select, chosen, raw_scores)
    min_c = select.get("minCount")
    min_c = 0 if not isinstance(min_c, int) else min_c

    scored_pool = []
    for sel in pool:
        key = _selection_key(sel)
        sc = _score_selection_subset(sel, raw_scores, min_c) if raw_scores is not None else 0.0
        scored_pool.append((key == chosen_key, sc, sel))

    # Guarantee the model's exact select() output is Rank #1, followed by score descending.
    scored_pool.sort(key=lambda item: (1 if item[0] else 0, item[1]), reverse=True)
    top_items = scored_pool[: max(1, int(top_k))]

    # Normalize probabilities across the top-K candidates cleanly.
    score_vals = [item[1] for item in top_items]
    if raw_scores is None:
        probs = [1.0 / float(len(top_items))] * len(top_items)
    else:
        # Ensure rank #1 has at least the max logit if select() overrode raw score (e.g. autoPayMana)
        if len(score_vals) > 1 and score_vals[0] < max(score_vals[1:]):
            score_vals[0] = max(score_vals[1:]) + 1.0
        probs = _softmax(score_vals)

    ranked = []
    for rank_idx, ((_is_chosen, sc, sel), prob) in enumerate(zip(top_items, probs), start=1):
        ranked.append({
            "selection": list(sel),
            "label": _selection_label(sel, options),
            "modelRank": rank_idx,
            "modelScore": round(float(sc), 4),
            "modelProb": round(float(prob), 4),
        })
    return ranked


def format_situation_prompt(situation, shuffled_choices, index, total):
    """Format a blind, clean situation display (zero model rank/prob spoilers)."""
    obs = situation["observation"]
    sel = select_block(obs)
    diff = str(situation.get("difficulty") or "medium").upper()
    title = situation.get("title") or situation.get("id") or "Situation"
    cat = situation.get("category") or ""
    board = summarize_board(obs)

    lines = [
        "",
        "=" * 74,
        "Situation %d/%d  [%s]  %s%s"
        % (index, total, diff, title, ("  (%s)" % cat) if cat else ""),
        "-" * 74,
    ]
    for segment in board.split(" | "):
        lines.append("  " + segment)
    if sel.get("message"):
        lines.append("  Prompt: %s (%s)" % (sel["message"], sel.get("type", "")))
    else:
        lines.append("  Prompt: %s" % sel.get("type", ""))
    lines.append("-" * 74)
    lines.append("Shuffled candidate plays (model's #1 pick is hidden):")
    for disp_idx, cand in enumerate(shuffled_choices, start=1):
        lines.append("  [%d] %s" % (disp_idx, cand["label"]))
    lines.append("  [n] None of these (I would make a different play)")
    lines.append("  [s] Skip   |   [q] Finish & show accuracy report")
    lines.append("=" * 74)
    return "\n".join(lines)


def _compute_wizard_summary(records, agent_name, top_k):
    answered = [r for r in records if not r.get("skipped")]
    n = len(answered)
    top1 = sum(1 for r in answered if r.get("humanPickModelRank") == 1)
    top2 = sum(1 for r in answered if r.get("humanPickModelRank") in (1, 2))
    top3 = sum(1 for r in answered if r.get("humanPickModelRank") in (1, 2, 3))
    in_top_k = sum(1 for r in answered if r.get("humanPickModelRank") is not None)
    rr_sum = sum(
        (1.0 / float(r["humanPickModelRank"])) if r.get("humanPickModelRank") else 0.0
        for r in answered
    )
    gt_records = [r for r in answered if r.get("humanMatchesGroundTruth") is not None]
    human_vs_gt = sum(1 for r in gt_records if r["humanMatchesGroundTruth"])
    model_vs_gt = sum(1 for r in gt_records if r.get("modelMatchesGroundTruth"))

    by_diff = {}
    for tier in DIFFICULTY_ORDER:
        tier_rows = [r for r in answered if r.get("difficulty") == tier]
        if tier_rows:
            t_top1 = sum(1 for r in tier_rows if r.get("humanPickModelRank") == 1)
            t_mrr = sum(
                (1.0 / float(r["humanPickModelRank"])) if r.get("humanPickModelRank") else 0.0
                for r in tier_rows
            ) / float(len(tier_rows))
            by_diff[tier] = {
                "answered": len(tier_rows),
                "top1Matches": t_top1,
                "top1Accuracy": round(t_top1 / float(len(tier_rows)), 4),
                "mrr": round(t_mrr, 4),
            }

    return {
        "agentName": agent_name,
        "topK": top_k,
        "totalSituations": len(records),
        "answered": n,
        "skipped": len(records) - n,
        "top1Matches": top1,
        "top1Accuracy": round(top1 / float(n), 4) if n else 0.0,
        "top2Accuracy": round(top2 / float(n), 4) if n else 0.0,
        "top3Accuracy": round(top3 / float(n), 4) if n else 0.0,
        "inTopKRate": round(in_top_k / float(n), 4) if n else 0.0,
        "mrr": round(rr_sum / float(n), 4) if n else 0.0,
        "byDifficulty": by_diff,
        "groundTruthCompared": len(gt_records),
        "humanVsGroundTruth": round(human_vs_gt / float(len(gt_records)), 4) if gt_records else None,
        "modelVsGroundTruth": round(model_vs_gt / float(len(gt_records)), 4) if gt_records else None,
    }


def format_wizard_markdown(wizard_result):
    """Render a clean Markdown report of a blind human-vs-model wizard session."""
    s = wizard_result["summary"]
    lines = [
        "# Blind Evaluation Wizard Report",
        "",
        "- **Model:** `%s`" % s["agentName"],
        "- **Answered:** %d / %d (skipped: %d)" % (s["answered"], s["totalSituations"], s["skipped"]),
        "- **Top-1 Agreement (Your Pick == Model #1):** **%.1f%%** (%d/%d)"
        % (100.0 * s["top1Accuracy"], s["top1Matches"], s["answered"]),
        "- **Top-2 Agreement:** %.1f%% | **Top-3 Agreement:** %.1f%% | **In Top-%d:** %.1f%%"
        % (100.0 * s["top2Accuracy"], 100.0 * s["top3Accuracy"], s["topK"], 100.0 * s["inTopKRate"]),
        "- **Human-Pick MRR under Model Ranking:** **%.3f**" % s["mrr"],
        "",
    ]
    if s.get("byDifficulty"):
        lines.extend([
            "## Agreement by Difficulty Tier",
            "",
            "| Tier | Top-1 Agreement | MRR |",
            "| :--- | ---: | ---: |",
        ])
        for tier in DIFFICULTY_ORDER:
            info = s["byDifficulty"].get(tier)
            if info:
                lines.append(
                    "| %s | %.1f%% (%d/%d) | %.3f |"
                    % (tier.capitalize(), 100.0 * info["top1Accuracy"], info["top1Matches"], info["answered"], info["mrr"])
                )
        lines.append("")

    lines.extend([
        "## Per-Situation Results",
        "",
        "| # | Tier | Situation | Your Pick | Model #1 | Model Rank of Your Pick | Verdict |",
        "| ---: | :--- | :--- | :--- | :--- | :---: | :---: |",
    ])
    for idx, rec in enumerate(wizard_result["records"], start=1):
        if rec.get("skipped"):
            lines.append("| %d | %s | %s | *(skipped)* | — | — | ⏭️ |" % (idx, rec["difficulty"].upper(), rec["title"]))
            continue
        rank = rec.get("humanPickModelRank")
        rank_str = "#%d (%.0f%%)" % (rank, 100.0 * rec["humanPickModelProb"]) if rank else "Outside top %d" % s["topK"]
        verdict = "✅ Match" if rank == 1 else "❌ Differ"
        m1 = "%s (%.0f%%)" % (rec["modelTop1Label"], 100.0 * rec["modelTop1Prob"])
        lines.append(
            "| %d | %s | %s | %s | %s | %s | %s |"
            % (
                idx,
                rec["difficulty"].upper(),
                rec["title"].replace("|", "\\|"),
                str(rec["humanPickLabel"]).replace("|", "\\|"),
                m1.replace("|", "\\|"),
                rank_str,
                verdict,
            )
        )
    return "\n".join(lines)


def run_blind_wizard(agent, situations, top_k=5, seed=None, reveal_each=True,
                     agent_label=None, input_fn=None, output_fn=None):
    """Run the interactive blind top-K shuffled evaluation wizard."""
    in_fn = input_fn if input_fn is not None else input
    out_fn = output_fn if output_fn is not None else print
    rng = random.Random(seed)
    name = agent_label or str(getattr(agent, "name", type(agent).__name__))

    out_fn(
        "\n=== MTG Blind Evaluation Wizard ===\n"
        "Model: %s | Situations: %d | Top-%d shuffled (ranks hidden until you pick)"
        % (name, len(situations), int(top_k))
    )

    records = []
    total = len(situations)

    for idx, sit in enumerate(situations, start=1):
        ranked = rank_top_k_candidates(agent, sit, top_k=top_k)
        shuffled = list(ranked)
        rng.shuffle(shuffled)

        out_fn(format_situation_prompt(sit, shuffled, idx, total))

        chosen_cand = None
        picked_none = False
        skipped = False
        quit_now = False

        while True:
            raw = str(in_fn("Your pick [1-%d, n=none, s=skip, q=quit]: " % len(shuffled))).strip().lower()
            if raw in ("q", "quit", "exit"):
                quit_now = True
                break
            if raw in ("s", "skip", ""):
                skipped = True
                break
            if raw in ("n", "none", "other"):
                picked_none = True
                break
            try:
                num = int(raw)
                if 1 <= num <= len(shuffled):
                    chosen_cand = shuffled[num - 1]
                    break
            except ValueError:
                pass
            out_fn("  Invalid input. Enter a number 1..%d, 'n', 's', or 'q'." % len(shuffled))

        if quit_now:
            break

        model_top1 = ranked[0]
        acc_keys = {_selection_key(a) for a in (sit.get("acceptableSelections") or [])}
        model_vs_gt = (_selection_key(model_top1["selection"]) in acc_keys) if acc_keys else None

        if skipped:
            records.append({
                "id": sit.get("id", "sit_%d" % idx),
                "title": sit.get("title", sit.get("id", "")),
                "difficulty": str(sit.get("difficulty") or "medium").lower(),
                "category": sit.get("category", ""),
                "skipped": True,
                "modelTop1Selection": model_top1["selection"],
                "modelTop1Label": model_top1["label"],
                "modelTop1Prob": model_top1["modelProb"],
                "modelMatchesGroundTruth": model_vs_gt,
            })
            continue

        if picked_none:
            human_sel = None
            human_label = "None of the top %d" % len(shuffled)
            human_rank = None
            human_prob = 0.0
            human_vs_gt = False if acc_keys else None
        else:
            human_sel = chosen_cand["selection"]
            human_label = chosen_cand["label"]
            human_rank = chosen_cand["modelRank"]
            human_prob = chosen_cand["modelProb"]
            human_vs_gt = (_selection_key(human_sel) in acc_keys) if acc_keys else None

        rec = {
            "id": sit.get("id", "sit_%d" % idx),
            "title": sit.get("title", sit.get("id", "")),
            "difficulty": str(sit.get("difficulty") or "medium").lower(),
            "category": sit.get("category", ""),
            "skipped": False,
            "humanPickSelection": human_sel,
            "humanPickLabel": human_label,
            "humanPickModelRank": human_rank,
            "humanPickModelProb": human_prob,
            "modelTop1Selection": model_top1["selection"],
            "modelTop1Label": model_top1["label"],
            "modelTop1Prob": model_top1["modelProb"],
            "rankedTopK": ranked,
            "displayedOrderRanks": [c["modelRank"] for c in shuffled],
            "humanMatchesGroundTruth": human_vs_gt,
            "modelMatchesGroundTruth": model_vs_gt,
        }
        records.append(rec)

        if reveal_each:
            if human_rank == 1:
                out_fn(
                    "  -> MATCH! That WAS the model's #1 pick (%.1f%% confidence)."
                    % (100.0 * model_top1["modelProb"])
                )
            elif human_rank is not None:
                out_fn(
                    "  -> DIFFER: Model's #1 was [%s] (%.1f%%). Your pick [%s] ranked #%d (%.1f%%)."
                    % (
                        model_top1["label"],
                        100.0 * model_top1["modelProb"],
                        human_label,
                        human_rank,
                        100.0 * human_prob,
                    )
                )
            else:
                out_fn(
                    "  -> OUTSIDE TOP %d: Model's #1 was [%s] (%.1f%%)."
                    % (len(shuffled), model_top1["label"], 100.0 * model_top1["modelProb"])
                )
            if sit.get("explanation"):
                out_fn("  Note: %s" % sit["explanation"])

    summary = _compute_wizard_summary(records, name, int(top_k))
    result = {"summary": summary, "records": records}

    out_fn("\n" + "=" * 74)
    out_fn("BLIND EVALUATION SUMMARY  (%s)" % name)
    out_fn("=" * 74)
    out_fn(
        "  Answered: %d/%d  |  Top-1 Agreement: %.1f%% (%d/%d)  |  Top-2: %.1f%%  |  Top-3: %.1f%%  |  MRR: %.3f"
        % (
            summary["answered"],
            summary["totalSituations"],
            100.0 * summary["top1Accuracy"],
            summary["top1Matches"],
            summary["answered"],
            100.0 * summary["top2Accuracy"],
            100.0 * summary["top3Accuracy"],
            summary["mrr"],
        )
    )
    if summary["byDifficulty"]:
        tier_parts = [
            "%s: %.0f%% (%d/%d)"
            % (t.capitalize(), 100.0 * info["top1Accuracy"], info["top1Matches"], info["answered"])
            for t, info in summary["byDifficulty"].items()
        ]
        out_fn("  By tier : " + " | ".join(tier_parts))
    out_fn("=" * 74)
    return result


def build_parser():
    parser = argparse.ArgumentParser(
        prog="magic_cabt.rl.eval_wizard",
        description="Blind Top-5 Shuffled Evaluation Wizard: test an MTG RL model against your own intuition.",
    )
    parser.add_argument(
        "--agent",
        required=True,
        help="Agent spec to evaluate (e.g. 'rl:target/rl/entity_v2_league_red_dimir/best.pt', 'search:...', or 'heuristic').",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top model picks to shuffle and present (default: 5).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for deterministic option shuffling.",
    )
    parser.add_argument(
        "--reveal-at-end",
        action="store_true",
        help="Hide per-question model reveal until the final accuracy summary.",
    )
    parser.add_argument(
        "--custom-file",
        default=None,
        help="Optional path to custom JSON/JSONL tactical situations.",
    )
    parser.add_argument(
        "--custom-only",
        action="store_true",
        help="Only quiz on --custom-file situations.",
    )
    parser.add_argument(
        "--difficulty",
        default=None,
        help="Comma-separated difficulty filter (easy,medium,hard,expert).",
    )
    parser.add_argument(
        "--out-md",
        default=None,
        help="Save the graded blind evaluation report to Markdown.",
    )
    parser.add_argument(
        "--out-json",
        default=None,
        help="Save full blind session JSON (including disagreements) to file.",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    situations = [] if args.custom_only else builtin_situations()
    if args.custom_file:
        situations.extend(load_custom_situations(args.custom_file))
    if args.difficulty:
        wanted = {d.strip().lower() for d in args.difficulty.split(",") if d.strip()}
        situations = [s for s in situations if s.get("difficulty") in wanted]
    if not situations:
        print("No situations matched the filter.", file=sys.stderr)
        return 1

    agent = make_agent(args.agent, seed=args.seed or 1)
    result = run_blind_wizard(
        agent,
        situations,
        top_k=args.top_k,
        seed=args.seed,
        reveal_each=not args.reveal_at_end,
        agent_label=args.agent,
    )

    if args.out_md:
        parent = os.path.dirname(os.path.abspath(args.out_md))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out_md, "w", encoding="utf-8") as handle:
            handle.write(format_wizard_markdown(result) + "\n")
        print("Saved Markdown report to %s" % args.out_md)

    if args.out_json:
        parent = os.path.dirname(os.path.abspath(args.out_json))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2)
        print("Saved JSON report to %s" % args.out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
