"""Render a recorded XMage CABT replay as a 1280x720 HD spectator MP4 video.

Draws both battlefields (creatures with P/T & tapped badges, enchantments,
artifacts, grouped lands), both players' visible hands (stitched from each
seat's perspective frames for omni-perspective spectator viewing), the Stack,
turn/phase/life HUD, the exact XMage legal options with the chosen action
highlighted, a live play-by-play log, and the 6-factor Strategic Causal Model
telemetry bars.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

from magic_cabt.rl.causal_reward import (
    CAUSAL_FACTOR_NAMES,
    StrategicCausalModel,
)

__all__ = ["render_match_video"]

W, H = 1280, 720
BG = (16, 19, 24)
PANEL = (24, 29, 38)
BORDER = (48, 56, 72)
TEXT = (232, 236, 244)
MUTED = (144, 156, 176)
ACCENT = (96, 165, 250)
GREEN = (52, 211, 153)
RED = (248, 113, 113)
AMBER = (251, 191, 36)
PURPLE = (167, 139, 250)
CYAN = (34, 211, 238)

_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_BOLD_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/SFNS.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)


def _load_font(size, bold=False):
    for path in (_BOLD_CANDIDATES if bold else _FONT_CANDIDATES):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _trunc(text, max_chars):
    text = str(text or "")
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def _player_by_name(current, name):
    for p in (current or {}).get("players") or []:
        if isinstance(p, dict) and p.get("name") == name:
            return p
    return {}


def _card_names_in_hand(player):
    out = []
    for c in (player or {}).get("hand") or []:
        if isinstance(c, dict):
            n = c.get("name") or (c.get("ref") or {}).get("name")
            if n:
                out.append(str(n))
    return out


def _group_battlefield(current, controller_id):
    lands = []
    nonlands = []
    for obj in (current or {}).get("battlefield") or []:
        if not isinstance(obj, dict):
            continue
        cid = obj.get("controllerId") or (obj.get("ref") or {}).get("controllerId")
        if cid != controller_id:
            continue
        ref = obj.get("ref") if isinstance(obj.get("ref"), dict) else {}
        name = str(obj.get("name") or ref.get("name") or "Permanent")
        types = [str(t).upper() for t in (obj.get("cardTypes") or [])]
        tapped = bool(obj.get("tapped"))
        if "LAND" in types and "CREATURE" not in types:
            lands.append((name, tapped))
        else:
            nonlands.append({
                "name": name,
                "types": types,
                "tapped": tapped,
                "power": obj.get("power"),
                "toughness": obj.get("toughness"),
                "counters": obj.get("counters") or {},
            })
    return lands, nonlands


def _draw_seat_panel(draw, box, player, seat_label, agent_tag, known_hand,
                     current, is_active, is_acting, fonts):
    x0, y0, x1, y1 = box
    border_col = AMBER if is_acting else (ACCENT if is_active else BORDER)
    draw.rounded_rectangle(box, radius=10, fill=PANEL, outline=border_col, width=2)

    life = player.get("life", 20)
    h_cnt = player.get("handCount", len(known_hand))
    lib_cnt = player.get("libraryCount", "?")
    gy_cnt = player.get("graveyardCount", 0)
    pid = player.get("playerId")

    # Header bar
    hdr_col = (34, 44, 62) if is_acting else (30, 36, 48)
    draw.rounded_rectangle([x0 + 2, y0 + 2, x1 - 2, y0 + 44], radius=8, fill=hdr_col)

    life_col = GREEN if (isinstance(life, int) and life >= 12) else (AMBER if (isinstance(life, int) and life >= 6) else RED)
    draw.rounded_rectangle([x0 + 10, y0 + 6, x0 + 74, y0 + 40], radius=6, fill=(18, 22, 30), outline=life_col, width=2)
    draw.text((x0 + 22, y0 + 10), str(life), fill=life_col, font=fonts["life"])

    tag = "%s  [%s]" % (seat_label, agent_tag)
    draw.text((x0 + 86, y0 + 8), tag, fill=TEXT, font=fonts["h2"])
    status_bits = []
    if is_active:
        status_bits.append("ACTIVE TURN")
    if is_acting:
        status_bits.append("DECIDING")
    meta = "Hand: %s   Lib: %s   GY: %s" % (h_cnt, lib_cnt, gy_cnt)
    if status_bits:
        meta += "   |   " + " · ".join(status_bits)
    draw.text((x0 + 86, y0 + 27), meta, fill=AMBER if is_acting else MUTED, font=fonts["sm"])

    # Hand strip
    hand_y = y0 + 50
    draw.text((x0 + 12, hand_y + 3), "HAND:", fill=MUTED, font=fonts["xs"])
    hx = x0 + 58
    if known_hand:
        for cname in known_hand[:7]:
            pill = _trunc(cname, 17)
            pw = max(62, len(pill) * 6 + 14)
            if hx + pw > x1 - 12:
                draw.text((hx, hand_y + 3), "+more", fill=MUTED, font=fonts["xs"])
                break
            draw.rounded_rectangle([hx, hand_y, hx + pw, hand_y + 22], radius=5, fill=(36, 44, 58), outline=(68, 80, 102))
            draw.text((hx + 6, hand_y + 4), pill, fill=(215, 226, 244), font=fonts["xs"])
            hx += pw + 5
    else:
        draw.text((hx, hand_y + 3), "(%s cards)" % h_cnt, fill=MUTED, font=fonts["xs"])

    lands, nonlands = _group_battlefield(current, pid)

    # Non-land permanents grid
    ny = hand_y + 30
    nx = x0 + 12
    card_w, card_h = 122, 66
    if not nonlands:
        draw.text((nx, ny + 18), "No non-land permanents in play", fill=(84, 94, 114), font=fonts["sm"])
    else:
        for perm in nonlands[:12]:
            if nx + card_w > x1 - 10:
                nx = x0 + 12
                ny += card_h + 6
                if ny + card_h > y1 - 36:
                    break
            types = perm["types"]
            is_cre = "CREATURE" in types
            is_art = "ARTIFACT" in types
            is_enc = "ENCHANTMENT" in types
            fill_c = (44, 34, 48) if perm["tapped"] else ((28, 44, 38) if is_cre else ((46, 40, 26) if is_art else (30, 38, 56)))
            out_c = AMBER if perm["tapped"] else (GREEN if is_cre else (CYAN if is_art else PURPLE))
            draw.rounded_rectangle([nx, ny, nx + card_w, ny + card_h], radius=6, fill=fill_c, outline=out_c, width=2)
            draw.text((nx + 6, ny + 5), _trunc(perm["name"], 17), fill=TEXT, font=fonts["xs_b"])
            tline = "TAPPED" if perm["tapped"] else ("/".join(types[:2]).title() if types else "Perm")
            draw.text((nx + 6, ny + 22), _trunc(tline, 18), fill=AMBER if perm["tapped"] else MUTED, font=fonts["xs"])
            if is_cre:
                pt = "%s/%s" % (perm.get("power", 0), perm.get("toughness", 0))
                draw.rounded_rectangle([nx + card_w - 38, ny + card_h - 22, nx + card_w - 5, ny + card_h - 5], radius=4, fill=(16, 20, 26), outline=GREEN)
                draw.text((nx + card_w - 32, ny + card_h - 20), pt, fill=GREEN, font=fonts["xs_b"])
            elif perm["counters"]:
                ct = ",".join("%s:%s" % (k[:3], v) for k, v in list(perm["counters"].items())[:2])
                draw.text((nx + 6, ny + 44), _trunc(ct, 18), fill=CYAN, font=fonts["xs"])
            nx += card_w + 6

    # Lands strip at bottom of seat panel
    ly = y1 - 30
    draw.text((x0 + 12, ly + 4), "LANDS (%d):" % len(lands), fill=MUTED, font=fonts["xs"])
    lx = x0 + 82
    land_counts = Counter()
    land_tapped = Counter()
    for lname, tapped in lands:
        land_counts[lname] += 1
        if tapped:
            land_tapped[lname] += 1
    for lname, cnt in sorted(land_counts.items()):
        tcnt = land_tapped[lname]
        chip = "%s x%d%s" % (_trunc(lname, 14), cnt, (" (%dT)" % tcnt) if tcnt else "")
        cw = max(64, len(chip) * 6 + 12)
        if lx + cw > x1 - 10:
            draw.text((lx, ly + 4), "+more", fill=MUTED, font=fonts["xs"])
            break
        draw.rounded_rectangle([lx, ly, lx + cw, ly + 22], radius=5,
                               fill=(38, 36, 28) if tcnt == cnt else (28, 38, 32),
                               outline=(110, 96, 62) if tcnt == cnt else (64, 110, 82))
        draw.text((lx + 6, ly + 4), chip, fill=AMBER if tcnt == cnt else (200, 232, 210), font=fonts["xs"])
        lx += cw + 5


def render_match_video(replay_json_path, out_mp4_path, title="2015 Modern: UR Splinter Twin vs Birthing Pod",
                       seat_names=("Twin", "Pod"), agent_tags=("CGFA-PPO", "Heuristic"),
                       seconds_per_frame=1.1, max_frames=140):
    """Render a recorded match JSON into an H.264 MP4 spectator video."""
    with open(replay_json_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    frames = payload.get("frames") or []
    if not frames:
        raise ValueError("replay has no frames to render")

    if len(frames) > max_frames:
        # Keep opening turns + evenly sampled middle + full endgame!
        head = frames[:24]
        tail = frames[-40:]
        mid = frames[24:-40]
        keep_mid = max(1, max_frames - len(head) - len(tail))
        step = max(1, len(mid) // keep_mid)
        frames = head + mid[::step][:keep_mid] + tail

    scm = StrategicCausalModel()
    fonts = {
        "title": _load_font(20, bold=True),
        "h2": _load_font(15, bold=True),
        "life": _load_font(24, bold=True),
        "sm": _load_font(12, bold=False),
        "sm_b": _load_font(12, bold=True),
        "xs": _load_font(11, bold=False),
        "xs_b": _load_font(11, bold=True),
    }

    known_hands = {seat_names[0]: [], seat_names[1]: []}
    action_log = []

    os.makedirs(os.path.dirname(os.path.abspath(out_mp4_path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        png_paths = []
        for fi, fr in enumerate(frames):
            obs = fr["observation"]
            cur = obs.get("current") or {}
            sel = obs.get("select") or {}
            seat = fr.get("seat", 0)
            chosen = fr.get("selected") or []
            opts = sel.get("option") or []

            p0 = _player_by_name(cur, seat_names[0])
            p1 = _player_by_name(cur, seat_names[1])
            h0 = _card_names_in_hand(p0)
            h1 = _card_names_in_hand(p1)
            if h0 or p0.get("handCount") == 0:
                known_hands[seat_names[0]] = h0
            if h1 or p1.get("handCount") == 0:
                known_hands[seat_names[1]] = h1

            chosen_str = (
                ", ".join(str(opts[i].get("label") or opts[i].get("type")) for i in chosen if 0 <= i < len(opts))
                if chosen else "Choose none / Pass"
            )
            turn = cur.get("turnNumber", "?")
            phase = cur.get("phase", "")
            step_name = cur.get("step", "")
            action_log.append("T%s %s: %s" % (turn, seat_names[seat], _trunc(chosen_str, 34)))

            img = Image.new("RGB", (W, H), BG)
            draw = ImageDraw.Draw(img)

            # Top header bar (right-align turn/phase cleanly so it never overlaps title)
            draw.rectangle([0, 0, W, 46], fill=(12, 14, 19))
            draw.line([0, 46, W, 46], fill=BORDER, width=1)
            draw.text((16, 12), _trunc(title, 56), fill=TEXT, font=fonts["title"])
            turn_txt = "Turn %s  |  %s  |  Decision %d/%d" % (
                turn, step_name or phase, fi + 1, len(frames)
            )
            tb = draw.textbbox((0, 0), turn_txt, font=fonts["h2"])
            tw = tb[2] - tb[0]
            draw.text((W - tw - 16, 14), turn_txt, fill=AMBER, font=fonts["h2"])

            active_id = cur.get("activePlayerId")
            # Seat 1 (Top: Birthing Pod)
            _draw_seat_panel(
                draw, (14, 56, 876, 348), p1, seat_names[1], agent_tags[1],
                known_hands[seat_names[1]], cur,
                is_active=(p1.get("playerId") == active_id),
                is_acting=(seat == 1),
                fonts=fonts,
            )

            # Center Stack bar
            stack = cur.get("stack") or []
            s_fill = (52, 30, 64) if stack else (20, 24, 32)
            s_out = PURPLE if stack else BORDER
            draw.rounded_rectangle([14, 356, 876, 396], radius=8, fill=s_fill, outline=s_out, width=2 if stack else 1)
            if stack:
                items = []
                for sobj in reversed(stack[-4:]):
                    if isinstance(sobj, dict):
                        sn = sobj.get("name") or (sobj.get("ref") or {}).get("name") or "Spell/Ability"
                        items.append(str(sn))
                stack_str = "STACK (%d):  " % len(stack) + "  ->  ".join(items)
                draw.text((26, 368), _trunc(stack_str, 108), fill=(242, 228, 255), font=fonts["sm_b"])
            else:
                draw.text((26, 368), "STACK: empty", fill=MUTED, font=fonts["sm"])

            # Seat 0 (Bottom: UR Splinter Twin)
            _draw_seat_panel(
                draw, (14, 404, 876, 706), p0, seat_names[0], agent_tags[0],
                known_hands[seat_names[0]], cur,
                is_active=(p0.get("playerId") == active_id),
                is_acting=(seat == 0),
                fonts=fonts,
            )

            # Right panel: Decision + Causal Telemetry + Action Log
            rx0, rx1 = 890, 1266
            # 1. Decision box
            draw.rounded_rectangle([rx0, 56, rx1, 310], radius=10, fill=PANEL, outline=BORDER, width=1)
            draw.text((rx0 + 12, 64), "DECISION: %s (%s)" % (sel.get("type"), seat_names[seat]), fill=AMBER, font=fonts["sm_b"])
            oy = 88
            for idx, opt in enumerate(opts[:8]):
                is_sel = idx in chosen
                bg_c = (20, 64, 48) if is_sel else (30, 36, 48)
                bd_c = GREEN if is_sel else (50, 58, 74)
                draw.rounded_rectangle([rx0 + 10, oy, rx1 - 10, oy + 24], radius=5, fill=bg_c, outline=bd_c)
                prefix = ">> " if is_sel else "   "
                lbl = _trunc(prefix + str(opt.get("label") or opt.get("type")), 44)
                draw.text((rx0 + 16, oy + 5), lbl, fill=GREEN if is_sel else TEXT, font=fonts["xs_b" if is_sel else "xs"])
                oy += 27
            if not chosen and sel.get("minCount") == 0:
                draw.text((rx0 + 14, min(oy + 2, 288)), ">> Chose NONE / Pass optional", fill=GREEN, font=fonts["xs_b"])

            # 2. Causal Model Telemetry (from Seat 0 / Twin perspective)
            draw.rounded_rectangle([rx0, 320, rx1, 514], radius=10, fill=PANEL, outline=BORDER, width=1)
            p0_idx = p0.get("playerIndex", 0)
            factors = scm.extract(obs, perspective_seat=p0_idx)
            pot = scm.potential(factors)
            draw.text((rx0 + 12, 328), "CAUSAL MODEL (%s POV)  Phi=%+.2f" % (seat_names[0], pot),
                      fill=GREEN if pot >= 0 else RED, font=fonts["sm_b"])
            fy = 354
            mid_x = rx0 + 235
            bar_half = 115
            for fname in CAUSAL_FACTOR_NAMES:
                val = float(factors.get(fname, 0.0))
                draw.text((rx0 + 12, fy), fname, fill=MUTED, font=fonts["xs"])
                draw.rectangle([mid_x - bar_half, fy + 2, mid_x + bar_half, fy + 14], fill=(18, 22, 30), outline=(44, 52, 66))
                draw.line([mid_x, fy + 1, mid_x, fy + 15], fill=(90, 102, 124), width=1)
                bw = int(abs(val) * bar_half)
                if bw > 0:
                    if val >= 0:
                        draw.rectangle([mid_x, fy + 3, mid_x + bw, fy + 13], fill=GREEN)
                    else:
                        draw.rectangle([mid_x - bw, fy + 3, mid_x, fy + 13], fill=RED)
                fy += 25

            # 3. Play-by-Play Log
            draw.rounded_rectangle([rx0, 524, rx1, 706], radius=10, fill=PANEL, outline=BORDER, width=1)
            draw.text((rx0 + 12, 532), "RECENT STRATEGIC PLAYS", fill=ACCENT, font=fonts["sm_b"])
            ly = 554
            for line in action_log[-7:]:
                draw.text((rx0 + 12, ly), line, fill=TEXT, font=fonts["xs"])
                ly += 20

            png_path = os.path.join(tmpdir, "frame_%05d.png" % fi)
            img.save(png_path)
            png_paths.append(png_path)

        # Final result slate (hold 3 seconds!)
        res_img = Image.open(png_paths[-1])
        rdraw = ImageDraw.Draw(res_img)
        winner = payload.get("winner")
        w_text = "GAME OVER: %s WINS!" % seat_names[winner] if winner in (0, 1) else (
            "GAME OVER: %s" % (payload.get("result", {}).get("winner") or "Draw / Turn Limit")
        )
        rdraw.rounded_rectangle([240, 310, 680, 390], radius=12, fill=(14, 18, 26), outline=AMBER, width=3)
        rdraw.text((275, 338), w_text, fill=AMBER, font=fonts["title"])
        end_png = os.path.join(tmpdir, "frame_end.png")
        res_img.save(end_png)

        concat_path = os.path.join(tmpdir, "concat.txt")
        with open(concat_path, "w", encoding="utf-8") as cf:
            for p in png_paths:
                cf.write("file '%s'\n" % p)
                cf.write("duration %g\n" % seconds_per_frame)
            cf.write("file '%s'\n" % end_png)
            cf.write("duration 3.0\n")
            cf.write("file '%s'\n" % end_png)

        cmd = [
            "ffmpeg", "-y", "-f", "concat", "-safe", "0",
            "-i", concat_path,
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "30",
            "-movflags", "+faststart",
            out_mp4_path,
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out_mp4_path
