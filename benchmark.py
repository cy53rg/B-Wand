"""B-Wand Objective Benchmark Suite: measures 7 core HCI & performance KPIs across releases."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import time

from config import GestureConfig
from controller import DesktopController
from gestures import (
    GestureRecognizer,
    HandInput,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_TIP,
    WRIST,
)
from intent import IntentEngine

BASE_DIR = Path(__file__).resolve().parent
BENCH_OUT = BASE_DIR / "benchmarks" / "latest.json"


@dataclass
class Pt:
    x: float
    y: float
    z: float = 0.0


def synth_hand(
    wrist=(0.5, 0.78),
    index_up=True,
    middle_up=True,
    ring_up=True,
    pinky_up=True,
    pinch=False,
    edge_on=False,
    tip_z=0.0,
    noise_rng=None,
    noise_std=0.0,
):
    wx, wy = wrist
    pts = [Pt(wx, wy, 0.0) for _ in range(21)]
    pts[WRIST] = Pt(wx, wy, 0.0)
    if edge_on:
        # Turned sideways (common during casual conversation): palm normal has ~0 Z
        pts[INDEX_MCP] = Pt(wx, wy - 0.12, -0.04)
        pts[MIDDLE_MCP] = Pt(wx, wy - 0.14, 0.0)
        pts[RING_MCP] = Pt(wx, wy - 0.13, 0.04)
        pts[PINKY_MCP] = Pt(wx, wy - 0.11, 0.08)
    else:
        pts[INDEX_MCP] = Pt(wx - 0.04, wy - 0.12, 0.0)
        pts[MIDDLE_MCP] = Pt(wx, wy - 0.14, 0.0)
        pts[RING_MCP] = Pt(wx + 0.04, wy - 0.13, 0.0)
        pts[PINKY_MCP] = Pt(wx + 0.08, wy - 0.11, 0.0)

    def set_finger(mcp_i, pip_i, tip_i, dx, extended):
        mx, my, mz = pts[mcp_i].x, pts[mcp_i].y, pts[mcp_i].z
        pts[pip_i] = Pt(mx + dx * 0.2, my - 0.08, mz)
        if extended:
            pts[tip_i] = Pt(mx + dx * 0.2, my - 0.17, mz + (tip_z if tip_i == INDEX_TIP else 0.0))
        else:
            pts[tip_i] = Pt(mx + dx * 0.2, my - 0.01, mz - 0.02)

    set_finger(INDEX_MCP, INDEX_PIP, INDEX_TIP, -0.02, index_up)
    set_finger(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP, 0.00, middle_up)
    set_finger(RING_MCP, RING_PIP, RING_TIP, 0.02, ring_up)
    set_finger(PINKY_MCP, PINKY_PIP, PINKY_TIP, 0.04, pinky_up)

    if pinch:
        pts[THUMB_TIP] = Pt(pts[INDEX_TIP].x + 0.01, pts[INDEX_TIP].y + 0.01, pts[INDEX_TIP].z)
    else:
        pts[THUMB_TIP] = Pt(wx - 0.15, wy - 0.10, 0.0)

    if noise_rng is not None and noise_std > 0.0:
        for p in pts:
            p.x += noise_rng.gauss(0.0, noise_std)
            p.y += noise_rng.gauss(0.0, noise_std)
            p.z += noise_rng.gauss(0.0, noise_std * 0.5)

    return pts


def run_benchmark(version: str = "v0.3") -> dict:
    cfg = GestureConfig(dry_run=True)
    rng = random.Random(42)

    # 1. Pipeline CPU Latency (ms/frame over 300 frames)
    intent = IntentEngine(cfg)
    rec = GestureRecognizer(cfg)
    ctrl = DesktopController(cfg)
    ctrl.center_cursor()

    t0 = time.perf_counter()
    for i in range(300):
        now = 1.0 + i * (1.0 / 30.0)
        h = HandInput(synth_hand(wrist=(0.5 + 0.05 * math.sin(i * 0.1), 0.78)), "Right")
        st = intent.update(h.landmarks, now)
        if st.engaged:
            res = rec.update([h], now)
            if res.cursor_delta is not None:
                ctrl.move_cursor_relative(res.cursor_delta[0], res.cursor_delta[1], now, res.precision_clutch)
    latency_ms = (time.perf_counter() - t0) * 1000.0 / 300.0

    # 2. Cursor Stability / Jitter (px RMS during 3s steady hold with realistic webcam noise)
    rec = GestureRecognizer(cfg)
    ctrl = DesktopController(cfg)
    ctrl.center_cursor()
    positions = []
    for i in range(90):
        now = 10.0 + i * (1.0 / 30.0)
        h = HandInput(synth_hand(wrist=(0.5, 0.80), noise_rng=rng, noise_std=0.0018), "Right")
        res = rec.update([h], now)
        if res.cursor_delta is not None:
            pos = ctrl.move_cursor_relative(res.cursor_delta[0], res.cursor_delta[1], now)
            positions.append(pos)
    mean_x = sum(p[0] for p in positions) / max(len(positions), 1)
    mean_y = sum(p[1] for p in positions) / max(len(positions), 1)
    jitter_rms_px = math.sqrt(
        sum((p[0] - mean_x) ** 2 + (p[1] - mean_y) ** 2 for p in positions) / max(len(positions), 1)
    )

    # 3. Pinch-Click Drift (px moved between pinch approach and click release)
    rec = GestureRecognizer(cfg)
    ctrl = DesktopController(cfg)
    ctrl.center_cursor()
    start_pos = (ctrl.cursor_x, ctrl.cursor_y)
    # Approach & pinch with realistic slight hand shift (0.008 norm)
    for i, (wx, is_pinch) in enumerate([(0.500, False), (0.504, True), (0.508, True), (0.506, False)]):
        now = 20.0 + i * 0.05
        h = HandInput(synth_hand(wrist=(wx, 0.78), pinch=is_pinch), "Right")
        res = rec.update([h], now)
        if res.cursor_delta is not None:
            ctrl.move_cursor_relative(res.cursor_delta[0], res.cursor_delta[1], now)
    click_drift_px = math.hypot(ctrl.cursor_x - start_pos[0], ctrl.cursor_y - start_pos[1])

    # 4. Core Gesture Recognition Suite (7 gestures)
    passed = 0
    total = 7

    # 4a. Quick pinch click
    rec = GestureRecognizer(cfg)
    rec.update([HandInput(synth_hand(pinch=True), "Right")], 1.0)
    r = rec.update([HandInput(synth_hand(pinch=False), "Right")], 1.1)
    if ("click", None) in r.actions:
        passed += 1

    # 4b. Grab-and-Carry (Open -> Fist -> Carry -> Open)
    rec = GestureRecognizer(cfg)
    rec.update([HandInput(synth_hand(index_up=True, middle_up=True, ring_up=True, pinky_up=True), "Right")], 1.0)
    rec.update([HandInput(synth_hand(index_up=False, middle_up=False, ring_up=False, pinky_up=False), "Right")], 1.05)
    r_grab = rec.update([HandInput(synth_hand(index_up=False, middle_up=False, ring_up=False, pinky_up=False), "Right")], 1.25)
    r_drop = rec.update([HandInput(synth_hand(index_up=True, middle_up=True, ring_up=True, pinky_up=True), "Right")], 1.40)
    if ("mouse_down", None) in r_grab.actions and ("mouse_up", None) in r_drop.actions:
        passed += 1

    # 4c. Swipe Right (fast intentional open-palm flick)
    rec = GestureRecognizer(cfg)
    acts = []
    for k, x in enumerate([0.22, 0.31, 0.40, 0.49]):
        acts.extend(rec.update([HandInput(synth_hand(wrist=(x, 0.78)), "Right")], 2.0 + k * 0.035).actions)
    if ("swipe_right", None) in acts:
        passed += 1

    # 4d. Two-Finger Scroll
    rec = GestureRecognizer(cfg)
    rec.update([HandInput(synth_hand(wrist=(0.5, 0.72), index_up=True, middle_up=True, ring_up=False, pinky_up=False), "Right")], 3.0)
    r_sc = rec.update([HandInput(synth_hand(wrist=(0.5, 0.67), index_up=True, middle_up=True, ring_up=False, pinky_up=False), "Right")], 3.05)
    if any(a == "scroll" and int(v) > 0 for a, v in r_sc.actions):
        passed += 1

    # 4e. Two-Hand Zoom
    rec = GestureRecognizer(cfg)
    rec.update([HandInput(synth_hand(wrist=(0.35, 0.75)), "Left"), HandInput(synth_hand(wrist=(0.65, 0.75)), "Right")], 4.0)
    r_zm = rec.update([HandInput(synth_hand(wrist=(0.25, 0.75)), "Left"), HandInput(synth_hand(wrist=(0.75, 0.75)), "Right")], 4.15)
    if ("zoom", 1) in r_zm.actions:
        passed += 1

    # 4f. Bimanual Virtual Desktop Switch
    rec = GestureRecognizer(cfg)
    b_acts = []
    for k, dx in enumerate([0.0, 0.06, 0.12, 0.18]):
        b_acts.extend(
            rec.update(
                [HandInput(synth_hand(wrist=(0.30 + dx, 0.75)), "Left"), HandInput(synth_hand(wrist=(0.55 + dx, 0.75)), "Right")],
                5.0 + k * 0.04,
            ).actions
        )
    if ("desktop_next", None) in b_acts:
        passed += 1

    # 4g. Point-and-Tap Z-Impulse
    cfg_pt = GestureConfig(dry_run=True, default_mode="POINT_TAP")
    rec = GestureRecognizer(cfg_pt)
    pt_acts = []
    for k, tz in enumerate([0.0, -0.04, -0.09, -0.15]):
        pt_acts.extend(
            rec.update(
                [HandInput(synth_hand(index_up=True, middle_up=False, ring_up=False, pinky_up=False, tip_z=tz), "Right")],
                6.0 + k * 0.03,
            ).actions
        )
    if ("click", None) in pt_acts:
        passed += 1

    gesture_accuracy_pct = (passed / total) * 100.0

    # 5. Midas Touch Rejection Rate (3s of chaotic edge-on talking waves)
    intent = IntentEngine(cfg)
    rec = GestureRecognizer(cfg)
    false_triggers = 0
    total_casual_frames = 90
    for i in range(total_casual_frames):
        now = 30.0 + i * (1.0 / 30.0)
        # Rapid chaotic sideways hand waving
        wx = 0.5 + 0.18 * math.sin(i * 1.1)
        wy = 0.75 + 0.10 * math.cos(i * 1.4)
        h = HandInput(synth_hand(wrist=(wx, wy), edge_on=True, pinch=(i % 7 == 0)), "Right")
        st = intent.update(h.landmarks, now)
        if st.engaged:
            res = rec.update([h], now)
            if res.actions:
                false_triggers += len(res.actions)
    midas_rejection_pct = 100.0 if false_triggers == 0 else max(0.0, 100.0 - false_triggers * 10.0)

    # 6. Relaxed-Posture Corner Reach (%) - hand stays low in bottom 30% of camera (y in [0.72, 0.92])
    rec = GestureRecognizer(cfg)
    ctrl = DesktopController(cfg)
    ctrl.center_cursor()
    corners_hit = set()
    # Small comfortable wrist sweeps in bottom-third of frame (relaxed glide speed)
    sweeps = [
        [(0.50 - k * 0.025, 0.90 - k * 0.015) for k in range(14)],  # Top-Left
        [(0.25 + k * 0.030, 0.80) for k in range(18)],              # Top-Right
        [(0.68, 0.70 + k * 0.016) for k in range(18)],              # Bottom-Right
        [(0.68 - k * 0.030, 0.92) for k in range(18)],              # Bottom-Left
    ]
    t = 40.0
    for path in sweeps:
        rec._prev_palm = None
        rec._palm_filter.reset()
        for wx, wy in path:
            t += 0.033
            res = rec.update([HandInput(synth_hand(wrist=(wx, wy)), "Right")], t)
            if res.cursor_delta is not None:
                ctrl.move_cursor_relative(res.cursor_delta[0], res.cursor_delta[1], t)
            if ctrl.cursor_x < ctrl.screen_w * 0.08 and ctrl.cursor_y < ctrl.screen_h * 0.08:
                corners_hit.add("TL")
            if ctrl.cursor_x > ctrl.screen_w * 0.92 and ctrl.cursor_y < ctrl.screen_h * 0.08:
                corners_hit.add("TR")
            if ctrl.cursor_x > ctrl.screen_w * 0.92 and ctrl.cursor_y > ctrl.screen_h * 0.92:
                corners_hit.add("BR")
            if ctrl.cursor_x < ctrl.screen_w * 0.08 and ctrl.cursor_y > ctrl.screen_h * 0.92:
                corners_hit.add("BL")
    relaxed_reach_pct = (len(corners_hit) / 4.0) * 100.0

    # Composite B-Wand Score (0 to 100)
    score = (
        0.15 * max(0.0, 100.0 - latency_ms * 10.0)
        + 0.15 * max(0.0, 100.0 - jitter_rms_px * 12.0)
        + 0.15 * max(0.0, 100.0 - click_drift_px * 8.0)
        + 0.25 * gesture_accuracy_pct
        + 0.15 * midas_rejection_pct
        + 0.15 * relaxed_reach_pct
    )

    report = {
        "version": version,
        "latency_ms": round(latency_ms, 3),
        "jitter_rms_px": round(jitter_rms_px, 2),
        "click_drift_px": round(click_drift_px, 2),
        "gesture_accuracy_pct": round(gesture_accuracy_pct, 1),
        "midas_rejection_pct": round(midas_rejection_pct, 1),
        "false_triggers": false_triggers,
        "relaxed_reach_pct": round(relaxed_reach_pct, 1),
        "overall_score": round(score, 1),
    }

    BENCH_OUT.parent.mkdir(parents=True, exist_ok=True)
    BENCH_OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run B-Wand objective KPI benchmark")
    parser.add_argument("--version", default="v0.3", help="Version tag for the report")
    args = parser.parse_args()
    report = run_benchmark(args.version)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
