"""Unit tests for B-Wand v0.2: 3D gestures, palm glide, pinch-lock, Win32, and custom trainer."""

from dataclasses import dataclass
from pathlib import Path
import tempfile
import unittest

from config import GestureConfig
from controller import DesktopController
from gestures import (
    GestureRecognizer,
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
from main import MODEL_PATH, create_landmarker
from smoother import CursorSmoother
from trainer import CustomGestureTrainer


@dataclass
class Pt:
    x: float
    y: float
    z: float = 0.0


def make_hand(
    wrist=(0.5, 0.8),
    index_up=True,
    middle_up=True,
    ring_up=True,
    pinky_up=True,
    pinch=False,
    right_pinch=False,
    palm_x=None,
    scale=1.0,
):
    wx, wy = wrist
    if palm_x is not None:
        wx = palm_x
    pts = [Pt(wx, wy, 0.0) for _ in range(21)]
    pts[WRIST] = Pt(wx, wy, 0.0)
    pts[INDEX_MCP] = Pt(wx - 0.04 * scale, wy - 0.12 * scale, 0.0)
    pts[MIDDLE_MCP] = Pt(wx, wy - 0.14 * scale, 0.0)
    pts[RING_MCP] = Pt(wx + 0.04 * scale, wy - 0.13 * scale, 0.0)
    pts[PINKY_MCP] = Pt(wx + 0.08 * scale, wy - 0.11 * scale, 0.0)

    def set_finger(mcp_i, pip_i, tip_i, dx, extended):
        mx, my = pts[mcp_i].x, pts[mcp_i].y
        pts[pip_i] = Pt(mx + dx * 0.2 * scale, my - 0.08 * scale, 0.0)
        if extended:
            # Straight upward: ~180 deg angle at PIP
            pts[tip_i] = Pt(mx + dx * 0.2 * scale, my - 0.17 * scale, 0.0)
        else:
            # Curled back toward palm: sharp angle (< 90 deg) at PIP
            pts[tip_i] = Pt(mx + dx * 0.2 * scale, my - 0.01 * scale, -0.02 * scale)

    set_finger(INDEX_MCP, INDEX_PIP, INDEX_TIP, -0.02, index_up)
    set_finger(MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP, 0.00, middle_up)
    set_finger(RING_MCP, RING_PIP, RING_TIP, 0.02, ring_up)
    set_finger(PINKY_MCP, PINKY_PIP, PINKY_TIP, 0.04, pinky_up)

    if pinch:
        pts[THUMB_TIP] = Pt(pts[INDEX_TIP].x + 0.01 * scale, pts[INDEX_TIP].y + 0.01 * scale, 0.0)
    elif right_pinch:
        pts[THUMB_TIP] = Pt(pts[MIDDLE_TIP].x + 0.01 * scale, pts[MIDDLE_TIP].y + 0.01 * scale, 0.0)
    else:
        pts[THUMB_TIP] = Pt(wx - 0.15 * scale, wy - 0.10 * scale, 0.0)

    return pts


class BWandTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GestureConfig(dry_run=True)
        self.rec = GestureRecognizer(self.cfg)

    def test_smoother_deadzone_and_tracking(self) -> None:
        smoother = CursorSmoother(deadzone_px=2.0)
        x1, y1 = smoother.update(100.0, 200.0, 1.0)
        # Micro jitter inside deadzone stays locked
        x_still, y_still = smoother.update(100.5, 200.5, 1.03)
        self.assertEqual((x_still, y_still), (x1, y1))
        # Real move glides smoothly
        x2, y2 = smoother.update(150.0, 240.0, 1.06)
        self.assertGreater(x2, 100.0)
        self.assertGreater(y2, 200.0)

    def test_whole_hand_palm_glide(self) -> None:
        open_hand = make_hand(index_up=True, middle_up=True, ring_up=True, pinky_up=True)
        res = self.rec.update([open_hand], 1.0)
        self.assertEqual(res.mode, "HAND GLIDE")
        self.assertIsNotNone(res.cursor_norm)

    def test_fist_freezes_cursor(self) -> None:
        fist = make_hand(index_up=False, middle_up=False, ring_up=False, pinky_up=False)
        res = self.rec.update([fist], 1.0)
        self.assertEqual(res.mode, "FIST (REST)")
        self.assertIsNone(res.cursor_norm)

    def test_pinch_click_and_drag(self) -> None:
        pinched = make_hand(pinch=True)
        released = make_hand(pinch=False)

        r1 = self.rec.update([pinched], 1.0)
        self.assertEqual(r1.mode, "PINCH")
        r2 = self.rec.update([released], 1.1)
        self.assertIn(("click", None), r2.actions)

        # Hold pinch -> drag -> drop
        self.rec.update([pinched], 2.0)
        r_hold = self.rec.update([pinched], 2.4)
        self.assertIn(("mouse_down", None), r_hold.actions)
        self.assertEqual(r_hold.mode, "DRAG")

        r_drop = self.rec.update([released], 2.6)
        self.assertIn(("mouse_up", None), r_drop.actions)

    def test_open_hand_swipe_right(self) -> None:
        actions = []
        for idx, x in enumerate([0.28, 0.36, 0.45, 0.54]):
            palm = make_hand(palm_x=x, index_up=True, middle_up=True, ring_up=True, pinky_up=True)
            res = self.rec.update([palm], 3.0 + idx * 0.04)
            actions.extend(res.actions)
        self.assertIn(("swipe_right", None), actions)

    def test_two_finger_scroll(self) -> None:
        h1 = make_hand(wrist=(0.5, 0.70), index_up=True, middle_up=True, ring_up=False, pinky_up=False)
        h2 = make_hand(wrist=(0.5, 0.65), index_up=True, middle_up=True, ring_up=False, pinky_up=False)
        self.rec.update([h1], 4.0)
        res = self.rec.update([h2], 4.05)
        self.assertEqual(res.mode, "SCROLL (2 FINGERS)")
        self.assertTrue(any(a == "scroll" and int(v) > 0 for a, v in res.actions))

    def test_two_hand_zoom(self) -> None:
        h1 = make_hand(wrist=(0.35, 0.7))
        h2 = make_hand(wrist=(0.65, 0.7))
        self.rec.update([h1, h2], 5.0)

        h1_wide = make_hand(wrist=(0.25, 0.7))
        h2_wide = make_hand(wrist=(0.75, 0.7))
        r_in = self.rec.update([h1_wide, h2_wide], 5.15)
        self.assertIn(("zoom", 1), r_in.actions)

        h1_close = make_hand(wrist=(0.38, 0.7))
        h2_close = make_hand(wrist=(0.62, 0.7))
        r_out = self.rec.update([h1_close, h2_close], 5.30)
        self.assertIn(("zoom", -1), r_out.actions)

    def test_custom_gesture_trainer_record_save_and_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom_gestures.json"
            trainer = CustomGestureTrainer(path, match_threshold=0.35, confirm_frames=3, cooldown_seconds=0.5)

            # Record a distinct "rock/horns" pose (index + pinky up)
            pose_small = make_hand(index_up=True, middle_up=False, ring_up=False, pinky_up=True, scale=0.8)
            for _ in range(5):
                trainer.add_sample("PLAY_PAUSE", pose_small)
            trainer.save()

            # Reload from disk and test at a different scale & screen position (invariance!)
            reloaded = CustomGestureTrainer(path, match_threshold=0.35, confirm_frames=3, cooldown_seconds=0.5)
            pose_large_shifted = make_hand(
                wrist=(0.25, 0.55), index_up=True, middle_up=False, ring_up=False, pinky_up=True, scale=1.35
            )
            lbl, dist = reloaded.predict(pose_large_shifted)
            self.assertEqual(lbl, "PLAY_PAUSE")
            self.assertLess(dist, 0.05)

            # Requires 3 steady frames to trigger
            self.assertIsNone(reloaded.detect_triggered(pose_large_shifted, 1.0))
            self.assertIsNone(reloaded.detect_triggered(pose_large_shifted, 1.03))
            self.assertEqual(reloaded.detect_triggered(pose_large_shifted, 1.06), "PLAY_PAUSE")

    def test_controller_dry_run(self) -> None:
        ctrl = DesktopController(self.cfg)
        sx, sy = ctrl.map_to_screen(0.5, 0.5)
        self.assertAlmostEqual(sx, (ctrl.screen_w - 1) / 2, delta=1.0)
        self.assertAlmostEqual(sy, (ctrl.screen_h - 1) / 2, delta=1.0)
        ctrl.execute("PLAY_PAUSE")
        self.assertEqual(ctrl.last_action_label, "PLAY_PAUSE")

    def test_mediapipe_landmarker_loads(self) -> None:
        if not MODEL_PATH.exists():
            self.skipTest("Model file not downloaded yet")
        landmarker = create_landmarker(MODEL_PATH)
        landmarker.close()


if __name__ == "__main__":
    unittest.main()
