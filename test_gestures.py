"""Unit tests for gesture recognition, smoothing, and MediaPipe model loading."""

from dataclasses import dataclass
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
    PINKY_PIP,
    PINKY_TIP,
    RING_PIP,
    RING_TIP,
    THUMB_TIP,
    WRIST,
)
from main import MODEL_PATH, create_landmarker
from smoother import CursorSmoother


@dataclass
class Pt:
    x: float
    y: float
    z: float = 0.0


def make_hand(
    wrist=(0.5, 0.8),
    index_up=True,
    middle_up=False,
    ring_up=False,
    pinky_up=False,
    pinch=False,
    index_tip=None,
    palm_x=None,
):
    wx, wy = wrist
    if palm_x is not None:
        wx = palm_x
    pts = [Pt(wx, wy) for _ in range(21)]
    pts[WRIST] = Pt(wx, wy)
    pts[INDEX_MCP] = Pt(wx - 0.04, wy - 0.12)
    pts[MIDDLE_MCP] = Pt(wx, wy - 0.14)  # hand scale = 0.14

    def set_finger(pip_i, tip_i, dx, extended):
        pts[pip_i] = Pt(wx + dx, wy - 0.22)
        if extended:
            pts[tip_i] = Pt(wx + dx, wy - 0.34)
        else:
            pts[tip_i] = Pt(wx + dx, wy - 0.14)

    set_finger(INDEX_PIP, INDEX_TIP, -0.04, index_up)
    set_finger(MIDDLE_PIP, MIDDLE_TIP, 0.00, middle_up)
    set_finger(RING_PIP, RING_TIP, 0.04, ring_up)
    set_finger(PINKY_PIP, PINKY_TIP, 0.08, pinky_up)

    if index_tip is not None:
        pts[INDEX_TIP] = Pt(index_tip[0], index_tip[1])

    if pinch:
        pts[THUMB_TIP] = Pt(pts[INDEX_TIP].x + 0.01, pts[INDEX_TIP].y + 0.01)
    else:
        pts[THUMB_TIP] = Pt(wx - 0.14, wy - 0.12)

    return pts


class GestureControllerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GestureConfig(dry_run=True)
        self.rec = GestureRecognizer(self.cfg)

    def test_smoother_tracks_motion(self) -> None:
        smoother = CursorSmoother()
        x1, y1 = smoother.update(100.0, 200.0, 1.0)
        x2, y2 = smoother.update(120.0, 220.0, 1.033)
        self.assertEqual((x1, y1), (100.0, 200.0))
        self.assertGreater(x2, 100.0)
        self.assertLessEqual(x2, 120.0)
        self.assertGreater(y2, 200.0)

    def test_fist_pauses_cursor(self) -> None:
        fist = make_hand(index_up=False, middle_up=False, ring_up=False, pinky_up=False)
        res = self.rec.update([fist], 1.0)
        self.assertEqual(res.mode, "FIST (HOLD/REST)")
        self.assertIsNone(res.cursor_norm)

    def test_quick_pinch_triggers_click(self) -> None:
        pinched = make_hand(index_up=True, pinch=True)
        released = make_hand(index_up=True, pinch=False)

        r1 = self.rec.update([pinched], 1.0)
        self.assertEqual(r1.mode, "PINCH")
        r2 = self.rec.update([released], 1.1)
        self.assertIn(("click", None), r2.actions)

    def test_hold_pinch_triggers_drag_and_drop(self) -> None:
        pinched = make_hand(index_up=True, pinch=True)
        released = make_hand(index_up=True, pinch=False)

        self.rec.update([pinched], 1.0)
        r_hold = self.rec.update([pinched], 1.45)
        self.assertIn(("mouse_down", None), r_hold.actions)
        self.assertEqual(r_hold.mode, "DRAG")

        r_drop = self.rec.update([released], 1.6)
        self.assertIn(("mouse_up", None), r_drop.actions)

    def test_open_palm_swipe_right(self) -> None:
        actions = []
        for idx, x in enumerate([0.25, 0.35, 0.48, 0.60]):
            palm = make_hand(palm_x=x, index_up=True, middle_up=True, ring_up=True, pinky_up=True)
            res = self.rec.update([palm], 2.0 + idx * 0.04)
            actions.extend(res.actions)
        self.assertIn(("swipe_right", None), actions)

    def test_two_hand_zoom_in_and_out(self) -> None:
        h1 = make_hand(index_tip=(0.40, 0.50))
        h2 = make_hand(index_tip=(0.60, 0.50))
        self.rec.update([h1, h2], 3.0)

        h1_wide = make_hand(index_tip=(0.30, 0.50))
        h2_wide = make_hand(index_tip=(0.70, 0.50))
        r_in = self.rec.update([h1_wide, h2_wide], 3.2)
        self.assertIn(("zoom", 1), r_in.actions)

        h1_close = make_hand(index_tip=(0.42, 0.50))
        h2_close = make_hand(index_tip=(0.58, 0.50))
        r_out = self.rec.update([h1_close, h2_close], 3.4)
        self.assertIn(("zoom", -1), r_out.actions)

    def test_controller_dry_run_and_mapping(self) -> None:
        ctrl = DesktopController(self.cfg)
        sx, sy = ctrl.map_to_screen(0.5, 0.5)
        self.assertAlmostEqual(sx, (ctrl.screen_w - 1) / 2, delta=1.0)
        self.assertAlmostEqual(sy, (ctrl.screen_h - 1) / 2, delta=1.0)
        ctrl.execute("click")
        self.assertEqual(ctrl.last_action_label, "CLICK")

    def test_mediapipe_landmarker_loads(self) -> None:
        if not MODEL_PATH.exists():
            self.skipTest("Model file not downloaded yet")
        landmarker = create_landmarker(MODEL_PATH)
        landmarker.close()


if __name__ == "__main__":
    unittest.main()
