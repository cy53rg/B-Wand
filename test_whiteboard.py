"""Unit tests for B-Wand v0.4 Air Whiteboard: stroke smoothing, shape autocorrect, and pen tracking."""

import math
from pathlib import Path
import tempfile
import unittest

from benchmark import synth_hand
from stroke_engine import beautify_stroke
from whiteboard import WhiteboardCanvas, WhiteboardPenTracker


class AirWhiteboardTests(unittest.TestCase):
    def test_autocorrect_straight_horizontal_line(self) -> None:
        raw = [(100.0 + i * 12.0, 200.0 + (2.5 if i % 2 == 0 else -2.0)) for i in range(20)]
        pts, shape = beautify_stroke(raw, autocorrect_shapes=True)
        self.assertEqual(shape, "line")
        self.assertEqual(len(pts), 2)
        self.assertAlmostEqual(pts[0][1], pts[1][1], delta=0.1)

    def test_autocorrect_circle(self) -> None:
        cx, cy, r = 400.0, 300.0, 85.0
        raw = [
            (
                cx + (r + (3.0 if i % 3 == 0 else -2.0)) * math.cos(2.0 * math.pi * i / 36),
                cy + (r + (-2.0 if i % 2 == 0 else 2.5)) * math.sin(2.0 * math.pi * i / 36),
            )
            for i in range(37)
        ]
        pts, shape = beautify_stroke(raw, autocorrect_shapes=True)
        self.assertEqual(shape, "circle")
        self.assertGreaterEqual(len(pts), 32)

    def test_autocorrect_rectangle(self) -> None:
        raw = []
        # Top edge
        raw.extend((200.0 + i * 15.0, 150.0) for i in range(11))
        # Right edge
        raw.extend((350.0, 150.0 + i * 12.0) for i in range(1, 11))
        # Bottom edge
        raw.extend((350.0 - i * 15.0, 270.0) for i in range(1, 11))
        # Left edge
        raw.extend((200.0, 270.0 - i * 12.0) for i in range(1, 11))

        pts, shape = beautify_stroke(raw, autocorrect_shapes=True)
        self.assertEqual(shape, "rectangle")
        self.assertEqual(len(pts), 5)

    def test_autocorrect_triangle(self) -> None:
        a, b, c = (300.0, 120.0), (420.0, 320.0), (180.0, 320.0)
        raw = []
        for p1, p2 in ((a, b), (b, c), (c, a)):
            for i in range(10):
                t = i / 10.0
                raw.append((p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])))
        raw.append(a)

        pts, shape = beautify_stroke(raw, autocorrect_shapes=True)
        self.assertEqual(shape, "triangle")
        self.assertEqual(len(pts), 4)

    def test_handwriting_s_curve_stays_freehand_and_smooth(self) -> None:
        raw = [
            (250.0 + 45.0 * math.sin(i * 0.35), 140.0 + i * 10.0)
            for i in range(22)
        ]
        pts, shape = beautify_stroke(raw, autocorrect_shapes=True)
        self.assertEqual(shape, "freehand")
        self.assertGreater(len(pts), 10)

    def test_pen_tracker_states_index_and_pinch(self) -> None:
        tracker = WhiteboardPenTracker(write_style="INDEX")
        one_finger = synth_hand(index_up=True, middle_up=False, ring_up=False, pinky_up=False)
        two_fingers = synth_hand(index_up=True, middle_up=True, ring_up=False, pinky_up=False)
        open_palm = synth_hand(index_up=True, middle_up=True, ring_up=True, pinky_up=True)
        fist = synth_hand(index_up=False, middle_up=False, ring_up=False, pinky_up=False)

        # Requires 2-frame debounce
        tracker.update(one_finger, 1.00)
        s_draw = tracker.update(one_finger, 1.03)
        self.assertEqual(s_draw.state, "DRAW")

        tracker.update(two_fingers, 1.06)
        s_hover = tracker.update(two_fingers, 1.09)
        self.assertEqual(s_hover.state, "HOVER")

        tracker.update(open_palm, 1.12)
        s_erase = tracker.update(open_palm, 1.15)
        self.assertEqual(s_erase.state, "ERASE")

        tracker.update(fist, 1.18)
        s_rest = tracker.update(fist, 1.21)
        self.assertEqual(s_rest.state, "REST")

    def test_canvas_draw_erase_undo_redo_and_export(self) -> None:
        canvas = WhiteboardCanvas()
        for i in range(15):
            canvas.begin_or_continue_stroke(200.0 + i * 10.0, 300.0)
        notice = canvas.finish_stroke()
        self.assertEqual(notice, "AUTO-SHAPE: LINE")
        self.assertEqual(len(canvas.strokes), 1)

        # Undo and redo
        self.assertTrue(canvas.undo())
        self.assertEqual(len(canvas.strokes), 0)
        self.assertTrue(canvas.redo())
        self.assertEqual(len(canvas.strokes), 1)

        # Save PNG export
        with tempfile.TemporaryDirectory() as tmp:
            saved = canvas.save_png(Path(tmp))
            self.assertTrue(saved.exists())
            self.assertGreater(saved.stat().st_size, 1000)

        # Erase near line
        removed = canvas.erase_near(250.0, 300.0, radius=25.0)
        self.assertEqual(removed, 1)
        self.assertEqual(len(canvas.strokes), 0)


if __name__ == "__main__":
    unittest.main()
