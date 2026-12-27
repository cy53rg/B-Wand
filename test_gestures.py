"""Unit tests for B-Wand v0.3: Intent Engine, Air-Trackpad, Point-Tap, Grab-Carry, Bimanual, Trainer."""

from pathlib import Path
import tempfile
import unittest

from benchmark import run_benchmark, synth_hand
from config import GestureConfig
from controller import DesktopController
from gestures import GestureRecognizer, HandInput
from intent import IntentEngine, compute_palm_facing_score
from main import MODEL_PATH, create_landmarker
from smoother import CursorSmoother
from trainer import CustomGestureTrainer


class BWandV03Tests(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = GestureConfig(dry_run=True)

    def test_intent_engine_blocks_casual_edge_on_waves_and_engages_facing_palm(self) -> None:
        engine = IntentEngine(self.cfg)
        # Edge-on palm has low palm-facing score
        edge = synth_hand(edge_on=True)
        front = synth_hand(edge_on=False)
        self.assertLess(compute_palm_facing_score(edge), 0.25)
        self.assertGreater(compute_palm_facing_score(front), 0.85)

        # Steady front-facing hand wakes and engages after hold time
        engaged = False
        just_engaged_count = 0
        for i in range(15):
            st = engine.update(front, 1.0 + i * 0.04)
            if st.just_engaged:
                just_engaged_count += 1
            engaged = st.engaged
        self.assertTrue(engaged)
        self.assertEqual(just_engaged_count, 1)

    def test_auto_center_and_relative_trackpad(self) -> None:
        ctrl = DesktopController(self.cfg)
        cx, cy = ctrl.center_cursor()
        self.assertAlmostEqual(cx, (ctrl.screen_w - 1) / 2, delta=1)
        self.assertAlmostEqual(cy, (ctrl.screen_h - 1) / 2, delta=1)

        nx, ny = ctrl.move_cursor_relative(0.05, -0.05, 1.0)
        self.assertGreater(nx, cx)
        self.assertLess(ny, cy)

    def test_bimanual_precision_clutch_slows_cursor(self) -> None:
        rec = GestureRecognizer(self.cfg)
        left_fist = HandInput(synth_hand(wrist=(0.3, 0.8), index_up=False, middle_up=False, ring_up=False, pinky_up=False), "Left")
        right_open_1 = HandInput(synth_hand(wrist=(0.60, 0.80)), "Right")
        right_open_2 = HandInput(synth_hand(wrist=(0.64, 0.80)), "Right")

        rec.update([left_fist, right_open_1], 1.0)
        res = rec.update([left_fist, right_open_2], 1.033)
        self.assertTrue(res.precision_clutch)
        self.assertIsNotNone(res.cursor_delta)

    def test_grab_and_carry_fluid_drag(self) -> None:
        rec = GestureRecognizer(self.cfg)
        open_h = HandInput(synth_hand(wrist=(0.5, 0.8), index_up=True, middle_up=True, ring_up=True, pinky_up=True), "Right")
        fist_1 = HandInput(synth_hand(wrist=(0.5, 0.8), index_up=False, middle_up=False, ring_up=False, pinky_up=False), "Right")
        fist_2 = HandInput(synth_hand(wrist=(0.55, 0.78), index_up=False, middle_up=False, ring_up=False, pinky_up=False), "Right")

        rec.update([open_h], 1.0)
        rec.update([fist_1], 1.05)
        r_start = rec.update([fist_1], 1.25)
        self.assertIn(("mouse_down", None), r_start.actions)
        r_carry = rec.update([fist_2], 1.30)
        self.assertEqual(r_carry.mode, "GRAB CARRY")
        self.assertIsNotNone(r_carry.cursor_delta)
        r_drop = rec.update([open_h], 1.35)
        self.assertIn(("mouse_up", None), r_drop.actions)

    def test_custom_trainer_persistence_and_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom_gestures.json"
            trainer = CustomGestureTrainer(path, match_threshold=0.35, confirm_frames=3, cooldown_seconds=0.5)
            pose = synth_hand(index_up=True, middle_up=False, ring_up=False, pinky_up=True)
            for _ in range(5):
                trainer.add_sample("MUTE", pose)
            trainer.save()

            reloaded = CustomGestureTrainer(path, match_threshold=0.35, confirm_frames=3, cooldown_seconds=0.5)
            self.assertIsNone(reloaded.detect_triggered(pose, 1.0))
            self.assertIsNone(reloaded.detect_triggered(pose, 1.03))
            self.assertEqual(reloaded.detect_triggered(pose, 1.06), "MUTE")

    def test_benchmark_suite_passes_quality_bar(self) -> None:
        report = run_benchmark("v0.3-test")
        self.assertEqual(report["gesture_accuracy_pct"], 100.0)
        self.assertEqual(report["midas_rejection_pct"], 100.0)
        self.assertEqual(report["relaxed_reach_pct"], 100.0)
        self.assertGreaterEqual(report["overall_score"], 90.0)

    def test_mediapipe_landmarker_loads(self) -> None:
        if not MODEL_PATH.exists():
            self.skipTest("Model file not downloaded yet")
        landmarker = create_landmarker(MODEL_PATH)
        landmarker.close()


if __name__ == "__main__":
    unittest.main()
