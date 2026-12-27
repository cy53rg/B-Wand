"""B-Wand (v0.3) by MeshFrontLab - Intent-Aware, Relative Air-Trackpad & Bimanual Controller."""

import argparse
from pathlib import Path
import threading
import time
from typing import List, Optional
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import GestureConfig
from controller import DesktopController
from gestures import (
    GestureRecognizer,
    HandInput,
    INDEX_TIP,
    THUMB_TIP,
    _palm_center,
    sort_hands_by_role,
)
from intent import IntentEngine
from trainer import CUSTOM_ACTION_SLOTS, CustomGestureTrainer

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
CUSTOM_GESTURES_PATH = BASE_DIR / "models" / "custom_gestures.json"

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


class ThreadedCamera:
    """Continuously grabs the freshest webcam frame on a background thread."""

    def __init__(self, index: int, width: int, height: int) -> None:
        self._cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open webcam at index {index}. Check camera permissions or index.")

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._last_read_id = 0
        self._stopped = False
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self) -> None:
        while not self._stopped:
            ok, frame = self._cap.read()
            if ok:
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
            else:
                time.sleep(0.005)

    def read_new(self):
        with self._lock:
            if self._frame is None or self._frame_id == self._last_read_id:
                return None
            self._last_read_id = self._frame_id
            return self._frame.copy()

    def release(self) -> None:
        self._stopped = True
        self._thread.join(timeout=1.0)
        self._cap.release()


def ensure_model(model_path: Path = MODEL_PATH) -> Path:
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe Hand Landmarker model to {model_path} ...")
    urllib.request.urlretrieve(MODEL_URL, str(model_path))
    print("Model download complete.")
    return model_path


def create_landmarker(model_path: Path) -> mp_vision.HandLandmarker:
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.55,
        min_hand_presence_confidence=0.50,
        min_tracking_confidence=0.50,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def extract_hand_inputs(detection, mirrored: bool) -> List[HandInput]:
    """Pairs MediaPipe landmarks with their true Left/Right handedness."""
    lm_list = detection.hand_landmarks or []
    hd_list = detection.handedness or []
    result: List[HandInput] = []
    for idx, lm in enumerate(lm_list):
        label = "Right"
        if idx < len(hd_list) and hd_list[idx]:
            raw = hd_list[idx][0].category_name
            # MediaPipe assumes unmirrored selfie input; mirrored frames swap perceived L/R
            if mirrored:
                label = "Right" if raw == "Left" else "Left"
            else:
                label = raw
        result.append(HandInput(landmarks=lm, handedness=label))
    return result


def draw_hand_skeleton(frame, hand: HandInput) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand.landmarks]
    bone_color = (80, 220, 140) if hand.handedness == "Right" else (255, 180, 70)

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, pts[start_idx], pts[end_idx], bone_color, 2, cv2.LINE_AA)

    for idx, (x, y) in enumerate(pts):
        if idx in (THUMB_TIP, INDEX_TIP):
            cv2.circle(frame, (x, y), 6, (0, 215, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)

    px, py = _palm_center(hand.landmarks)
    cv2.circle(frame, (int(px * w), int(py * h)), 8, (255, 130, 40), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        hand.handedness[0],
        (int(px * w) - 5, int(py * h) + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )


def draw_hud(
    frame,
    cfg: GestureConfig,
    control_mode: str,
    mode_text: str,
    paused: bool,
    dry_run: bool,
    fps: float,
    flash_text: str,
    pinch_ratio: float,
    intent_score: float,
    intent_engaged: bool,
    intent_enabled: bool,
    train_slot: Optional[str],
    recording_left: int,
    sample_count: int,
) -> None:
    h, w = frame.shape[:2]

    # Show active box only in ABSOLUTE / POINT_TAP modes (TRACKPAD works anywhere in frame!)
    if control_mode != "TRACKPAD":
        x1 = int(cfg.margin_x * w)
        y1 = int(cfg.margin_y * h)
        x2 = int((1.0 - cfg.margin_x) * w)
        y2 = int((1.0 - cfg.margin_y) * h)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (70, 180, 255), 1)

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 46), (16, 18, 22), -1)
    cv2.rectangle(overlay, (0, h - 32), (w, h), (16, 18, 22), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)

    if train_slot is not None:
        status_label = f"TRAIN: {train_slot}"
        status_color = (230, 130, 255)
    elif paused:
        status_label = "PAUSED"
        status_color = (90, 120, 255)
    elif dry_run:
        status_label = "DRY RUN"
        status_color = (0, 210, 255)
    elif intent_enabled and not intent_engaged:
        status_label = "SLEEPING"
        status_color = (160, 165, 180)
    else:
        status_label = f"B-WAND [{control_mode}]"
        status_color = (80, 235, 130)

    cv2.putText(frame, status_label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, status_color, 2, cv2.LINE_AA)
    cv2.putText(frame, mode_text, (235, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 96, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 190, 200), 1, cv2.LINE_AA)

    # Intent meter (bottom left above footer)
    bar_w = 100
    iy = h - 48
    cv2.rectangle(frame, (68, iy), (68 + bar_w, iy + 10), (50, 55, 65), -1)
    i_col = (80, 235, 130) if intent_engaged else (140, 150, 170)
    cv2.rectangle(frame, (68, iy), (68 + int(bar_w * max(0.0, min(1.0, intent_score))), iy + 10), i_col, -1)
    cv2.putText(frame, "INTENT", (12, iy + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 195, 205), 1, cv2.LINE_AA)

    # Pinch meter (bottom right above footer)
    px = w - bar_w - 14
    fill = max(0.0, min(1.0, 1.0 - (pinch_ratio - cfg.pinch_on_ratio) / 0.55))
    cv2.rectangle(frame, (px, iy), (px + bar_w, iy + 10), (50, 55, 65), -1)
    p_col = (0, 230, 255) if pinch_ratio < cfg.pinch_on_ratio else (80, 210, 130)
    cv2.rectangle(frame, (px, iy), (px + int(bar_w * fill), iy + 10), p_col, -1)
    cv2.putText(frame, "PINCH", (px - 48, iy + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 195, 205), 1, cv2.LINE_AA)

    if train_slot is not None:
        banner = (
            f"RECORDING {train_slot}... ({cfg.custom_record_frames - recording_left}/{cfg.custom_record_frames})"
            if recording_left > 0
            else f"Pose for {train_slot} (saved: {sample_count}) -> [R] Record  [C] Clear  [T] Next"
        )
        cv2.putText(frame, banner, (12, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 160, 255), 2, cv2.LINE_AA)
    elif flash_text:
        cv2.putText(frame, flash_text, (16, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (0, 235, 255), 2, cv2.LINE_AA)

    footer = (
        "[R] Record  [C] Clear  [T] Next  [ESC] Exit Train  [Q] Quit"
        if train_slot is not None
        else "[SPACE] Pause  [M] Mode  [I] Intent  [D] Dry-Run  [T] Train  [Q] Quit"
    )
    cv2.putText(frame, footer, (10, h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (205, 210, 220), 1, cv2.LINE_AA)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B-Wand v0.3 by MeshFrontLab")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--mode", choices=["TRACKPAD", "POINT_TAP", "ABSOLUTE"], default="TRACKPAD")
    parser.add_argument("--no-intent", action="store_true", help="Disable AI intent wake/sleep gate")
    parser.add_argument("--dry-run", action="store_true", help="Detect gestures without moving mouse")
    parser.add_argument("--paused", action="store_true", help="Start paused")
    parser.add_argument("--no-preview", action="store_true", help="Run without OpenCV preview window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GestureConfig(
        camera_index=args.camera,
        default_mode=args.mode,
        intent_enabled=not args.no_intent,
        dry_run=args.dry_run,
        start_paused=args.paused,
        show_preview=not args.no_preview,
    )

    model_path = ensure_model()
    landmarker = create_landmarker(model_path)
    intent_engine = IntentEngine(cfg)
    recognizer = GestureRecognizer(cfg)
    controller = DesktopController(cfg)
    trainer = CustomGestureTrainer(
        CUSTOM_GESTURES_PATH,
        match_threshold=cfg.custom_match_threshold,
        confirm_frames=cfg.custom_confirm_frames,
        cooldown_seconds=cfg.custom_cooldown_seconds,
    )
    camera = ThreadedCamera(cfg.camera_index, cfg.frame_width, cfg.frame_height)

    paused = cfg.start_paused
    train_idx: Optional[int] = None
    recording_left = 0

    last_frame_time = time.perf_counter()
    fps = 0.0
    flash_text = ""
    flash_until = 0.0
    start_ts_ms = int(time.perf_counter() * 1000)
    last_ts_ms = 0

    print("B-Wand v0.3 (MeshFrontLab) started.")
    print("Controls: SPACE=Pause, M=Mode (Trackpad/Point-Tap/Absolute), I=Intent Gate, D=Dry-Run, T=Train, Q=Quit")

    try:
        while True:
            frame = camera.read_new()
            if frame is None:
                time.sleep(0.003)
                continue

            if cfg.mirror_camera:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = max(now - last_frame_time, 1e-4)
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            last_frame_time = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(last_ts_ms + 1, int(now * 1000) - start_ts_ms)
            last_ts_ms = ts_ms
            detection = landmarker.detect_for_video(mp_image, ts_ms)
            hands = extract_hand_inputs(detection, cfg.mirror_camera)
            primary_hand, _ = sort_hands_by_role(hands, recognizer.dominant_hand)

            train_slot = CUSTOM_ACTION_SLOTS[train_idx] if train_idx is not None else None
            pinch_ratio = 1.0
            intent_score = 0.0
            intent_engaged = False

            if train_slot is not None:
                mode_text = "RECORDING" if recording_left > 0 else "READY TO RECORD"
                if recording_left > 0 and hands:
                    trainer.add_sample(train_slot, hands[0].landmarks)
                    recording_left -= 1
                    if recording_left == 0:
                        trainer.save()
                        flash_text = f"SAVED {train_slot}"
                        flash_until = now + 1.2
            elif paused:
                mode_text = "PAUSED"
            else:
                primary_lm = primary_hand.landmarks if primary_hand is not None else None
                intent = intent_engine.update(primary_lm, now, keep_alive=recognizer.is_busy)
                intent_score = intent.score
                intent_engaged = intent.engaged

                if intent.just_engaged:
                    recognizer.reset()
                    if cfg.center_cursor_on_engage and recognizer.control_mode == "TRACKPAD":
                        controller.center_cursor()
                    flash_text = "ENGAGED (CENTERED)"
                    flash_until = now + 0.7

                if not intent.engaged:
                    for action, val in recognizer.reset():
                        controller.execute(action, val)
                    mode_text = intent.label
                else:
                    custom_action = (
                        trainer.detect_triggered(primary_hand.landmarks, now)
                        if (len(hands) == 1 and primary_hand is not None)
                        else None
                    )
                    if custom_action is not None:
                        for action, val in recognizer.reset():
                            controller.execute(action, val)
                        controller.execute(custom_action)
                        mode_text = f"CUSTOM: {custom_action}"
                        flash_text = custom_action.replace("_", " ")
                        flash_until = now + 0.9
                    else:
                        result = recognizer.update(hands, now)
                        mode_text = result.mode
                        pinch_ratio = result.pinch_ratio

                        if result.cursor_delta is not None:
                            controller.move_cursor_relative(
                                result.cursor_delta[0],
                                result.cursor_delta[1],
                                now,
                                precision_clutch=result.precision_clutch,
                            )
                        elif result.cursor_norm is not None:
                            controller.move_cursor(result.cursor_norm[0], result.cursor_norm[1], now)

                        for action, val in result.actions:
                            controller.execute(action, val)
                            if action in (
                                "click",
                                "right_click",
                                "swipe_left",
                                "swipe_right",
                                "zoom",
                                "mouse_down",
                                "mouse_up",
                                "desktop_next",
                                "desktop_prev",
                            ):
                                label = action.replace("_", " ").upper()
                                if action == "zoom":
                                    label = "ZOOM IN" if int(val or 0) > 0 else "ZOOM OUT"
                                flash_text = label
                                flash_until = now + 0.75

            if cfg.show_preview:
                for hand in hands:
                    draw_hand_skeleton(frame, hand)

                active_flash = flash_text if now < flash_until else ""
                draw_hud(
                    frame,
                    cfg,
                    recognizer.control_mode,
                    mode_text,
                    paused,
                    controller.dry_run,
                    fps,
                    active_flash,
                    pinch_ratio,
                    intent_score,
                    intent_engaged,
                    cfg.intent_enabled,
                    train_slot,
                    recording_left,
                    trainer.sample_count(train_slot) if train_slot else 0,
                )
                cv2.imshow("B-Wand v0.3 (MeshFrontLab)", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                elif key == 27:
                    if train_idx is not None:
                        train_idx = None
                        recording_left = 0
                    else:
                        break
                elif key == ord(" ") and train_idx is None:
                    paused = not paused
                    if paused:
                        recognizer.reset()
                        intent_engine.reset()
                        controller.release_all()
                elif key in (ord("m"), ord("M")) and train_idx is None:
                    new_mode, cleanup_actions = recognizer.cycle_control_mode()
                    for action, val in cleanup_actions:
                        controller.execute(action, val)
                    if new_mode == "TRACKPAD" and cfg.center_cursor_on_engage:
                        controller.center_cursor()
                    flash_text = f"MODE: {new_mode}"
                    flash_until = now + 0.9
                elif key in (ord("i"), ord("I")) and train_idx is None:
                    cfg.intent_enabled = not cfg.intent_enabled
                    intent_engine.reset()
                    flash_text = f"INTENT GATE: {'ON' if cfg.intent_enabled else 'OFF'}"
                    flash_until = now + 0.9
                elif key in (ord("d"), ord("D")) and train_idx is None:
                    controller.dry_run = not controller.dry_run
                    if controller.dry_run:
                        controller.release_all()
                elif key in (ord("t"), ord("T")):
                    recognizer.reset()
                    controller.release_all()
                    recording_left = 0
                    if train_idx is None:
                        train_idx = 0
                    elif train_idx + 1 < len(CUSTOM_ACTION_SLOTS):
                        train_idx += 1
                    else:
                        train_idx = None
                elif key in (ord("r"), ord("R")) and train_idx is not None:
                    recording_left = cfg.custom_record_frames
                elif key in (ord("c"), ord("C")) and train_idx is not None:
                    trainer.clear_label(CUSTOM_ACTION_SLOTS[train_idx])
                    flash_text = f"CLEARED {CUSTOM_ACTION_SLOTS[train_idx]}"
                    flash_until = now + 1.0
    except KeyboardInterrupt:
        pass
    finally:
        controller.release_all()
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("B-Wand stopped.")


if __name__ == "__main__":
    main()
