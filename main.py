"""Air Gesture Desktop Controller - Windows MVP entry point."""

import argparse
from pathlib import Path
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import GestureConfig
from controller import DesktopController
from gestures import GestureRecognizer, INDEX_TIP, THUMB_TIP

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"

# Standard 21-point MediaPipe hand skeleton connections
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),          # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # Index
    (5, 9), (9, 10), (10, 11), (11, 12),     # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17),                                  # Palm base
)


def ensure_model(model_path: Path = MODEL_PATH) -> Path:
    """Downloads the official MediaPipe Hand Landmarker model if not already cached."""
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
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def draw_hand_skeleton(frame, hand_landmarks) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, pts[start_idx], pts[end_idx], (80, 220, 140), 2, cv2.LINE_AA)

    for idx, (x, y) in enumerate(pts):
        if idx in (THUMB_TIP, INDEX_TIP):
            cv2.circle(frame, (x, y), 7, (0, 215, 255), -1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (x, y), 4, (255, 255, 255), -1, cv2.LINE_AA)


def draw_hud(
    frame,
    cfg: GestureConfig,
    mode: str,
    paused: bool,
    dry_run: bool,
    fps: float,
    flash_text: str,
    debug_info: str,
) -> None:
    h, w = frame.shape[:2]

    # Active tracking box
    x1 = int(cfg.margin_x * w)
    y1 = int(cfg.margin_y * h)
    x2 = int((1.0 - cfg.margin_x) * w)
    y2 = int((1.0 - cfg.margin_y) * h)
    box_color = (90, 90, 90) if paused else ((255, 190, 0) if dry_run else (60, 210, 110))
    cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

    # Top status bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (18, 20, 24), -1)
    cv2.rectangle(overlay, (0, h - 30), (w, h), (18, 20, 24), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    if paused:
        status_label = "PAUSED"
        status_color = (80, 120, 255)
    elif dry_run:
        status_label = "DRY RUN"
        status_color = (0, 210, 255)
    else:
        status_label = "ACTIVE"
        status_color = (80, 235, 130)

    cv2.putText(frame, status_label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"Mode: {mode}", (125, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 105, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 190, 200), 1, cv2.LINE_AA)

    if flash_text:
        cv2.putText(frame, flash_text, (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 235, 255), 2, cv2.LINE_AA)

    if debug_info:
        cv2.putText(frame, debug_info, (w - 150, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)

    cv2.putText(
        frame,
        "[SPACE] Pause/Resume   [D] Dry-Run   [Q/ESC] Quit",
        (12, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (200, 205, 215),
        1,
        cv2.LINE_AA,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Windows Air Gesture Desktop Controller")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--dry-run", action="store_true", help="Detect gestures without moving mouse or sending keys")
    parser.add_argument("--paused", action="store_true", help="Start in paused state")
    parser.add_argument("--no-preview", action="store_true", help="Run without OpenCV preview window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = GestureConfig(
        camera_index=args.camera,
        dry_run=args.dry_run,
        start_paused=args.paused,
        show_preview=not args.no_preview,
    )

    model_path = ensure_model()
    landmarker = create_landmarker(model_path)
    recognizer = GestureRecognizer(cfg)
    controller = DesktopController(cfg)

    cap = cv2.VideoCapture(cfg.camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(cfg.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {cfg.camera_index}. Check camera permissions or index.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.frame_height)

    paused = cfg.start_paused
    last_frame_time = time.perf_counter()
    fps = 0.0
    flash_text = ""
    flash_until = 0.0
    start_ts_ms = int(time.perf_counter() * 1000)

    print("Air Gesture Desktop Controller started.")
    print("Controls: SPACE = Pause/Resume, D = Toggle Dry-Run, Q or ESC = Quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.01)
                continue

            if cfg.mirror_camera:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            dt = max(now - last_frame_time, 1e-4)
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            last_frame_time = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(1, int(now * 1000) - start_ts_ms)
            detection = landmarker.detect_for_video(mp_image, ts_ms)
            hands = detection.hand_landmarks or []

            if paused:
                mode = "PAUSED"
                debug_info = ""
            else:
                result = recognizer.update(hands, now)
                mode = result.mode
                debug_info = result.debug_info

                if result.cursor_norm is not None:
                    controller.move_cursor(result.cursor_norm[0], result.cursor_norm[1], now)

                for action, val in result.actions:
                    controller.execute(action, val)
                    if action in ("click", "right_click", "swipe_left", "swipe_right", "zoom", "mouse_down", "mouse_up"):
                        label = action.replace("_", " ").upper()
                        if action == "zoom":
                            label = "ZOOM IN" if int(val or 0) > 0 else "ZOOM OUT"
                        flash_text = label
                        flash_until = now + 0.75

            if cfg.show_preview:
                for hand_lm in hands:
                    draw_hand_skeleton(frame, hand_lm)

                active_flash = flash_text if now < flash_until else ""
                draw_hud(frame, cfg, mode, paused, controller.dry_run, fps, active_flash, debug_info)
                cv2.imshow("Air Gesture Controller (MVP)", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):  # Q or ESC
                    break
                elif key == ord(" "):
                    paused = not paused
                    if paused:
                        recognizer.reset()
                        controller.release_all()
                elif key in (ord("d"), ord("D")):
                    controller.dry_run = not controller.dry_run
                    if controller.dry_run:
                        controller.release_all()
    except KeyboardInterrupt:
        pass
    finally:
        controller.release_all()
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("Air Gesture Desktop Controller stopped.")


if __name__ == "__main__":
    main()
