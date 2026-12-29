"""B-Wand Air Whiteboard (v0.4) by MeshFrontLab - Fluid finger writing, drawing, and shape autocorrect."""

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from config import GestureConfig
from gestures import (
    INDEX_TIP,
    THUMB_TIP,
    _dist3d,
    _extended_fingers,
    _is_closed_fist,
    _palm_center,
    _palm_scale,
    sort_hands_by_role,
)
from main import (
    ThreadedCamera,
    create_landmarker,
    draw_hand_skeleton,
    ensure_model,
    extract_hand_inputs,
)
from smoother import CursorSmoother
from stroke_engine import Point, Stroke, beautify_stroke

BASE_DIR = Path(__file__).resolve().parent
EXPORTS_DIR = BASE_DIR / "whiteboard_exports"

CANVAS_W = 1280
CANVAS_H = 720
TOOLBAR_H = 62

# BGR Palette
PALETTE = [
    ("INK", (28, 32, 40)),      # Charcoal Black (switches to Off-White in Dark Board)
    ("BLUE", (225, 115, 35)),
    ("RED", (60, 65, 230)),
    ("GREEN", (75, 175, 65)),
    ("PURPLE", (205, 85, 165)),
]
BRUSH_SIZES = [("S", 3), ("M", 6), ("L", 11)]


@dataclass
class PenSample:
    state: str  # "DRAW", "HOVER", "ERASE", "REST"
    x: float
    y: float
    pinch_ratio: float = 1.0


class WhiteboardPenTracker:
    """Translates 21 hand landmarks into stabilized canvas coordinates and pen state."""

    def __init__(
        self,
        width: int = CANVAS_W,
        height: int = CANVAS_H,
        margin_x: float = 0.14,
        margin_y: float = 0.12,
        write_style: str = "INDEX",  # "INDEX" (1 finger draws, 2 hovers) or "PINCH"
    ) -> None:
        self.width = width
        self.height = height
        self.margin_x = margin_x
        self.margin_y = margin_y
        self.write_style = write_style

        # Tuned for fluid handwriting: crisp low-latency tracking with jitter suppression
        self.smoother = CursorSmoother(min_cutoff=1.35, beta=0.025, d_cutoff=1.0, deadzone_px=1.2)
        self._stable_state = "REST"
        self._candidate_state = "REST"
        self._candidate_frames = 0
        self._pinching = False

    def reset(self) -> None:
        self.smoother.reset()
        self._stable_state = "REST"
        self._candidate_state = "REST"
        self._candidate_frames = 0
        self._pinching = False

    def _map_point(self, norm_x: float, norm_y: float, now: float) -> Tuple[float, float]:
        mx, my = self.margin_x, self.margin_y
        cx = min(max(norm_x, mx), 1.0 - mx)
        cy = min(max(norm_y, my), 1.0 - my)
        sx = ((cx - mx) / max(1.0 - 2.0 * mx, 1e-4)) * (self.width - 1)
        sy = ((cy - my) / max(1.0 - 2.0 * my, 1e-4)) * (self.height - 1)
        return self.smoother.update(sx, sy, now)

    def update(self, lm, now: float) -> PenSample:
        if lm is None:
            self.reset()
            return PenSample("REST", self.width * 0.5, self.height * 0.5, 1.0)

        idx_ext, mid_ext, ring_ext, pinky_ext = _extended_fingers(lm)
        ext = (idx_ext, mid_ext, ring_ext, pinky_ext)
        scale = _palm_scale(lm)
        pinch_ratio = _dist3d(lm[THUMB_TIP], lm[INDEX_TIP]) / scale

        if self.write_style == "PINCH":
            if not self._pinching and pinch_ratio < 0.42:
                self._pinching = True
            elif self._pinching and pinch_ratio > 0.54:
                self._pinching = False

            if _is_closed_fist(ext) and not self._pinching:
                raw_state = "REST"
                pt_x, pt_y = _palm_center(lm)
            elif self._pinching:
                raw_state = "DRAW"
                pt_x = (lm[THUMB_TIP].x + lm[INDEX_TIP].x) * 0.5
                pt_y = (lm[THUMB_TIP].y + lm[INDEX_TIP].y) * 0.5
            else:
                raw_state = "HOVER"
                pt_x, pt_y = lm[INDEX_TIP].x, lm[INDEX_TIP].y
        else:
            # INDEX style:
            #   - 1 finger (index only) = DRAW
            #   - 2 fingers (index + middle) = HOVER / PEN LIFT (also selects toolbar buttons)
            #   - 4 fingers (open palm) = ERASER
            #   - Closed fist = REST / PAUSE
            if _is_closed_fist(ext):
                raw_state = "REST"
                pt_x, pt_y = _palm_center(lm)
            elif idx_ext and mid_ext and ring_ext and pinky_ext:
                raw_state = "ERASE"
                pt_x, pt_y = _palm_center(lm)
            elif idx_ext and not mid_ext and not ring_ext and not pinky_ext:
                raw_state = "DRAW"
                pt_x, pt_y = lm[INDEX_TIP].x, lm[INDEX_TIP].y
            else:
                raw_state = "HOVER"
                pt_x, pt_y = lm[INDEX_TIP].x, lm[INDEX_TIP].y

        # Debounce state transitions (2 frames) so letters never fragment on 1-frame flicker
        if raw_state == self._candidate_state:
            self._candidate_frames += 1
        else:
            self._candidate_state = raw_state
            self._candidate_frames = 1

        required = 2 if raw_state != "DRAW" else 2
        if self._candidate_frames >= required:
            self._stable_state = raw_state

        x, y = self._map_point(pt_x, pt_y, now)
        return PenSample(self._stable_state, x, y, pinch_ratio)


class WhiteboardCanvas:
    """Manages strokes, live ink rendering, shape autocorrect, undo/redo, and PNG export."""

    def __init__(self, width: int = CANVAS_W, height: int = CANVAS_H) -> None:
        self.width = width
        self.height = height
        self.dark_mode = False
        self.autocorrect = True

        self.color_idx = 0
        self.size_idx = 1  # Medium (6px)

        self.strokes: List[Stroke] = []
        self.redo_stack: List[Stroke] = []
        self.active_points: List[Point] = []
        self._is_drawing = False
        self._cached_bg: Optional[np.ndarray] = None
        self._last_shape_notice = ""

    @property
    def current_color(self) -> Tuple[int, int, int]:
        if self.color_idx == 0 and self.dark_mode:
            return (240, 242, 246)
        return PALETTE[self.color_idx][1]

    @property
    def current_thickness(self) -> int:
        return BRUSH_SIZES[self.size_idx][1]

    def _build_background(self) -> np.ndarray:
        bg_color = (24, 27, 34) if self.dark_mode else (248, 249, 252)
        dot_color = (50, 56, 68) if self.dark_mode else (220, 224, 232)
        img = np.full((self.height, self.width, 3), bg_color, dtype=np.uint8)
        # Subtle dot grid for neat handwriting alignment
        step = 36
        for y in range(TOOLBAR_H + 24, self.height - 16, step):
            for x in range(24, self.width - 16, step):
                img[y, x] = dot_color
        return img

    def toggle_dark_mode(self) -> None:
        self.dark_mode = not self.dark_mode
        self._cached_bg = None

    def begin_or_continue_stroke(self, x: float, y: float) -> None:
        if y < TOOLBAR_H + 4:
            return
        if not self._is_drawing:
            self._is_drawing = True
            self.active_points = [(x, y)]
            self.redo_stack.clear()
        else:
            if not self.active_points or math.hypot(x - self.active_points[-1][0], y - self.active_points[-1][1]) >= 2.0:
                self.active_points.append((x, y))

    def finish_stroke(self) -> Optional[str]:
        if not self._is_drawing:
            return None
        self._is_drawing = False
        if len(self.active_points) < 2:
            self.active_points.clear()
            return None

        pts, shape_type = beautify_stroke(self.active_points, autocorrect_shapes=self.autocorrect)
        self.strokes.append(
            Stroke(
                points=pts,
                color=self.current_color,
                thickness=self.current_thickness,
                shape_type=shape_type,
            )
        )
        self.active_points.clear()
        if shape_type != "freehand":
            self._last_shape_notice = f"AUTO-SHAPE: {shape_type.upper()}"
            return self._last_shape_notice
        return None

    @staticmethod
    def _point_segment_dist_sq(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
        abx, aby = bx - ax, by - ay
        ab_len_sq = abx * abx + aby * aby
        if ab_len_sq < 1e-6:
            return (px - ax) ** 2 + (py - ay) ** 2
        t = max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / ab_len_sq))
        cx, cy = ax + t * abx, ay + t * aby
        return (px - cx) ** 2 + (py - cy) ** 2

    def erase_near(self, x: float, y: float, radius: float = 34.0) -> int:
        """Removes any strokes whose segments or vertices are touched by the eraser."""
        if not self.strokes:
            return 0
        kept: List[Stroke] = []
        removed = 0
        r2 = radius * radius
        for st in self.strokes:
            pts = st.points
            if len(pts) == 1:
                hit = (pts[0][0] - x) ** 2 + (pts[0][1] - y) ** 2 <= r2
            else:
                hit = any(
                    self._point_segment_dist_sq(x, y, pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1]) <= r2
                    for i in range(1, len(pts))
                )
            if hit:
                removed += 1
            else:
                kept.append(st)
        if removed:
            self.strokes = kept
        return removed

    def undo(self) -> bool:
        if self.strokes:
            self.redo_stack.append(self.strokes.pop())
            return True
        return False

    def redo(self) -> bool:
        if self.redo_stack:
            self.strokes.append(self.redo_stack.pop())
            return True
        return False

    def clear(self) -> None:
        self.strokes.clear()
        self.redo_stack.clear()
        self.active_points.clear()
        self._is_drawing = False

    def save_png(self, out_dir: Path = EXPORTS_DIR) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"bwand_board_{int(time.time())}.png"
        img = self.render_board_only()
        cv2.imwrite(str(path), img)
        return path

    @staticmethod
    def _draw_polyline(img: np.ndarray, points: List[Point], color: Tuple[int, int, int], thickness: int) -> None:
        if len(points) == 1:
            cv2.circle(img, (int(points[0][0]), int(points[0][1])), max(1, thickness // 2), color, -1, cv2.LINE_AA)
            return
        if len(points) < 2:
            return
        arr = np.array([[int(round(px)), int(round(py))] for px, py in points], dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [arr], isClosed=False, color=color, thickness=thickness, lineType=cv2.LINE_AA)

    def render_board_only(self) -> np.ndarray:
        if self._cached_bg is None:
            self._cached_bg = self._build_background()
        img = self._cached_bg.copy()

        for st in self.strokes:
            col = (240, 242, 246) if (self.dark_mode and st.color == (28, 32, 40)) else st.color
            self._draw_polyline(img, st.points, col, st.thickness)

        if self._is_drawing and self.active_points:
            self._draw_polyline(img, self.active_points, self.current_color, self.current_thickness)
        return img


def _build_toolbar_buttons(canvas: WhiteboardCanvas, write_style: str):
    """Returns list of (id, x1, y1, x2, y2, label, color, active)."""
    buttons = []
    x = 16
    y1, y2 = 12, 50

    for idx, (name, bgr) in enumerate(PALETTE):
        disp_col = (240, 242, 246) if (idx == 0 and canvas.dark_mode) else bgr
        buttons.append((f"color_{idx}", x, y1, x + 38, y2, "", disp_col, canvas.color_idx == idx))
        x += 46

    x += 12
    for idx, (lbl, _) in enumerate(BRUSH_SIZES):
        buttons.append((f"size_{idx}", x, y1, x + 38, y2, lbl, (70, 78, 92), canvas.size_idx == idx))
        x += 44

    x += 16
    buttons.append(("auto", x, y1, x + 118, y2, f"AUTO: {'ON' if canvas.autocorrect else 'OFF'}", (60, 150, 100), canvas.autocorrect))
    x += 126
    buttons.append(("style", x, y1, x + 116, y2, f"PEN: {write_style}", (140, 105, 60), True))
    x += 124
    buttons.append(("undo", x, y1, x + 76, y2, "UNDO", (85, 92, 106), False))
    x += 84
    buttons.append(("clear", x, y1, x + 80, y2, "CLEAR", (75, 70, 170), False))
    x += 88
    buttons.append(("save", x, y1, x + 76, y2, "SAVE", (60, 130, 180), False))
    return buttons


def run_whiteboard(camera_index: int = 0, write_style: str = "INDEX", dark_mode: bool = False) -> None:
    cfg = GestureConfig(camera_index=camera_index)
    model_path = ensure_model()
    landmarker = create_landmarker(model_path)
    camera = ThreadedCamera(cfg.camera_index, cfg.frame_width, cfg.frame_height)

    canvas = WhiteboardCanvas(CANVAS_W, CANVAS_H)
    if dark_mode:
        canvas.toggle_dark_mode()
    tracker = WhiteboardPenTracker(CANVAS_W, CANVAS_H, write_style=write_style)

    hover_btn_id: Optional[str] = None
    hover_since = 0.0
    dwell_seconds = 0.45

    flash_text = ""
    flash_until = 0.0
    fps = 0.0
    last_frame_time = time.perf_counter()
    start_ts_ms = int(last_frame_time * 1000)
    last_ts_ms = 0

    def trigger_button(btn_id: str, now: float) -> None:
        nonlocal flash_text, flash_until
        if btn_id.startswith("color_"):
            canvas.color_idx = int(btn_id.split("_")[1])
            flash_text = f"COLOR: {PALETTE[canvas.color_idx][0]}"
        elif btn_id.startswith("size_"):
            canvas.size_idx = int(btn_id.split("_")[1])
            flash_text = f"BRUSH: {BRUSH_SIZES[canvas.size_idx][0]}"
        elif btn_id == "auto":
            canvas.autocorrect = not canvas.autocorrect
            flash_text = f"AUTO-SHAPE: {'ON' if canvas.autocorrect else 'OFF'}"
        elif btn_id == "style":
            tracker.write_style = "PINCH" if tracker.write_style == "INDEX" else "INDEX"
            flash_text = f"PEN STYLE: {tracker.write_style}"
        elif btn_id == "undo":
            if canvas.undo():
                flash_text = "UNDO"
        elif btn_id == "clear":
            canvas.clear()
            flash_text = "BOARD CLEARED"
        elif btn_id == "save":
            saved = canvas.save_png()
            flash_text = f"SAVED: {saved.name}"
        flash_until = now + 1.1

    print("B-Wand Air Whiteboard v0.4 started.")
    print("Gestures (INDEX mode): 1 Finger = Write/Draw | 2 Fingers = Hover/Lift | Open Palm = Erase | Fist = Rest")
    print("Keys: [A] Auto-Shape  [P] Pen Style (Index/Pinch)  [B] Dark/Light  [Z] Undo  [C] Clear  [S] Save  [Q] Quit")

    try:
        while True:
            cam_frame = camera.read_new()
            if cam_frame is None:
                time.sleep(0.003)
                continue

            cam_frame = cv2.flip(cam_frame, 1)
            now = time.perf_counter()
            dt = max(now - last_frame_time, 1e-4)
            fps = 0.85 * fps + 0.15 * (1.0 / dt) if fps > 0 else (1.0 / dt)
            last_frame_time = now

            rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(last_ts_ms + 1, int(now * 1000) - start_ts_ms)
            last_ts_ms = ts_ms
            detection = landmarker.detect_for_video(mp_image, ts_ms)
            hands = extract_hand_inputs(detection, mirrored=True)
            primary_hand, _ = sort_hands_by_role(hands, "Right")

            sample = tracker.update(primary_hand.landmarks if primary_hand else None, now)
            buttons = _build_toolbar_buttons(canvas, tracker.write_style)

            # Handle pen state on canvas
            if sample.state == "DRAW":
                hover_btn_id = None
                canvas.begin_or_continue_stroke(sample.x, sample.y)
            else:
                notice = canvas.finish_stroke()
                if notice:
                    flash_text = notice
                    flash_until = now + 1.2

                if sample.state == "ERASE":
                    hover_btn_id = None
                    canvas.erase_near(sample.x, sample.y, radius=36.0)
                elif sample.state == "HOVER":
                    # Check hands-free hover-dwell over toolbar buttons
                    hit_id = None
                    for btn_id, x1, y1, x2, y2, *_ in buttons:
                        if x1 <= sample.x <= x2 and y1 <= sample.y <= y2:
                            hit_id = btn_id
                            break
                    if hit_id is not None:
                        if hit_id != hover_btn_id:
                            hover_btn_id = hit_id
                            hover_since = now
                        elif (now - hover_since) >= dwell_seconds:
                            trigger_button(hit_id, now)
                            hover_btn_id = None
                            hover_since = now + 0.5
                    else:
                        hover_btn_id = None
                else:
                    hover_btn_id = None

            # Render full whiteboard
            board = canvas.render_board_only()

            # Draw top toolbar
            bar_bg = (34, 38, 46) if canvas.dark_mode else (235, 238, 245)
            cv2.rectangle(board, (0, 0), (CANVAS_W, TOOLBAR_H), bar_bg, -1)
            cv2.line(board, (0, TOOLBAR_H), (CANVAS_W, TOOLBAR_H), (180, 186, 198), 1)

            for btn_id, x1, y1, x2, y2, lbl, col, active in buttons:
                if btn_id.startswith("color_"):
                    cv2.rectangle(board, (x1, y1), (x2, y2), col, -1)
                    border = (0, 210, 255) if active else (130, 136, 148)
                    cv2.rectangle(board, (x1, y1), (x2, y2), border, 3 if active else 1)
                else:
                    fill = col if active else (62, 68, 80)
                    cv2.rectangle(board, (x1, y1), (x2, y2), fill, -1)
                    cv2.rectangle(board, (x1, y1), (x2, y2), (180, 188, 200), 1)
                    cv2.putText(board, lbl, (x1 + 10, y2 - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (250, 250, 250), 1, cv2.LINE_AA)

                # Dwell progress bar if hovering over button
                if hover_btn_id == btn_id:
                    prog = max(0.0, min(1.0, (now - hover_since) / dwell_seconds))
                    cv2.rectangle(board, (x1, y2 - 4), (x1 + int((x2 - x1) * prog), y2), (0, 230, 255), -1)

            # Right-side status badge in toolbar
            status_col = {
                "DRAW": (60, 200, 95),
                "HOVER": (235, 165, 45),
                "ERASE": (75, 85, 240),
                "REST": (140, 145, 155),
            }.get(sample.state, (160, 160, 160))
            cv2.putText(board, f"{sample.state}", (CANVAS_W - 225, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_col, 2, cv2.LINE_AA)
            cv2.putText(board, f"{fps:4.1f} FPS", (CANVAS_W - 102, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 138, 150), 1, cv2.LINE_AA)

            # Draw fingertip cursor indicator
            ix, iy = int(round(sample.x)), int(round(sample.y))
            if sample.state == "DRAW":
                cv2.circle(board, (ix, iy), max(5, canvas.current_thickness), canvas.current_color, -1, cv2.LINE_AA)
                cv2.circle(board, (ix, iy), max(8, canvas.current_thickness + 3), (0, 220, 255), 2, cv2.LINE_AA)
            elif sample.state == "ERASE":
                cv2.circle(board, (ix, iy), 36, (80, 90, 240), 2, cv2.LINE_AA)
            elif sample.state == "HOVER":
                cv2.circle(board, (ix, iy), 8, (235, 155, 35), 2, cv2.LINE_AA)
                cv2.circle(board, (ix, iy), 2, (235, 155, 35), -1, cv2.LINE_AA)

            # Flash notification
            if now < flash_until and flash_text:
                cv2.putText(board, flash_text, (20, TOOLBAR_H + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 180, 235), 2, cv2.LINE_AA)

            # Bottom-right Picture-in-Picture webcam preview
            pip_w, pip_h = 224, 168
            pip = cv2.resize(cam_frame, (pip_w, pip_h))
            for h_in in hands:
                draw_hand_skeleton(pip, h_in)
            px1, py1 = CANVAS_W - pip_w - 14, CANVAS_H - pip_h - 36
            board[py1 : py1 + pip_h, px1 : px1 + pip_w] = pip
            cv2.rectangle(board, (px1, py1), (px1 + pip_w, py1 + pip_h), status_col, 2)

            # Footer guide
            footer_col = (150, 158, 172) if canvas.dark_mode else (95, 102, 118)
            guide = (
                "1 Finger: Write/Draw  |  2 Fingers: Lift/Hover  |  Open Palm: Erase  |  Fist: Rest   "
                "||   [A] Auto-Shape  [P] Pen Style  [B] Theme  [Z] Undo  [C] Clear  [S] Save  [Q] Quit"
            )
            cv2.putText(board, guide, (14, CANVAS_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.44, footer_col, 1, cv2.LINE_AA)

            cv2.imshow("B-Wand Air Whiteboard (MeshFrontLab)", board)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            elif key in (ord("a"), ord("A")):
                trigger_button("auto", now)
            elif key in (ord("p"), ord("P")):
                trigger_button("style", now)
            elif key in (ord("b"), ord("B")):
                canvas.toggle_dark_mode()
                flash_text = "DARK CHALKBOARD" if canvas.dark_mode else "LIGHT WHITEBOARD"
                flash_until = now + 1.0
            elif key in (ord("z"), ord("Z")):
                trigger_button("undo", now)
            elif key in (ord("y"), ord("Y")):
                if canvas.redo():
                    flash_text = "REDO"
                    flash_until = now + 0.8
            elif key in (ord("c"), ord("C")):
                trigger_button("clear", now)
            elif key in (ord("s"), ord("S")):
                trigger_button("save", now)
    except KeyboardInterrupt:
        pass
    finally:
        camera.release()
        cv2.destroyAllWindows()
        landmarker.close()
        print("B-Wand Air Whiteboard stopped.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="B-Wand Air Whiteboard by MeshFrontLab")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--style", choices=["INDEX", "PINCH"], default="INDEX", help="Pen down style")
    parser.add_argument("--dark", action="store_true", help="Start in dark chalkboard theme")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_whiteboard(camera_index=args.camera, write_style=args.style, dark_mode=args.dark)
