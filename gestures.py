"""v0.2 3D whole-hand gesture recognition engine with palm anchoring and pinch-lock."""

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, List, Optional, Sequence, Tuple

from config import GestureConfig

# MediaPipe 21-point hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20


@dataclass
class GestureResult:
    mode: str = "IDLE"
    cursor_norm: Optional[Tuple[float, float]] = None
    actions: List[Tuple[str, object]] = field(default_factory=list)
    pinch_ratio: float = 1.0
    debug_info: str = ""


def _z(pt) -> float:
    return float(getattr(pt, "z", 0.0))


def _dist3d(a, b) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (_z(a) - _z(b)) ** 2)


def _dist2d(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _palm_scale(lm) -> float:
    """3D palm size from wrist to middle-finger knuckle for camera-distance invariance."""
    return max(_dist3d(lm[WRIST], lm[MIDDLE_MCP]), 1e-4)


def _palm_center(lm) -> Tuple[float, float]:
    """Stable palm anchor weighted across wrist and the four finger knuckles.

    Moving your whole hand glides this point smoothly, while pinching your
    fingers barely shifts it.
    """
    weights = (
        (WRIST, 0.20),
        (INDEX_MCP, 0.25),
        (MIDDLE_MCP, 0.25),
        (RING_MCP, 0.15),
        (PINKY_MCP, 0.15),
    )
    x = sum(lm[i].x * w for i, w in weights)
    y = sum(lm[i].y * w for i, w in weights)
    return (x, y)


def _joint_angle_deg(a, b, c) -> float:
    """Angle in degrees at vertex b formed by segments b->a and b->c (3D)."""
    v1x, v1y, v1z = a.x - b.x, a.y - b.y, _z(a) - _z(b)
    v2x, v2y, v2z = c.x - b.x, c.y - b.y, _z(c) - _z(b)
    n1 = math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
    n2 = math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_val = (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)
    cos_val = max(-1.0, min(1.0, cos_val))
    return math.degrees(math.acos(cos_val))


def _finger_extended(lm, mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
    """Rotation-invariant check combining PIP joint angle and wrist distance."""
    angle = _joint_angle_deg(lm[mcp_idx], lm[pip_idx], lm[tip_idx])
    dist_ok = _dist2d(lm[WRIST], lm[tip_idx]) > _dist2d(lm[WRIST], lm[pip_idx]) * 1.06
    return angle > 130.0 and dist_ok


def _extended_fingers(lm) -> Tuple[bool, bool, bool, bool]:
    """Returns (index, middle, ring, pinky) extension booleans."""
    return (
        _finger_extended(lm, INDEX_MCP, INDEX_PIP, INDEX_TIP),
        _finger_extended(lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
        _finger_extended(lm, RING_MCP, RING_PIP, RING_TIP),
        _finger_extended(lm, PINKY_MCP, PINKY_PIP, PINKY_TIP),
    )


class GestureRecognizer:
    """Whole-hand 3D gesture state machine with pinch-lock and swipe detection."""

    def __init__(self, cfg: GestureConfig) -> None:
        self.cfg = cfg

        self._pinching = False
        self._pinch_start_time = 0.0
        self._dragging = False
        self._last_click_time = 0.0
        self._locked_cursor: Optional[Tuple[float, float]] = None

        self._right_pinching = False
        self._last_right_click_time = 0.0

        self._palm_history: Deque[Tuple[float, float, float]] = deque(maxlen=15)
        self._last_swipe_time = 0.0

        self._last_scroll_y: Optional[float] = None
        self._zoom_anchor_dist: Optional[float] = None
        self._last_zoom_time = 0.0

    def reset(self) -> List[Tuple[str, object]]:
        """Releases any held mouse buttons and clears transient gesture state."""
        actions: List[Tuple[str, object]] = []
        if self._dragging:
            actions.append(("mouse_up", None))
        self._pinching = False
        self._dragging = False
        self._locked_cursor = None
        self._right_pinching = False
        self._palm_history.clear()
        self._last_scroll_y = None
        self._zoom_anchor_dist = None
        return actions

    def update(self, hands: Sequence[Sequence[object]], now: float) -> GestureResult:
        result = GestureResult()

        if not hands:
            result.actions.extend(self.reset())
            result.mode = "NO HAND"
            return result

        # 1. Two-Hand Zoom: whenever two hands are clearly visible, track palm-to-palm span
        if len(hands) >= 2:
            if self._dragging:
                result.actions.append(("mouse_up", None))
                self._dragging = False
            self._pinching = False
            self._locked_cursor = None
            self._last_scroll_y = None
            self._palm_history.clear()

            p1 = _palm_center(hands[0])
            p2 = _palm_center(hands[1])
            dist = math.hypot(p1[0] - p2[0], p1[1] - p2[1])

            if self._zoom_anchor_dist is None:
                self._zoom_anchor_dist = dist
            else:
                delta = dist - self._zoom_anchor_dist
                if (
                    abs(delta) >= self.cfg.zoom_step_threshold
                    and (now - self._last_zoom_time) >= self.cfg.zoom_cooldown_seconds
                ):
                    direction = 1 if delta > 0 else -1
                    result.actions.append(("zoom", direction))
                    self._zoom_anchor_dist = dist
                    self._last_zoom_time = now

            result.mode = "ZOOM (2 HANDS)"
            result.debug_info = f"span={dist:.2f}"
            return result

        self._zoom_anchor_dist = None

        # Primary hand analysis
        lm = hands[0]
        scale = _palm_scale(lm)
        palm_x, palm_y = _palm_center(lm)
        idx_ext, mid_ext, ring_ext, pinky_ext = _extended_fingers(lm)

        pinch_ratio = _dist3d(lm[THUMB_TIP], lm[INDEX_TIP]) / scale
        right_pinch_ratio = _dist3d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / scale
        result.pinch_ratio = pinch_ratio

        # 2. Closed Fist -> Rest / Freeze cursor safely
        if not idx_ext and not mid_ext and not ring_ext and not pinky_ext and not self._pinching:
            result.actions.extend(self.reset())
            result.mode = "FIST (REST)"
            return result

        # 3. Two-Finger Scroll (index + middle extended, ring + pinky curled)
        if idx_ext and mid_ext and not ring_ext and not pinky_ext and not self._pinching:
            if self._dragging:
                result.actions.append(("mouse_up", None))
                self._dragging = False
            self._locked_cursor = None
            self._palm_history.clear()

            # Allow quick right-click tap with thumb + middle finger in 2-finger pose
            if not self._right_pinching and right_pinch_ratio < self.cfg.right_pinch_on_ratio:
                self._right_pinching = True
                if (now - self._last_right_click_time) >= self.cfg.right_click_cooldown_seconds:
                    result.actions.append(("right_click", None))
                    self._last_right_click_time = now
                    result.mode = "RIGHT CLICK"
                    return result
            elif self._right_pinching and right_pinch_ratio > self.cfg.right_pinch_off_ratio:
                self._right_pinching = False

            if self._last_scroll_y is not None:
                dy = palm_y - self._last_scroll_y
                if abs(dy) >= self.cfg.scroll_deadzone:
                    amount = int(-dy * self.cfg.scroll_sensitivity)
                    if amount != 0:
                        result.actions.append(("scroll", amount))
            self._last_scroll_y = palm_y
            result.mode = "SCROLL (2 FINGERS)"
            return result

        self._last_scroll_y = None
        self._right_pinching = False

        # 4. Right-Click Pinch (thumb + middle tip) when not left-pinching
        if not self._pinching:
            if not self._right_pinching and right_pinch_ratio < self.cfg.right_pinch_on_ratio and pinch_ratio > self.cfg.pinch_on_ratio:
                self._right_pinching = True
                if (now - self._last_right_click_time) >= self.cfg.right_click_cooldown_seconds:
                    result.actions.append(("right_click", None))
                    self._last_right_click_time = now
                    result.mode = "RIGHT CLICK"
                    return result
            elif self._right_pinching and right_pinch_ratio > self.cfg.right_pinch_off_ratio:
                self._right_pinching = False

        # 5. Open-Hand Fast Horizontal Swipe (3+ fingers open, not pinching)
        open_hand = idx_ext and mid_ext and (ring_ext or pinky_ext)
        if open_hand and not self._pinching and pinch_ratio > self.cfg.pinch_lock_ratio:
            self._palm_history.append((now, palm_x, palm_y))
            while self._palm_history and (now - self._palm_history[0][0]) > self.cfg.swipe_window_seconds:
                self._palm_history.popleft()

            if len(self._palm_history) >= 3 and (now - self._last_swipe_time) >= self.cfg.swipe_cooldown_seconds:
                dx = self._palm_history[-1][1] - self._palm_history[0][1]
                dy = self._palm_history[-1][2] - self._palm_history[0][2]
                if abs(dx) >= self.cfg.swipe_min_distance and abs(dx) > abs(dy) * 1.8:
                    action = "swipe_right" if dx > 0 else "swipe_left"
                    result.actions.append((action, None))
                    self._last_swipe_time = now
                    self._palm_history.clear()
                    result.mode = "SWIPE RIGHT" if dx > 0 else "SWIPE LEFT"
                    return result
        else:
            self._palm_history.clear()

        # 6. Whole-Hand Palm Cursor Glide + 3D Pinch Click / Drag with Pinch-Lock
        if not self._pinching and pinch_ratio < self.cfg.pinch_on_ratio:
            self._pinching = True
            self._pinch_start_time = now
            self._dragging = False
            if self._locked_cursor is None:
                self._locked_cursor = (palm_x, palm_y)
        elif self._pinching:
            if pinch_ratio > self.cfg.pinch_off_ratio:
                if self._dragging:
                    result.actions.append(("mouse_up", None))
                    self._dragging = False
                    result.mode = "DROP"
                elif (now - self._last_click_time) >= self.cfg.click_cooldown_seconds:
                    result.actions.append(("click", None))
                    self._last_click_time = now
                    result.mode = "TAP / CLICK"
                self._pinching = False
                self._locked_cursor = None
                return result
            else:
                if not self._dragging and (now - self._pinch_start_time) >= self.cfg.drag_hold_seconds:
                    self._dragging = True
                    self._locked_cursor = None  # Unlock cursor so drag flows naturally
                    result.actions.append(("mouse_down", None))
        else:
            # Pinch-Lock: freeze cursor slightly before fingers touch so tap stays accurate
            if pinch_ratio < self.cfg.pinch_lock_ratio:
                if self._locked_cursor is None:
                    self._locked_cursor = (palm_x, palm_y)
            else:
                self._locked_cursor = None

        if self._dragging:
            result.cursor_norm = (palm_x, palm_y)
            result.mode = "DRAG"
        elif self._pinching:
            result.cursor_norm = self._locked_cursor or (palm_x, palm_y)
            result.mode = "PINCH"
        elif self._locked_cursor is not None:
            result.cursor_norm = self._locked_cursor
            result.mode = "PINCH READY"
        else:
            result.cursor_norm = (palm_x, palm_y)
            result.mode = "HAND GLIDE"

        result.debug_info = f"pinch={pinch_ratio:.2f}"
        return result
