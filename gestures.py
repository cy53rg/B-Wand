"""Hand gesture state machine translating 21 hand landmarks into desktop actions."""

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, List, Optional, Sequence, Tuple

from config import GestureConfig

# MediaPipe hand landmark indices
WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_PIP = 14
RING_TIP = 16
PINKY_PIP = 18
PINKY_TIP = 20


@dataclass
class GestureResult:
    mode: str = "IDLE"
    cursor_norm: Optional[Tuple[float, float]] = None
    actions: List[Tuple[str, object]] = field(default_factory=list)
    debug_info: str = ""


def _dist2d(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _hand_scale(lm) -> float:
    return max(_dist2d(lm[WRIST], lm[MIDDLE_MCP]), 1e-4)


def _finger_extended(lm, tip_idx: int, pip_idx: int) -> bool:
    """Checks if a finger is extended by comparing tip vs PIP distance from wrist."""
    return _dist2d(lm[WRIST], lm[tip_idx]) > _dist2d(lm[WRIST], lm[pip_idx]) * 1.12


def _extended_fingers(lm) -> Tuple[bool, bool, bool, bool]:
    """Returns (index, middle, ring, pinky) extension booleans."""
    return (
        _finger_extended(lm, INDEX_TIP, INDEX_PIP),
        _finger_extended(lm, MIDDLE_TIP, MIDDLE_PIP),
        _finger_extended(lm, RING_TIP, RING_PIP),
        _finger_extended(lm, PINKY_TIP, PINKY_PIP),
    )


class GestureRecognizer:
    """Interprets single-hand and two-hand gestures with hysteresis and cooldowns."""

    def __init__(self, cfg: GestureConfig) -> None:
        self.cfg = cfg
        self._pinching = False
        self._pinch_start_time = 0.0
        self._dragging = False
        self._last_click_time = 0.0

        self._right_pinching = False
        self._last_right_click_time = 0.0

        self._palm_history: Deque[Tuple[float, float]] = deque(maxlen=15)
        self._last_swipe_time = 0.0

        self._last_scroll_y: Optional[float] = None

        self._zoom_anchor_dist: Optional[float] = None
        self._last_zoom_time = 0.0

    def reset(self) -> List[Tuple[str, object]]:
        """Releases any held mouse buttons and resets transient state."""
        actions: List[Tuple[str, object]] = []
        if self._dragging:
            actions.append(("mouse_up", None))
        self._pinching = False
        self._dragging = False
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

        # Two-hand Zoom: when two hands are visible and both have index fingers up
        if len(hands) >= 2:
            h1, h2 = hands[0], hands[1]
            ext1 = _extended_fingers(h1)
            ext2 = _extended_fingers(h2)
            # Both hands pinching or pointing with index finger -> zoom mode
            h1_ready = ext1[0] or (_dist2d(h1[THUMB_TIP], h1[INDEX_TIP]) / _hand_scale(h1) < self.cfg.pinch_off_ratio)
            h2_ready = ext2[0] or (_dist2d(h2[THUMB_TIP], h2[INDEX_TIP]) / _hand_scale(h2) < self.cfg.pinch_off_ratio)

            if h1_ready and h2_ready:
                if self._dragging:
                    result.actions.append(("mouse_up", None))
                    self._dragging = False
                self._pinching = False
                self._last_scroll_y = None
                self._palm_history.clear()

                dist = _dist2d(h1[INDEX_TIP], h2[INDEX_TIP])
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

        # Single-hand gestures use the primary (first) detected hand
        lm = hands[0]
        scale = _hand_scale(lm)
        idx_ext, mid_ext, ring_ext, pinky_ext = _extended_fingers(lm)
        pinch_ratio = _dist2d(lm[THUMB_TIP], lm[INDEX_TIP]) / scale
        right_pinch_ratio = _dist2d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / scale

        # 1. Closed Fist -> Safety Pause (no cursor move, release drag)
        if not idx_ext and not mid_ext and not ring_ext and not pinky_ext and not self._pinching:
            result.actions.extend(self.reset())
            result.mode = "FIST (HOLD/REST)"
            return result

        # 2. Open Palm (all 4 fingers extended) -> Swipe Left / Right detection
        if idx_ext and mid_ext and ring_ext and pinky_ext and not self._pinching:
            self._last_scroll_y = None
            palm_x = lm[MIDDLE_MCP].x
            self._palm_history.append((now, palm_x))

            # Prune old samples outside the swipe window
            while self._palm_history and (now - self._palm_history[0][0]) > self.cfg.swipe_window_seconds:
                self._palm_history.popleft()

            if len(self._palm_history) >= 3 and (now - self._last_swipe_time) >= self.cfg.swipe_cooldown_seconds:
                dx = self._palm_history[-1][1] - self._palm_history[0][1]
                if abs(dx) >= self.cfg.swipe_min_distance:
                    swipe_action = "swipe_right" if dx > 0 else "swipe_left"
                    result.actions.append((swipe_action, None))
                    self._last_swipe_time = now
                    self._palm_history.clear()
                    result.mode = "SWIPE RIGHT" if dx > 0 else "SWIPE LEFT"
                    return result

            result.mode = "OPEN PALM (SWIPE READY)"
            return result

        self._palm_history.clear()

        # 3. Two-finger Scroll (index + middle up, ring + pinky down, not pinching)
        if idx_ext and mid_ext and not ring_ext and not pinky_ext and not self._pinching:
            if self._dragging:
                result.actions.append(("mouse_up", None))
                self._dragging = False

            # Check right-click pinch (thumb + middle tip)
            if not self._right_pinching and right_pinch_ratio < self.cfg.right_pinch_on_ratio:
                self._right_pinching = True
                if (now - self._last_right_click_time) >= self.cfg.right_click_cooldown_seconds:
                    result.actions.append(("right_click", None))
                    self._last_right_click_time = now
                    result.mode = "RIGHT CLICK"
                    return result
            elif self._right_pinching and right_pinch_ratio > self.cfg.right_pinch_off_ratio:
                self._right_pinching = False

            avg_y = (lm[INDEX_TIP].y + lm[MIDDLE_TIP].y) * 0.5
            if self._last_scroll_y is not None:
                dy = avg_y - self._last_scroll_y
                if abs(dy) >= self.cfg.scroll_deadzone:
                    # Moving hand up scrolls page up (positive), moving down scrolls down
                    amount = int(-dy * self.cfg.scroll_sensitivity)
                    if amount != 0:
                        result.actions.append(("scroll", amount))
            self._last_scroll_y = avg_y
            result.mode = "SCROLL (2 FINGERS)"
            return result

        self._last_scroll_y = None
        self._right_pinching = False

        # 4. Cursor Move + Left Click / Drag (Index finger pointing or Pinching)
        cursor_pt = lm[INDEX_TIP]
        result.cursor_norm = (cursor_pt.x, cursor_pt.y)

        if not self._pinching and pinch_ratio < self.cfg.pinch_on_ratio:
            self._pinching = True
            self._pinch_start_time = now
            self._dragging = False
        elif self._pinching:
            if pinch_ratio > self.cfg.pinch_off_ratio:
                # Released pinch
                if self._dragging:
                    result.actions.append(("mouse_up", None))
                    self._dragging = False
                    result.mode = "DROP"
                elif (now - self._last_click_time) >= self.cfg.click_cooldown_seconds:
                    result.actions.append(("click", None))
                    self._last_click_time = now
                    result.mode = "TAP / CLICK"
                self._pinching = False
                return result
            else:
                # Still pinching: promote to drag if held long enough
                if not self._dragging and (now - self._pinch_start_time) >= self.cfg.drag_hold_seconds:
                    self._dragging = True
                    result.actions.append(("mouse_down", None))

        result.mode = "DRAG" if self._dragging else ("PINCH" if self._pinching else "MOVE CURSOR")
        result.debug_info = f"pinch={pinch_ratio:.2f}"
        return result
