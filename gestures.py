"""B-Wand v0.3 gesture engine: Relative Trackpad, Point-and-Tap, Grab-and-Carry, and Bimanual Left/Right."""

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Deque, List, Optional, Sequence, Tuple

from config import GestureConfig
from smoother import CursorSmoother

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

CONTROL_MODES = ("TRACKPAD", "POINT_TAP", "ABSOLUTE")


@dataclass
class HandInput:
    landmarks: Sequence[object]
    handedness: str = "Right"  # "Left" or "Right"


@dataclass
class GestureResult:
    mode: str = "IDLE"
    cursor_norm: Optional[Tuple[float, float]] = None       # Used in ABSOLUTE / POINT_TAP
    cursor_delta: Optional[Tuple[float, float]] = None      # Used in TRACKPAD relative mode
    precision_clutch: bool = False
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
    return max(_dist3d(lm[WRIST], lm[MIDDLE_MCP]), 1e-4)


def _palm_center(lm) -> Tuple[float, float]:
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
    v1x, v1y, v1z = a.x - b.x, a.y - b.y, _z(a) - _z(b)
    v2x, v2y, v2z = c.x - b.x, c.y - b.y, _z(c) - _z(b)
    n1 = math.sqrt(v1x * v1x + v1y * v1y + v1z * v1z)
    n2 = math.sqrt(v2x * v2x + v2y * v2y + v2z * v2z)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_val = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y + v1z * v2z) / (n1 * n2)))
    return math.degrees(math.acos(cos_val))


def _finger_extended(lm, mcp_idx: int, pip_idx: int, tip_idx: int) -> bool:
    angle = _joint_angle_deg(lm[mcp_idx], lm[pip_idx], lm[tip_idx])
    dist_ok = _dist2d(lm[WRIST], lm[tip_idx]) > _dist2d(lm[WRIST], lm[pip_idx]) * 1.06
    return angle > 130.0 and dist_ok


def _extended_fingers(lm) -> Tuple[bool, bool, bool, bool]:
    return (
        _finger_extended(lm, INDEX_MCP, INDEX_PIP, INDEX_TIP),
        _finger_extended(lm, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
        _finger_extended(lm, RING_MCP, RING_PIP, RING_TIP),
        _finger_extended(lm, PINKY_MCP, PINKY_PIP, PINKY_TIP),
    )


def _is_closed_fist(ext: Tuple[bool, bool, bool, bool]) -> bool:
    return not any(ext)


def sort_hands_by_role(hands: Sequence[HandInput], dominant: str = "Right") -> Tuple[Optional[HandInput], Optional[HandInput]]:
    """Separates hands into (primary/dominant, secondary/off_hand) without swapping."""
    if not hands:
        return (None, None)
    if len(hands) == 1:
        return (hands[0], None)

    primary = None
    secondary = None
    for h in hands:
        if h.handedness == dominant and primary is None:
            primary = h
        elif secondary is None:
            secondary = h
        elif primary is None:
            primary = h
    return (primary, secondary)


class GestureRecognizer:
    """v0.3 Gesture Engine with Relative Air-Trackpad, Point-and-Tap, Grab-and-Carry, and Bimanual control."""

    def __init__(self, cfg: GestureConfig, dominant_hand: str = "Right") -> None:
        self.cfg = cfg
        self.control_mode = cfg.default_mode
        self.dominant_hand = dominant_hand

        # Relative trackpad anchor + palm pre-filter (eliminates noise amplification on dx/dy)
        self._palm_filter = CursorSmoother(min_cutoff=1.4, beta=0.35, d_cutoff=1.0, deadzone_px=0.0)
        self._prev_palm: Optional[Tuple[float, float]] = None

        # Pinch click / drag
        self._pinching = False
        self._pinch_start_time = 0.0
        self._dragging = False
        self._drag_source: Optional[str] = None  # "pinch" or "grab"
        self._last_click_time = 0.0
        self._locked_cursor: Optional[Tuple[float, float]] = None

        # Grab-and-Carry ("Pack & Drop")
        self._was_open_hand = False
        self._grab_start_time: Optional[float] = None

        # Point-and-Tap Z-impulse tracking
        self._z_history: Deque[Tuple[float, float]] = deque(maxlen=6)
        self._last_air_tap_time = 0.0

        # Right-click pinch
        self._right_pinching = False
        self._last_right_click_time = 0.0

        # Single-hand swipe
        self._palm_history: Deque[Tuple[float, float, float]] = deque(maxlen=15)
        self._last_swipe_time = 0.0

        # Two-finger scroll
        self._last_scroll_y: Optional[float] = None

        # Two-hand bimanual zoom & synchronized swipe
        self._zoom_anchor_dist: Optional[float] = None
        self._last_zoom_time = 0.0
        self._bimanual_mid_history: Deque[Tuple[float, float]] = deque(maxlen=12)
        self._last_bimanual_swipe_time = 0.0

    @property
    def is_busy(self) -> bool:
        """True while actively dragging or zooming so the Intent Engine stays locked awake."""
        return self._dragging or self._zoom_anchor_dist is not None

    def cycle_control_mode(self) -> Tuple[str, List[Tuple[str, object]]]:
        actions = self.reset()
        idx = CONTROL_MODES.index(self.control_mode)
        self.control_mode = CONTROL_MODES[(idx + 1) % len(CONTROL_MODES)]
        return (self.control_mode, actions)

    def reset(self) -> List[Tuple[str, object]]:
        actions: List[Tuple[str, object]] = []
        if self._dragging:
            actions.append(("mouse_up", None))
        self._palm_filter.reset()
        self._prev_palm = None
        self._pinching = False
        self._dragging = False
        self._drag_source = None
        self._locked_cursor = None
        self._was_open_hand = False
        self._grab_start_time = None
        self._z_history.clear()
        self._right_pinching = False
        self._palm_history.clear()
        self._last_scroll_y = None
        self._zoom_anchor_dist = None
        self._bimanual_mid_history.clear()
        return actions

    def _compute_cursor_output(self, result: GestureResult, anchor_x: float, anchor_y: float) -> None:
        if self.control_mode == "TRACKPAD":
            if self._prev_palm is not None:
                dx = anchor_x - self._prev_palm[0]
                dy = anchor_y - self._prev_palm[1]
                if math.hypot(dx, dy) <= self.cfg.trackpad_max_step_norm:
                    result.cursor_delta = (dx, dy)
            self._prev_palm = (anchor_x, anchor_y)
        else:
            result.cursor_norm = (anchor_x, anchor_y)

    def update(self, hands: Sequence[HandInput], now: float) -> GestureResult:
        result = GestureResult()

        if not hands:
            result.actions.extend(self.reset())
            result.mode = "NO HAND"
            return result

        primary, secondary = sort_hands_by_role(hands, self.dominant_hand)
        if primary is None:
            result.actions.extend(self.reset())
            result.mode = "NO HAND"
            return result

        # --- BIMANUAL TWO-HAND ENGINE (True Left / Right Separation) ---
        if secondary is not None:
            p_ext = _extended_fingers(primary.landmarks)
            s_ext = _extended_fingers(secondary.landmarks)

            # Case A: Off-hand closed fist = Precision Clutch! Dominant hand glides at 35% speed.
            if _is_closed_fist(s_ext) and not _is_closed_fist(p_ext):
                result.precision_clutch = True
                self._zoom_anchor_dist = None
                self._bimanual_mid_history.clear()
                # Fall through to primary hand control with precision_clutch enabled
            else:
                # Case B: Both hands open/active -> Zoom (spread/pinch) OR Bimanual Swipe (both move together)
                if self._dragging:
                    result.actions.append(("mouse_up", None))
                    self._dragging = False
                    self._drag_source = None
                self._pinching = False
                self._locked_cursor = None
                self._palm_filter.reset()
                self._prev_palm = None
                self._last_scroll_y = None
                self._palm_history.clear()

                p1 = _palm_center(primary.landmarks)
                p2 = _palm_center(secondary.landmarks)
                span = math.hypot(p1[0] - p2[0], p1[1] - p2[1])
                mid_x = (p1[0] + p2[0]) * 0.5

                # Track synchronized two-hand horizontal swipe (switch virtual desktop)
                self._bimanual_mid_history.append((now, mid_x))
                while self._bimanual_mid_history and (now - self._bimanual_mid_history[0][0]) > self.cfg.swipe_window_seconds:
                    self._bimanual_mid_history.popleft()

                span_delta = 0.0 if self._zoom_anchor_dist is None else (span - self._zoom_anchor_dist)
                if (
                    len(self._bimanual_mid_history) >= 3
                    and abs(span_delta) < self.cfg.zoom_step_threshold * 1.5
                    and (now - self._last_bimanual_swipe_time) >= self.cfg.bimanual_swipe_cooldown_seconds
                ):
                    mid_dx = self._bimanual_mid_history[-1][1] - self._bimanual_mid_history[0][1]
                    if abs(mid_dx) >= self.cfg.bimanual_swipe_min_distance:
                        action = "desktop_next" if mid_dx > 0 else "desktop_prev"
                        result.actions.append((action, None))
                        self._last_bimanual_swipe_time = now
                        self._bimanual_mid_history.clear()
                        self._zoom_anchor_dist = span
                        result.mode = "2-HAND DESKTOP SWITCH"
                        return result

                # Smooth continuous two-hand zoom
                if self._zoom_anchor_dist is None:
                    self._zoom_anchor_dist = span
                elif (
                    abs(span_delta) >= self.cfg.zoom_step_threshold
                    and (now - self._last_zoom_time) >= self.cfg.zoom_cooldown_seconds
                ):
                    direction = 1 if span_delta > 0 else -1
                    result.actions.append(("zoom", direction))
                    self._zoom_anchor_dist = span
                    self._last_zoom_time = now

                result.mode = f"2-HAND ZOOM ({primary.handedness[0]}+{secondary.handedness[0]})"
                result.debug_info = f"span={span:.2f}"
                return result
        else:
            self._zoom_anchor_dist = None
            self._bimanual_mid_history.clear()

        # --- PRIMARY HAND ENGINE ---
        lm = primary.landmarks
        scale = _palm_scale(lm)
        raw_palm_x, raw_palm_y = _palm_center(lm)
        palm_x, palm_y = self._palm_filter.update(raw_palm_x, raw_palm_y, now)
        idx_ext, mid_ext, ring_ext, pinky_ext = _extended_fingers(lm)
        ext = (idx_ext, mid_ext, ring_ext, pinky_ext)

        pinch_ratio = _dist3d(lm[THUMB_TIP], lm[INDEX_TIP]) / scale
        right_pinch_ratio = _dist3d(lm[THUMB_TIP], lm[MIDDLE_TIP]) / scale
        result.pinch_ratio = pinch_ratio

        # 1. Grab-and-Carry ("Pack & Drop"): transitioning from Open Hand -> Closed Fist grabs & drags!
        if self.cfg.grab_enable and _is_closed_fist(ext) and not self._pinching:
            if self._drag_source == "grab":
                # Actively carrying grabbed item
                self._compute_cursor_output(result, palm_x, palm_y)
                result.mode = "GRAB CARRY"
                return result
            elif self._was_open_hand:
                if self._grab_start_time is None:
                    self._grab_start_time = now
                if (now - self._grab_start_time) >= self.cfg.grab_hold_seconds:
                    self._dragging = True
                    self._drag_source = "grab"
                    self._grab_start_time = None
                    result.actions.append(("mouse_down", None))
                    self._compute_cursor_output(result, palm_x, palm_y)
                    result.mode = "GRAB START"
                    return result
                result.mode = "GRABBING..."
                return result
            else:
                # Plain closed fist (not preceded by open hand) -> Rest / Clutch Lift
                self._palm_filter.reset()
                self._prev_palm = None
                self._palm_history.clear()
                self._last_scroll_y = None
                result.mode = "FIST (REST / CLUTCH)"
                return result
        else:
            self._grab_start_time = None
            if self._drag_source == "grab":
                # Opened hand -> Drop!
                self._dragging = False
                self._drag_source = None
                result.actions.append(("mouse_up", None))
                self._was_open_hand = False
                result.mode = "GRAB DROP"
                return result

        # Track whether hand was recently open (enables natural open -> cup/grab transition)
        open_hand = idx_ext and mid_ext and (ring_ext or pinky_ext)
        if open_hand and pinch_ratio > self.cfg.pinch_lock_ratio:
            self._was_open_hand = True
        elif not _is_closed_fist(ext):
            self._was_open_hand = False

        # 2. Point-and-Tap Mode (Index pointing + forward Z-push air-tap impulse)
        if self.control_mode == "POINT_TAP" and idx_ext and not mid_ext and not ring_ext and not pinky_ext and not self._pinching:
            tip = lm[INDEX_TIP]
            tip_z = _z(tip)
            self._z_history.append((now, tip_z))
            while self._z_history and (now - self._z_history[0][0]) > 0.16:
                self._z_history.popleft()

            result.cursor_norm = (tip.x, tip.y)
            if len(self._z_history) >= 3 and (now - self._last_air_tap_time) >= self.cfg.air_tap_cooldown_seconds:
                dt = max(self._z_history[-1][0] - self._z_history[0][0], 1e-3)
                vz = (self._z_history[-1][1] - self._z_history[0][1]) / dt
                if vz <= self.cfg.air_tap_z_velocity:
                    result.actions.append(("click", None))
                    self._last_air_tap_time = now
                    self._z_history.clear()
                    result.mode = "AIR TAP!"
                    return result

            result.mode = "POINT & TAP"
            result.debug_info = f"z={tip_z:.3f}"
            return result
        else:
            self._z_history.clear()

        # 3. Two-Finger Scroll (index + middle up, ring + pinky curled)
        if idx_ext and mid_ext and not ring_ext and not pinky_ext and not self._pinching:
            if self._dragging:
                result.actions.append(("mouse_up", None))
                self._dragging = False
                self._drag_source = None
            self._locked_cursor = None
            self._palm_filter.reset()
            self._prev_palm = None
            self._palm_history.clear()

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

        # 4. Right-Click Pinch (thumb + middle tip) with proper hysteresis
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

        # 5. Open-Hand Fast Horizontal Swipe (uses raw palm velocity so fast flicks are never dampened)
        if open_hand and not self._pinching and pinch_ratio > self.cfg.pinch_lock_ratio:
            self._palm_history.append((now, raw_palm_x, raw_palm_y))
            while self._palm_history and (now - self._palm_history[0][0]) > self.cfg.swipe_window_seconds:
                self._palm_history.popleft()

            if len(self._palm_history) >= 3 and (now - self._last_swipe_time) >= self.cfg.swipe_cooldown_seconds:
                dt_sw = max(self._palm_history[-1][0] - self._palm_history[0][0], 1e-3)
                dx = self._palm_history[-1][1] - self._palm_history[0][1]
                dy = self._palm_history[-1][2] - self._palm_history[0][2]
                vx = abs(dx) / dt_sw
                if (
                    abs(dx) >= self.cfg.swipe_min_distance
                    and vx >= self.cfg.swipe_min_velocity
                    and abs(dx) > abs(dy) * 2.0
                ):
                    action = "swipe_right" if dx > 0 else "swipe_left"
                    result.actions.append((action, None))
                    self._last_swipe_time = now
                    self._palm_history.clear()
                    self._prev_palm = (palm_x, palm_y)
                    result.mode = "SWIPE RIGHT" if dx > 0 else "SWIPE LEFT"
                    return result
        else:
            self._palm_history.clear()

        # 6. Cursor Glide + 3D Pinch Click / Drag with Pinch-Lock
        if not self._pinching and pinch_ratio < self.cfg.pinch_on_ratio:
            self._pinching = True
            self._pinch_start_time = now
            self._dragging = False
            if self._locked_cursor is None:
                self._locked_cursor = (palm_x, palm_y)
        elif self._pinching:
            if pinch_ratio > self.cfg.pinch_off_ratio:
                if self._dragging and self._drag_source == "pinch":
                    result.actions.append(("mouse_up", None))
                    self._dragging = False
                    self._drag_source = None
                    result.mode = "DROP"
                elif (now - self._last_click_time) >= self.cfg.click_cooldown_seconds:
                    result.actions.append(("click", None))
                    self._last_click_time = now
                    result.mode = "TAP / CLICK"
                self._pinching = False
                self._locked_cursor = None
                self._prev_palm = (palm_x, palm_y)
                return result
            else:
                if not self._dragging and (now - self._pinch_start_time) >= self.cfg.drag_hold_seconds:
                    self._dragging = True
                    self._drag_source = "pinch"
                    self._locked_cursor = None
                    result.actions.append(("mouse_down", None))
        else:
            if pinch_ratio < self.cfg.pinch_lock_ratio:
                if self._locked_cursor is None:
                    self._locked_cursor = (palm_x, palm_y)
            else:
                self._locked_cursor = None

        if self._dragging:
            self._compute_cursor_output(result, palm_x, palm_y)
            result.mode = "PINCH DRAG"
        elif self._pinching:
            if self.control_mode != "TRACKPAD":
                result.cursor_norm = self._locked_cursor or (palm_x, palm_y)
            self._prev_palm = (palm_x, palm_y)
            result.mode = "PINCH"
        elif self._locked_cursor is not None:
            if self.control_mode != "TRACKPAD":
                result.cursor_norm = self._locked_cursor
            self._prev_palm = (palm_x, palm_y)
            result.mode = "PINCH READY"
        else:
            self._compute_cursor_output(result, palm_x, palm_y)
            suffix = " [PRECISION]" if result.precision_clutch else ""
            result.mode = f"{self.control_mode}{suffix}"

        result.debug_info = f"pinch={pinch_ratio:.2f}"
        return result
