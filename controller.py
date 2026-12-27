"""Desktop controller with auto-centering, relative Air-Trackpad acceleration, and native Win32 input."""

import math
from typing import Tuple

from config import GestureConfig
from smoother import CursorSmoother
from win32_input import (
    VK_CONTROL,
    VK_LEFT,
    VK_LWIN,
    VK_MEDIA_PLAY_PAUSE,
    VK_MENU,
    VK_RIGHT,
    VK_S,
    VK_SHIFT,
    VK_TAB,
    VK_VOLUME_DOWN,
    VK_VOLUME_MUTE,
    VK_VOLUME_UP,
    VK_W,
    Win32Input,
)


class DesktopController:
    """Translates relative trackpad deltas, absolute positions, and gestures into Win32 inputs."""

    def __init__(self, cfg: GestureConfig) -> None:
        self.cfg = cfg
        self.dry_run = cfg.dry_run
        self._input = Win32Input()
        self.screen_w, self.screen_h = self._input.screen_size()

        self._raw_x: float = (self.screen_w - 1) * 0.5
        self._raw_y: float = (self.screen_h - 1) * 0.5
        self.cursor_x: float = self._raw_x
        self.cursor_y: float = self._raw_y
        self._last_rel_time: float = 0.0

        self.smoother = CursorSmoother(
            min_cutoff=cfg.filter_min_cutoff,
            beta=cfg.filter_beta,
            d_cutoff=cfg.filter_d_cutoff,
            deadzone_px=cfg.cursor_deadzone_px,
        )
        self.last_action_label = ""

    def center_cursor(self) -> Tuple[int, int]:
        """Snaps cursor cleanly to the middle of the screen on hand engage."""
        self._raw_x = (self.screen_w - 1) * 0.5
        self._raw_y = (self.screen_h - 1) * 0.5
        self.cursor_x = self._raw_x
        self.cursor_y = self._raw_y
        self._last_rel_time = 0.0
        self.smoother.reset()
        ix, iy = int(round(self.cursor_x)), int(round(self.cursor_y))
        if not self.dry_run:
            self._input.move_abs(ix, iy)
        return (ix, iy)

    def map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        mx = self.cfg.margin_x
        my = self.cfg.margin_y
        clamped_x = min(max(norm_x, mx), 1.0 - mx)
        clamped_y = min(max(norm_y, my), 1.0 - my)
        scaled_x = (clamped_x - mx) / max(1.0 - 2.0 * mx, 1e-4)
        scaled_y = (clamped_y - my) / max(1.0 - 2.0 * my, 1e-4)
        return scaled_x * (self.screen_w - 1), scaled_y * (self.screen_h - 1)

    def move_cursor(self, norm_x: float, norm_y: float, timestamp: float) -> Tuple[int, int]:
        raw_x, raw_y = self.map_to_screen(norm_x, norm_y)
        sx, sy = self.smoother.update(raw_x, raw_y, timestamp)
        self.cursor_x = max(0.0, min(float(self.screen_w - 1), sx))
        self.cursor_y = max(0.0, min(float(self.screen_h - 1), sy))
        ix, iy = int(round(self.cursor_x)), int(round(self.cursor_y))
        if not self.dry_run:
            self._input.move_abs(ix, iy)
        return (ix, iy)

    def move_cursor_relative(
        self,
        dx_norm: float,
        dy_norm: float,
        timestamp: float,
        precision_clutch: bool = False,
    ) -> Tuple[int, int]:
        """Relative Air-Trackpad glide with deadzone, FPS-independent velocity accel, and decoupled smoothing."""
        step = math.hypot(dx_norm, dy_norm)
        if step <= self.cfg.trackpad_deadzone_norm:
            self._last_rel_time = timestamp
            return (int(round(self.cursor_x)), int(round(self.cursor_y)))

        # Soft deadzone: smoothly subtract noise floor without a sudden jump
        eff_scale = (step - self.cfg.trackpad_deadzone_norm) / step
        dx_eff = dx_norm * eff_scale
        dy_eff = dy_norm * eff_scale

        dt = max(min(timestamp - self._last_rel_time, 0.1), 1e-3) if self._last_rel_time > 0.0 else (1.0 / 30.0)
        self._last_rel_time = timestamp
        velocity = (step - self.cfg.trackpad_deadzone_norm) / dt

        gain = self.cfg.trackpad_base_gain + self.cfg.trackpad_accel_gain * min(velocity * 0.65, 1.5)
        if precision_clutch:
            gain *= self.cfg.trackpad_precision_scale

        # Aspect-aware scaling so a comfortable ~22% relaxed wrist tilt reaches top-to-bottom
        scale_x = self.screen_w * 1.05
        scale_y = self.screen_h * 2.05
        self._raw_x = max(0.0, min(float(self.screen_w - 1), self._raw_x + dx_eff * scale_x * gain))
        self._raw_y = max(0.0, min(float(self.screen_h - 1), self._raw_y + dy_eff * scale_y * gain))

        sx, sy = self.smoother.update(self._raw_x, self._raw_y, timestamp)
        self.cursor_x = max(0.0, min(float(self.screen_w - 1), sx))
        self.cursor_y = max(0.0, min(float(self.screen_h - 1), sy))
        ix, iy = int(round(self.cursor_x)), int(round(self.cursor_y))
        if not self.dry_run:
            self._input.move_abs(ix, iy)
        return (ix, iy)

    def execute(self, action: str, value: object = None) -> None:
        self.last_action_label = action.upper()
        if self.dry_run:
            return

        if action == "click":
            self._input.left_click()
        elif action == "right_click":
            self._input.right_click()
        elif action == "mouse_down":
            self._input.left_down()
        elif action == "mouse_up":
            self._input.left_up()
        elif action == "swipe_right":
            self._input.key_tap(VK_RIGHT)
        elif action == "swipe_left":
            self._input.key_tap(VK_LEFT)
        elif action == "scroll":
            self._input.scroll(int(value or 0))
        elif action == "zoom":
            direction = int(value or 0)
            if direction != 0:
                self._input.zoom(direction * self.cfg.zoom_wheel_amount)
        elif action == "desktop_next":
            self._input.hotkey(VK_LWIN, VK_CONTROL, VK_RIGHT)
        elif action == "desktop_prev":
            self._input.hotkey(VK_LWIN, VK_CONTROL, VK_LEFT)
        elif action == "PLAY_PAUSE":
            self._input.key_tap(VK_MEDIA_PLAY_PAUSE)
        elif action == "MUTE":
            self._input.key_tap(VK_VOLUME_MUTE)
        elif action == "VOLUME_UP":
            self._input.key_tap(VK_VOLUME_UP)
        elif action == "VOLUME_DOWN":
            self._input.key_tap(VK_VOLUME_DOWN)
        elif action == "ALT_TAB":
            self._input.hotkey(VK_MENU, VK_TAB)
        elif action == "SCREENSHOT":
            self._input.hotkey(VK_LWIN, VK_SHIFT, VK_S)
        elif action == "NEXT_TAB":
            self._input.hotkey(VK_CONTROL, VK_TAB)
        elif action == "CLOSE_TAB":
            self._input.hotkey(VK_CONTROL, VK_W)

    def release_all(self) -> None:
        if not self.dry_run:
            try:
                self._input.release_modifiers()
            except Exception:
                pass
        self.smoother.reset()
