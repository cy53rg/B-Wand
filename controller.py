"""Desktop controller mapping gestures and custom actions to native Win32 SendInput."""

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
    """Translates normalized palm coordinates and gesture actions into Windows OS inputs."""

    def __init__(self, cfg: GestureConfig) -> None:
        self.cfg = cfg
        self.dry_run = cfg.dry_run
        self._input = Win32Input()
        self.screen_w, self.screen_h = self._input.screen_size()

        self.smoother = CursorSmoother(
            min_cutoff=cfg.filter_min_cutoff,
            beta=cfg.filter_beta,
            d_cutoff=cfg.filter_d_cutoff,
            deadzone_px=cfg.cursor_deadzone_px,
        )
        self.last_action_label = ""

    def map_to_screen(self, norm_x: float, norm_y: float) -> Tuple[float, float]:
        """Maps inner active box coordinates [margin, 1-margin] to full screen pixels."""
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
        ix, iy = int(round(sx)), int(round(sy))
        if not self.dry_run:
            self._input.move_abs(ix, iy)
        return ix, iy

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
