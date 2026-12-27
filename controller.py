"""Windows desktop input executor using PyAutoGUI with DPI awareness."""

import ctypes
import sys
from typing import Tuple

import pyautogui

from config import GestureConfig
from smoother import CursorSmoother


def _enable_windows_dpi_awareness() -> None:
    """Ensures screen dimensions and cursor coordinates match physical pixels on Windows."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # Per-monitor DPI aware
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class DesktopController:
    """Translates normalized cursor coordinates and gesture actions into Windows OS inputs."""

    def __init__(self, cfg: GestureConfig) -> None:
        _enable_windows_dpi_awareness()
        self.cfg = cfg
        self.dry_run = cfg.dry_run

        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0

        self.screen_w, self.screen_h = pyautogui.size()
        self.smoother = CursorSmoother(
            min_cutoff=cfg.filter_min_cutoff,
            beta=cfg.filter_beta,
            d_cutoff=cfg.filter_d_cutoff,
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
            pyautogui.moveTo(ix, iy, _pause=False)
        return ix, iy

    def execute(self, action: str, value: object = None) -> None:
        self.last_action_label = action.upper()
        if self.dry_run:
            return

        if action == "click":
            pyautogui.click(_pause=False)
        elif action == "right_click":
            pyautogui.rightClick(_pause=False)
        elif action == "mouse_down":
            pyautogui.mouseDown(_pause=False)
        elif action == "mouse_up":
            pyautogui.mouseUp(_pause=False)
        elif action == "swipe_right":
            pyautogui.press("right", _pause=False)
        elif action == "swipe_left":
            pyautogui.press("left", _pause=False)
        elif action == "scroll":
            pyautogui.scroll(int(value or 0), _pause=False)
        elif action == "zoom":
            direction = int(value or 0)
            if direction != 0:
                pyautogui.keyDown("ctrl", _pause=False)
                try:
                    pyautogui.scroll(direction * self.cfg.zoom_wheel_amount, _pause=False)
                finally:
                    pyautogui.keyUp("ctrl", _pause=False)

    def release_all(self) -> None:
        if not self.dry_run:
            try:
                pyautogui.mouseUp(_pause=False)
                pyautogui.keyUp("ctrl", _pause=False)
            except Exception:
                pass
        self.smoother.reset()
