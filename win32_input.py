"""Native Windows Win32 SendInput backend for ultra-low-latency desktop control."""

import ctypes
from ctypes import wintypes
import sys
from typing import Tuple

# Mouse event flags
MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_RIGHTDOWN = 0x0008
MOUSEEVENTF_RIGHTUP = 0x0010
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_VIRTUALDESK = 0x4000
MOUSEEVENTF_ABSOLUTE = 0x8000

# Keyboard event flags
KEYEVENTF_KEYUP = 0x0002

# Input types
INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

# Virtual-Key codes
VK_TAB = 0x09
VK_SHIFT = 0x10
VK_CONTROL = 0x11
VK_MENU = 0x12  # Alt
VK_LEFT = 0x25
VK_RIGHT = 0x27
VK_LWIN = 0x5B
VK_S = 0x53
VK_W = 0x57
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_PLAY_PAUSE = 0xB3

# System metrics
SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79
SM_CXSCREEN = 0
SM_CYSCREEN = 1

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("mi", MOUSEINPUT),
        ("ki", KEYBDINPUT),
        ("hi", HARDWAREINPUT),
    ]


class INPUT(ctypes.Structure):
    _anonymous_ = ("_union",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("_union", _INPUT_UNION),
    ]


class Win32Input:
    """Zero-overhead Windows SendInput wrapper with per-monitor DPI awareness."""

    def __init__(self) -> None:
        self._is_windows = sys.platform == "win32"
        if self._is_windows:
            self._enable_dpi_awareness()
            self._user32 = ctypes.windll.user32
            self._send_input = self._user32.SendInput
            self._send_input.argtypes = (wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int)
            self._send_input.restype = wintypes.UINT
        else:
            self._user32 = None

    @staticmethod
    def _enable_dpi_awareness() -> None:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    def screen_size(self) -> Tuple[int, int]:
        if not self._is_windows:
            return (1920, 1080)
        w = int(self._user32.GetSystemMetrics(SM_CXSCREEN))
        h = int(self._user32.GetSystemMetrics(SM_CYSCREEN))
        return (max(w, 1), max(h, 1))

    def _dispatch(self, *events: INPUT) -> None:
        if not self._is_windows or not events:
            return
        arr = (INPUT * len(events))(*events)
        self._send_input(len(events), arr, ctypes.sizeof(INPUT))

    @staticmethod
    def _mouse_event(dx: int = 0, dy: int = 0, data: int = 0, flags: int = 0) -> INPUT:
        return INPUT(
            type=INPUT_MOUSE,
            mi=MOUSEINPUT(
                dx=dx,
                dy=dy,
                mouseData=ctypes.c_uint32(data).value,
                dwFlags=flags,
                time=0,
                dwExtraInfo=0,
            ),
        )

    @staticmethod
    def _key_event(vk: int, key_up: bool = False) -> INPUT:
        return INPUT(
            type=INPUT_KEYBOARD,
            ki=KEYBDINPUT(
                wVk=vk,
                wScan=0,
                dwFlags=KEYEVENTF_KEYUP if key_up else 0,
                time=0,
                dwExtraInfo=0,
            ),
        )

    def move_abs(self, x: int, y: int) -> None:
        if not self._is_windows:
            return
        vx = int(self._user32.GetSystemMetrics(SM_XVIRTUALSCREEN))
        vy = int(self._user32.GetSystemMetrics(SM_YVIRTUALSCREEN))
        vw = max(int(self._user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)), 1)
        vh = max(int(self._user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)), 1)

        abs_x = int(round((x - vx) * 65535 / max(vw - 1, 1)))
        abs_y = int(round((y - vy) * 65535 / max(vh - 1, 1)))
        abs_x = max(0, min(65535, abs_x))
        abs_y = max(0, min(65535, abs_y))

        self._dispatch(
            self._mouse_event(
                dx=abs_x,
                dy=abs_y,
                flags=MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
            )
        )

    def left_down(self) -> None:
        self._dispatch(self._mouse_event(flags=MOUSEEVENTF_LEFTDOWN))

    def left_up(self) -> None:
        self._dispatch(self._mouse_event(flags=MOUSEEVENTF_LEFTUP))

    def left_click(self) -> None:
        self._dispatch(
            self._mouse_event(flags=MOUSEEVENTF_LEFTDOWN),
            self._mouse_event(flags=MOUSEEVENTF_LEFTUP),
        )

    def right_click(self) -> None:
        self._dispatch(
            self._mouse_event(flags=MOUSEEVENTF_RIGHTDOWN),
            self._mouse_event(flags=MOUSEEVENTF_RIGHTUP),
        )

    def scroll(self, delta: int) -> None:
        if delta != 0:
            self._dispatch(self._mouse_event(data=delta, flags=MOUSEEVENTF_WHEEL))

    def zoom(self, delta: int) -> None:
        if delta == 0:
            return
        self._dispatch(
            self._key_event(VK_CONTROL, key_up=False),
            self._mouse_event(data=delta, flags=MOUSEEVENTF_WHEEL),
            self._key_event(VK_CONTROL, key_up=True),
        )

    def key_tap(self, vk: int) -> None:
        self._dispatch(
            self._key_event(vk, key_up=False),
            self._key_event(vk, key_up=True),
        )

    def hotkey(self, *vks: int) -> None:
        if not vks:
            return
        events = [self._key_event(vk, key_up=False) for vk in vks]
        events.extend(self._key_event(vk, key_up=True) for vk in reversed(vks))
        self._dispatch(*events)

    def release_modifiers(self) -> None:
        self._dispatch(
            self._mouse_event(flags=MOUSEEVENTF_LEFTUP),
            self._mouse_event(flags=MOUSEEVENTF_RIGHTUP),
            self._key_event(VK_CONTROL, key_up=True),
            self._key_event(VK_MENU, key_up=True),
            self._key_event(VK_SHIFT, key_up=True),
            self._key_event(VK_LWIN, key_up=True),
        )
