"""Tunable configuration for the Air Gesture Desktop Controller."""

from dataclasses import dataclass


@dataclass
class GestureConfig:
    # Camera settings
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    mirror_camera: bool = True

    # Active tracking box margins (0.0 to 0.4).
    # Keeping margins lets you reach screen edges without stretching off-camera.
    margin_x: float = 0.16
    margin_y: float = 0.14

    # One Euro Filter smoothing parameters (cursor stability vs. responsiveness)
    filter_min_cutoff: float = 1.2
    filter_beta: float = 0.04
    filter_d_cutoff: float = 1.0

    # Pinch thresholds (normalized by hand scale: wrist to middle-finger knuckle)
    pinch_on_ratio: float = 0.38
    pinch_off_ratio: float = 0.50
    drag_hold_seconds: float = 0.30
    click_cooldown_seconds: float = 0.25

    # Right-click (thumb + middle finger pinch)
    right_pinch_on_ratio: float = 0.36
    right_pinch_off_ratio: float = 0.48
    right_click_cooldown_seconds: float = 0.55

    # Swipe settings (open palm fast horizontal motion)
    swipe_window_seconds: float = 0.22
    swipe_min_distance: float = 0.20  # Normalized frame width
    swipe_cooldown_seconds: float = 0.65

    # Two-finger vertical scroll
    scroll_deadzone: float = 0.012
    scroll_sensitivity: float = 650.0

    # Two-hand zoom (Ctrl + mouse wheel)
    zoom_deadzone: float = 0.018
    zoom_step_threshold: float = 0.032
    zoom_cooldown_seconds: float = 0.08
    zoom_wheel_amount: int = 120

    # Safety & UX
    start_paused: bool = False
    dry_run: bool = False
    show_preview: bool = True
