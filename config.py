"""Tunable configuration for B-Wand (v0.2 Smooth Engine + Live Custom Trainer)."""

from dataclasses import dataclass


@dataclass
class GestureConfig:
    # Camera settings
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    mirror_camera: bool = True

    # Active tracking box margins (0.0 to 0.4).
    # Keeps edges comfortably reachable with natural hand motion.
    margin_x: float = 0.18
    margin_y: float = 0.16

    # One Euro Filter smoothing parameters (silky smooth when still, snappy when moving)
    filter_min_cutoff: float = 0.85
    filter_beta: float = 0.06
    filter_d_cutoff: float = 1.0
    cursor_deadzone_px: float = 2.0

    # 3D Pinch thresholds (normalized by 3D palm scale: wrist to middle MCP)
    pinch_lock_ratio: float = 0.56   # Stabilizes cursor as fingers approach pinch
    pinch_on_ratio: float = 0.44     # Triggers pinch cleanly without squeezing hard
    pinch_off_ratio: float = 0.55    # Hysteresis release threshold
    drag_hold_seconds: float = 0.28
    click_cooldown_seconds: float = 0.24

    # Right-click (thumb + middle finger 3D pinch)
    right_pinch_on_ratio: float = 0.40
    right_pinch_off_ratio: float = 0.52
    right_click_cooldown_seconds: float = 0.50

    # Open-hand horizontal swipe (fast flick triggers Right/Left arrow)
    swipe_window_seconds: float = 0.22
    swipe_min_distance: float = 0.14  # Normalized frame width
    swipe_cooldown_seconds: float = 0.60

    # Two-finger vertical scroll
    scroll_deadzone: float = 0.008
    scroll_sensitivity: float = 950.0

    # Two-hand zoom (Ctrl + scroll wheel)
    zoom_step_threshold: float = 0.022
    zoom_cooldown_seconds: float = 0.06
    zoom_wheel_amount: int = 120

    # Custom gesture trainer
    custom_record_frames: int = 30
    custom_confirm_frames: int = 6
    custom_match_threshold: float = 0.36
    custom_cooldown_seconds: float = 1.0

    # Safety & UX
    start_paused: bool = False
    dry_run: bool = False
    show_preview: bool = True
