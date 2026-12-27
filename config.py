"""Tunable configuration for B-Wand v0.3 (Intent Engine, Air-Trackpad, Bimanual, Benchmarks)."""

from dataclasses import dataclass


@dataclass
class GestureConfig:
    # Camera settings
    camera_index: int = 0
    frame_width: int = 640
    frame_height: int = 480
    mirror_camera: bool = True

    # Control mode: "TRACKPAD" (relaxed relative), "POINT_TAP" (direct point + air-tap), "ABSOLUTE"
    default_mode: str = "TRACKPAD"
    center_cursor_on_engage: bool = True

    # Active tracking box margins (used in ABSOLUTE / POINT_TAP modes)
    margin_x: float = 0.16
    margin_y: float = 0.14

    # Relative Air-Trackpad sensitivity & acceleration (works anywhere in camera frame)
    trackpad_base_gain: float = 2.65
    trackpad_accel_gain: float = 1.80
    trackpad_deadzone_norm: float = 0.0032   # Eliminates webcam noise random-walk jitter
    trackpad_precision_scale: float = 0.35   # When off-hand holds precision clutch
    trackpad_max_step_norm: float = 0.18     # Reject single-frame tracking glitches

    # One Euro Filter smoothing parameters (light polish on top of palm pre-filter; crisp on 4K displays)
    filter_min_cutoff: float = 2.0
    filter_beta: float = 0.015
    filter_d_cutoff: float = 1.0
    cursor_deadzone_px: float = 1.5

    # AI Intent Engine (prevents Midas Touch during casual talking / resting)
    intent_enabled: bool = True
    intent_wake_threshold: float = 0.52
    intent_sleep_threshold: float = 0.28
    intent_wake_hold_seconds: float = 0.22
    intent_sleep_grace_seconds: float = 0.85
    intent_dropout_grace_seconds: float = 0.30
    intent_max_chaotic_jerk: float = 3.2

    # 3D Pinch thresholds (normalized by 3D palm scale)
    pinch_lock_ratio: float = 0.56
    pinch_on_ratio: float = 0.44
    pinch_off_ratio: float = 0.55
    drag_hold_seconds: float = 0.28
    click_cooldown_seconds: float = 0.24

    # Grab-and-Carry ("Pack & Drop": close open hand to grab, open to release)
    grab_enable: bool = True
    grab_hold_seconds: float = 0.16

    # Point-and-Tap Mode (forward Z-poke impulse or dwell tap)
    air_tap_z_velocity: float = -0.55  # Negative z = moving toward camera/screen
    air_tap_cooldown_seconds: float = 0.45

    # Right-click (thumb + middle finger 3D pinch)
    right_pinch_on_ratio: float = 0.40
    right_pinch_off_ratio: float = 0.52
    right_click_cooldown_seconds: float = 0.50

    # Open-hand horizontal swipe (fast intentional flick)
    swipe_window_seconds: float = 0.18
    swipe_min_distance: float = 0.19
    swipe_min_velocity: float = 1.15
    swipe_cooldown_seconds: float = 0.60

    # Two-finger vertical scroll
    scroll_deadzone: float = 0.008
    scroll_sensitivity: float = 950.0

    # Two-hand bimanual gestures
    zoom_step_threshold: float = 0.022
    zoom_cooldown_seconds: float = 0.06
    zoom_wheel_amount: int = 120
    bimanual_swipe_min_distance: float = 0.14
    bimanual_swipe_cooldown_seconds: float = 0.80

    # Custom gesture trainer
    custom_record_frames: int = 30
    custom_confirm_frames: int = 6
    custom_match_threshold: float = 0.36
    custom_cooldown_seconds: float = 1.0

    # Safety & UX
    start_paused: bool = False
    dry_run: bool = False
    show_preview: bool = True
