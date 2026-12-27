"""AI Intent Engine: distinguishes deliberate control from casual/conversational hand motion."""

from collections import deque
from dataclasses import dataclass
import math
from typing import Deque, Optional, Sequence, Tuple

from config import GestureConfig

WRIST = 0
INDEX_MCP = 5
MIDDLE_MCP = 9
PINKY_MCP = 17


@dataclass
class IntentState:
    engaged: bool = False
    just_engaged: bool = False
    score: float = 0.0
    label: str = "SLEEPING"
    palm_facing: float = 0.0
    coherence: float = 0.0


def _z(pt) -> float:
    return float(getattr(pt, "z", 0.0))


def compute_palm_facing_score(lm: Sequence[object]) -> float:
    """Estimates how directly the palm plane faces the camera (0.0 = edge-on, 1.0 = facing).

    Uses the 3D cross product of (WRIST -> INDEX_MCP) and (WRIST -> PINKY_MCP).
    When the hand is turned sideways (common during casual conversation), the
    Z-component of the palm normal drops near zero.
    """
    w = lm[WRIST]
    i = lm[INDEX_MCP]
    p = lm[PINKY_MCP]

    v1x, v1y, v1z = i.x - w.x, i.y - w.y, _z(i) - _z(w)
    v2x, v2y, v2z = p.x - w.x, p.y - w.y, _z(p) - _z(w)

    nx = v1y * v2z - v1z * v2y
    ny = v1z * v2x - v1x * v2z
    nz = v1x * v2y - v1y * v2x

    norm = math.sqrt(nx * nx + ny * ny + nz * nz)
    if norm < 1e-6:
        return 0.5
    return min(1.0, max(0.0, abs(nz) / norm))


class IntentEngine:
    """Multi-signal behavioral intent gate to solve the Midas Touch problem.

    Combines:
      1. Palm-facing orientation (facing screen vs. edge-on conversational waving)
      2. Motion coherence (smooth deliberate path vs. chaotic back-and-forth jerk)
      3. Hand scale presence (hand intentionally presented in usable range)
      4. Temporal wake/sleep hysteresis (prevents accidental instant triggers)
    """

    def __init__(self, cfg: GestureConfig) -> None:
        self.cfg = cfg
        self._engaged = False
        self._wake_since: Optional[float] = None
        self._low_intent_since: Optional[float] = None
        self._missing_since: Optional[float] = None
        self._smoothed_score = 0.0
        self._pos_history: Deque[Tuple[float, float, float]] = deque(maxlen=10)

    def reset(self) -> None:
        self._engaged = False
        self._wake_since = None
        self._low_intent_since = None
        self._missing_since = None
        self._smoothed_score = 0.0
        self._pos_history.clear()

    def _compute_coherence(self, palm_x: float, palm_y: float, now: float) -> float:
        """Returns 1.0 for steady or smooth deliberate motion, lower for erratic talking waves."""
        self._pos_history.append((now, palm_x, palm_y))
        if len(self._pos_history) < 4:
            return 0.85

        velocities = []
        pts = list(self._pos_history)
        for k in range(1, len(pts)):
            dt = max(pts[k][0] - pts[k - 1][0], 1e-3)
            vx = (pts[k][1] - pts[k - 1][1]) / dt
            vy = (pts[k][2] - pts[k - 1][2]) / dt
            velocities.append((vx, vy))

        # Measure direction reversals & acceleration spikes (jerk proxy)
        reversals = 0
        total_accel = 0.0
        for k in range(1, len(velocities)):
            vx1, vy1 = velocities[k - 1]
            vx2, vy2 = velocities[k]
            s1 = math.hypot(vx1, vy1)
            s2 = math.hypot(vx2, vy2)
            if s1 > 0.15 and s2 > 0.15:
                dot = (vx1 * vx2 + vy1 * vy2) / (s1 * s2)
                if dot < -0.25:
                    reversals += 1
            total_accel += math.hypot(vx2 - vx1, vy2 - vy1)

        avg_accel = total_accel / max(len(velocities) - 1, 1)
        jerk_penalty = min(0.7, avg_accel / max(self.cfg.intent_max_chaotic_jerk, 0.5))
        reversal_penalty = min(0.6, reversals * 0.22)
        return max(0.0, 1.0 - max(jerk_penalty, reversal_penalty))

    def update(self, lm: Optional[Sequence[object]], now: float, keep_alive: bool = False) -> IntentState:
        if not self.cfg.intent_enabled:
            was = self._engaged
            self._engaged = lm is not None
            return IntentState(
                engaged=self._engaged,
                just_engaged=(self._engaged and not was),
                score=1.0 if lm is not None else 0.0,
                label="ENGAGED" if lm is not None else "NO HAND",
                palm_facing=1.0 if lm is not None else 0.0,
                coherence=1.0 if lm is not None else 0.0,
            )

        if lm is None:
            if self._engaged:
                if self._missing_since is None:
                    self._missing_since = now
                if (now - self._missing_since) < self.cfg.intent_dropout_grace_seconds:
                    return IntentState(
                        engaged=True,
                        just_engaged=False,
                        score=self._smoothed_score,
                        label="ENGAGED (HOLD)",
                    )
            self.reset()
            return IntentState(engaged=False, just_engaged=False, score=0.0, label="SLEEPING")

        self._missing_since = None

        w = lm[WRIST]
        m = lm[MIDDLE_MCP]
        palm_x = (w.x + m.x) * 0.5
        palm_y = (w.y + m.y) * 0.5
        palm_size = math.hypot(m.x - w.x, m.y - w.y)

        palm_facing = compute_palm_facing_score(lm)
        coherence = self._compute_coherence(palm_x, palm_y, now)
        # Hand presence score: favors hands clearly in view (not tiny distant background hands)
        presence = min(1.0, max(0.0, (palm_size - 0.04) / 0.10))

        # Weighted intent score
        raw_score = 0.45 * palm_facing + 0.35 * coherence + 0.20 * presence
        self._smoothed_score = (
            raw_score if self._smoothed_score == 0.0 else 0.70 * self._smoothed_score + 0.30 * raw_score
        )
        score = self._smoothed_score

        just_engaged = False
        if not self._engaged:
            if score >= self.cfg.intent_wake_threshold:
                if self._wake_since is None:
                    self._wake_since = now
                if (now - self._wake_since) >= self.cfg.intent_wake_hold_seconds:
                    self._engaged = True
                    just_engaged = True
                    self._low_intent_since = None
            else:
                self._wake_since = None
        else:
            if not keep_alive and score < self.cfg.intent_sleep_threshold:
                if self._low_intent_since is None:
                    self._low_intent_since = now
                if (now - self._low_intent_since) >= self.cfg.intent_sleep_grace_seconds:
                    self._engaged = False
                    self._wake_since = None
                    self._low_intent_since = None
            else:
                self._low_intent_since = None

        if self._engaged:
            label = "ENGAGED"
        elif self._wake_since is not None:
            label = "WAKING..."
        else:
            label = "SLEEPING (CASUAL)"

        return IntentState(
            engaged=self._engaged,
            just_engaged=just_engaged,
            score=score,
            label=label,
            palm_facing=palm_facing,
            coherence=coherence,
        )
