"""Adaptive One Euro Filter for smooth, low-latency cursor movement."""

import math
from typing import Optional


class _LowPassFilter:
    def __init__(self, alpha: float) -> None:
        self._y: Optional[float] = None
        self._alpha = alpha

    def set_alpha(self, alpha: float) -> None:
        self._alpha = max(0.0, min(1.0, alpha))

    def filter(self, value: float) -> float:
        if self._y is None:
            self._y = value
        else:
            self._y = self._alpha * value + (1.0 - self._alpha) * self._y
        return self._y

    def reset(self) -> None:
        self._y = None


class OneEuroFilter:
    """Reduces hand-tracking jitter when steady while staying snappy on fast moves."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_filter = _LowPassFilter(1.0)
        self._dx_filter = _LowPassFilter(1.0)
        self._last_time: Optional[float] = None
        self._last_value: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / max(dt, 1e-6))

    def filter(self, value: float, timestamp: float) -> float:
        if self._last_time is None or self._last_value is None:
            self._last_time = timestamp
            self._last_value = value
            return self._x_filter.filter(value)

        dt = max(timestamp - self._last_time, 1e-4)
        self._last_time = timestamp

        dx = (value - self._last_value) / dt
        self._last_value = value

        self._dx_filter.set_alpha(self._alpha(self.d_cutoff, dt))
        edx = self._dx_filter.filter(dx)

        cutoff = self.min_cutoff + self.beta * abs(edx)
        self._x_filter.set_alpha(self._alpha(cutoff, dt))
        return self._x_filter.filter(value)

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_time = None
        self._last_value = None


class CursorSmoother:
    """2D cursor smoother using independent X and Y One Euro Filters."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.04, d_cutoff: float = 1.0) -> None:
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def update(self, x: float, y: float, timestamp: float) -> tuple[float, float]:
        return self._fx.filter(x, timestamp), self._fy.filter(y, timestamp)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
