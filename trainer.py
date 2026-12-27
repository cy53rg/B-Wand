"""Live local custom gesture trainer using normalized 3D hand landmark vectors."""

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from gestures import MIDDLE_MCP, WRIST

CUSTOM_ACTION_SLOTS = (
    "PLAY_PAUSE",
    "MUTE",
    "VOLUME_UP",
    "VOLUME_DOWN",
    "ALT_TAB",
    "SCREENSHOT",
    "NEXT_TAB",
    "CLOSE_TAB",
)


def extract_landmark_features(hand_landmarks: Sequence[object]) -> np.ndarray:
    """Converts 21 3D landmarks into a translation- and scale-invariant 63-D vector."""
    wrist = hand_landmarks[WRIST]
    mid_mcp = hand_landmarks[MIDDLE_MCP]

    wx, wy, wz = float(wrist.x), float(wrist.y), float(getattr(wrist, "z", 0.0))
    mx, my, mz = float(mid_mcp.x), float(mid_mcp.y), float(getattr(mid_mcp, "z", 0.0))
    scale = max(math.sqrt((mx - wx) ** 2 + (my - wy) ** 2 + (mz - wz) ** 2), 1e-4)

    feats = np.empty(63, dtype=np.float32)
    for idx, pt in enumerate(hand_landmarks):
        base = idx * 3
        feats[base] = (float(pt.x) - wx) / scale
        feats[base + 1] = (float(pt.y) - wy) / scale
        feats[base + 2] = (float(getattr(pt, "z", 0.0)) - wz) / scale
    return feats


class CustomGestureTrainer:
    """Zero-latency k-NN custom gesture recognizer persisted in JSON."""

    def __init__(
        self,
        storage_path: Path,
        match_threshold: float = 0.36,
        confirm_frames: int = 6,
        cooldown_seconds: float = 1.0,
    ) -> None:
        self.storage_path = storage_path
        self.match_threshold = match_threshold
        self.confirm_frames = confirm_frames
        self.cooldown_seconds = cooldown_seconds

        self.samples: Dict[str, List[List[float]]] = {}
        self._matrix: Optional[np.ndarray] = None
        self._labels: List[str] = []

        self._candidate_label: Optional[str] = None
        self._candidate_count: int = 0
        self._last_trigger_time: float = 0.0

        self.load()

    def load(self) -> None:
        if not self.storage_path.exists():
            self.samples = {}
            self._rebuild_index()
            return
        try:
            data = json.loads(self.storage_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.samples = {
                    str(k): [list(map(float, row)) for row in v if len(row) == 63]
                    for k, v in data.items()
                    if isinstance(v, list)
                }
        except Exception:
            self.samples = {}
        self._rebuild_index()

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        self.storage_path.write_text(json.dumps(self.samples, indent=2), encoding="utf-8")

    def _rebuild_index(self) -> None:
        rows: List[List[float]] = []
        labels: List[str] = []
        for label, vecs in self.samples.items():
            for vec in vecs:
                rows.append(vec)
                labels.append(label)
        if rows:
            self._matrix = np.asarray(rows, dtype=np.float32)
            self._labels = labels
        else:
            self._matrix = None
            self._labels = []

    def add_sample(self, label: str, hand_landmarks: Sequence[object]) -> int:
        vec = extract_landmark_features(hand_landmarks).tolist()
        self.samples.setdefault(label, []).append(vec)
        self._rebuild_index()
        return len(self.samples[label])

    def clear_label(self, label: str) -> None:
        if label in self.samples:
            del self.samples[label]
            self._rebuild_index()
            self.save()

    def sample_count(self, label: str) -> int:
        return len(self.samples.get(label, ()))

    def has_trained_gestures(self) -> bool:
        return self._matrix is not None and len(self._labels) > 0

    def predict(self, hand_landmarks: Sequence[object]) -> Tuple[Optional[str], float]:
        """Returns (best_label, mean_rms_distance) or (None, inf) if no match."""
        if self._matrix is None or not self._labels:
            return (None, float("inf"))

        vec = extract_landmark_features(hand_landmarks)
        # Per-landmark RMS distance across 21 landmarks (scale-invariant)
        diffs = self._matrix - vec
        dists = np.sqrt(np.mean(diffs * diffs, axis=1))

        k = min(5, len(dists))
        top_idx = np.argpartition(dists, k - 1)[:k]
        top_dists = dists[top_idx]

        scores: Dict[str, float] = {}
        for idx, d in zip(top_idx, top_dists):
            if d <= self.match_threshold:
                lbl = self._labels[int(idx)]
                scores[lbl] = scores.get(lbl, 0.0) + 1.0 / (float(d) + 1e-4)

        if not scores:
            return (None, float(np.min(top_dists)))

        best_label = max(scores.items(), key=lambda kv: kv[1])[0]
        best_dist = float(np.min([d for i, d in zip(top_idx, top_dists) if self._labels[int(i)] == best_label]))
        return (best_label, best_dist)

    def detect_triggered(self, hand_landmarks: Sequence[object], now: float) -> Optional[str]:
        """Requires steady multi-frame pose hold + cooldown before firing a custom action."""
        if not self.has_trained_gestures():
            return None

        label, _ = self.predict(hand_landmarks)
        if label is None:
            self._candidate_label = None
            self._candidate_count = 0
            return None

        if label == self._candidate_label:
            self._candidate_count += 1
        else:
            self._candidate_label = label
            self._candidate_count = 1

        if (
            self._candidate_count >= self.confirm_frames
            and (now - self._last_trigger_time) >= self.cooldown_seconds
        ):
            self._last_trigger_time = now
            self._candidate_count = 0
            return label

        return None
