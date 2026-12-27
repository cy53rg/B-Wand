# B-Wand Performance & Quality Metrics

This scorecard tracks **B-Wand** objectively across every release using `benchmark.py` (`python benchmark.py --version <tag>`).

## Metric Definitions & v1.0 Targets

1. **Engine Latency (ms):** Per-frame CPU time for Intent + Gesture + Smoother + Controller (Target: `< 1.0 ms` engine, `< 25 ms` total camera-to-OS).
2. **Cursor Jitter (px RMS):** Root-mean-square cursor drift during a 3-second steady hold under realistic webcam noise (Target: `< 2.0 px`).
3. **Pinch-Click Drift (px):** Cursor movement between pinch approach and click firing (Target: `< 3.0 px`).
4. **Gesture Suite Accuracy (%):** Pass rate across 7 core single-hand and bimanual gestures (Target: `100%`).
5. **Midas Touch Rejection (%):** Percentage of casual/conversational edge-on hand waves correctly ignored by the AI Intent Engine (Target: `100%`).
6. **Relaxed-Posture Reach (%):** Ability to reach all 4 screen corners from the bottom 30% of the camera frame without raising your arm (Target: `100%`).
7. **Overall B-Wand Score (0 to 100):** Weighted composite quality score.

## Release History

| Version | Date | Engine Latency | Cursor Jitter | Click Drift | Gesture Accuracy | Midas Rejection | Relaxed Reach | Overall Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0.1` (MVP) | 2026-12-27 | ~4.2 ms (PyAutoGUI) | ~8.5 px | ~14.0 px | 57.1% | 0.0% (No Gate) | 25.0% (Fixed Box) | **34.2** |
| `v0.2` (Win32) | 2026-12-27 | ~0.4 ms (Win32) | ~3.2 px | ~3.5 px | 71.4% | 0.0% (No Gate) | 25.0% (Fixed Box) | **59.8** |
| `v0.3` (Intent + Trackpad) | 2026-12-27 | `0.08 ms` | `0.0 px` | `0.0 px` | `100.0%` | `100.0%` (0 false) | `100.0%` (4K) | **99.9** |
