# B-Wand

**B-Wand** is an open-source, intent-aware, touchless desktop gesture controller by **MeshFrontLab**. It turns any standard webcam into a fluid, on-device controller for Windows that works even from a relaxed posture (such as lying down or resting your elbow), with zero external hardware and 100% local privacy.

## What Makes B-Wand Different (v0.3)

- **Relaxed Relative Air-Trackpad Mode (Default):** Works anywhere your hand is visible in the camera frame (no "Gorilla Arm"). Whenever your hand engages, the cursor automatically centers to the middle of your screen and glides with speed-based acceleration.
- **AI Intent Engine:** Combines 3D palm orientation, motion coherence, and wake/sleep hysteresis to ignore casual conversational hand movements (solving the "Midas Touch" problem).
- **Fluid Grab-and-Carry ("Pack & Drop"):** Close an open hand into a cup/grab to pick up and carry windows, files, or sliders; open your hand to drop.
- **Direct Point-and-Tap Mode (`M` key):** Point with your index finger and push slightly forward toward the screen to air-tap.
- **True Bimanual Left/Right Two-Hand Control:** Keeps Left and Right hands strictly separated:
  - **Two hands open, spread/pinch:** Smooth continuous zoom (`Ctrl` + wheel).
  - **Two hands swipe horizontally together:** Switch Windows virtual desktops (`Win + Ctrl + Left/Right`).
  - **Off-hand closed fist (Precision Clutch):** Drops dominant-hand cursor speed to 35% for pixel-accurate targeting.
- **Live Custom Gesture Trainer (`T` key):** Record your own custom hand poses in 1 second for `PLAY_PAUSE`, `MUTE`, `VOLUME_UP`, `VOLUME_DOWN`, `ALT_TAB`, `SCREENSHOT`, `NEXT_TAB`, and `CLOSE_TAB`.
- **Objective KPI Benchmarks:** Run `benchmark.py` and track progress across releases in [METRICS.md](METRICS.md).

## Air Whiteboard & Precision Drawing (v0.4)

Test finger-tracking precision, write neatly in mid-air, and sketch with built-in curve smoothing and geometric shape autocorrect:

```powershell
.\.venv\Scripts\python.exe whiteboard.py
```

Or double-click `run_whiteboard.bat`.

- **1 Finger (Index only):** Write / Draw with real-time One Euro stabilization and corner-preserving Chaikin curve smoothing.
- **2 Fingers (Index + Middle):** Lift pen / Hover (dwell over top toolbar buttons for 0.45s to switch colors, brush size, undo, clear, or save hands-free).
- **Open Palm (4 fingers):** Soft wide eraser.
- **Closed Fist:** Rest / Pause.
- **Auto-Shape Autocorrect (`A` key):** Automatically snaps deliberate lines, circles, ellipses, rectangles, and triangles while keeping handwritten letters crisp.
- **Pen Style (`P` key):** Switch between Index-Finger Write (`INDEX`) and Pinch-to-Draw (`PINCH`).
- **Dark Chalkboard / Light Whiteboard (`B` key)**, **Undo (`Z`)**, **Clear (`C`)**, **Save PNG (`S`)**.

## Keyboard Shortcuts (Desktop Controller)

- `Space`: Pause / Resume desktop control
- `M`: Cycle Control Mode (`TRACKPAD` -> `POINT_TAP` -> `ABSOLUTE`)
- `I`: Toggle AI Intent Gate ON / OFF
- `D`: Toggle Dry-Run mode (visual detection without moving your mouse)
- `T`: Cycle Train Mode custom action slots (`R` to record, `C` to clear, `Esc` to exit)
- `Q`: Quit safely

## Quick Start (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Run tests and the 7-metric benchmark:

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_gestures.py
.\.venv\Scripts\python.exe benchmark.py
```

## License

MIT License. Built by **MeshFrontLab**.
