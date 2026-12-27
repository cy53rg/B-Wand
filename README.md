# B-Wand

**B-Wand** is an open-source, touchless desktop gesture controller by **MeshFrontLab**. It turns a standard webcam into a smooth, on-device hand-tracking controller for Windows, letting you glide the cursor, tap/click, drag, swipe images or slides, scroll, zoom, and train your own custom hand gestures.

All computer vision runs **100% locally** on your machine using MediaPipe Hand Landmarker (21 3D hand landmarks). No cloud APIs, no external hardware, and your camera feed never leaves your device.

## Core Gestures

| Gesture | Hand Pose | Desktop Action |
| :--- | :--- | :--- |
| **Move Cursor** | Move your open or pointing hand naturally inside the tracking box | Smooth palm-anchored cursor glide |
| **Tap / Click** | Quick pinch (thumb + index finger) with automatic pinch-lock | Left click |
| **Drag / Slide** | Hold pinch (0.28s+) and move your hand | Click and drag |
| **Right Click** | Quick pinch (thumb + middle finger) | Right click |
| **Swipe Next / Prev** | Quick horizontal flick with an open hand | Right / Left arrow key |
| **Scroll** | Two fingers up (index + middle), move up or down | Smooth vertical scroll |
| **Zoom In / Reduce** | Two hands in frame, spread apart or bring together | `Ctrl` + scroll wheel zoom |
| **Rest / Freeze** | Closed fist | Freezes cursor and releases drag |

## Live Custom Gesture Trainer

B-Wand includes a built-in, zero-latency custom gesture trainer:
1. Press `T` in the preview window to enter **Train Mode** (press `T` again to cycle target actions such as `PLAY_PAUSE`, `MUTE`, `VOLUME_UP`, `VOLUME_DOWN`, `ALT_TAB`, `SCREENSHOT`, `NEXT_TAB`, or `CLOSE_TAB`).
2. Hold your custom hand pose and press `R` to capture ~30 samples (~1 second).
3. Your personal gesture profile saves to `models/custom_gestures.json` and activates immediately.

## Keyboard Shortcuts

- `Space`: Pause / Resume desktop control
- `D`: Toggle Dry-Run mode (visual detection without moving your mouse)
- `T`: Cycle Train Mode target action (press `Esc` or cycle to `OFF` to exit)
- `R`: Record samples for the selected custom gesture (in Train Mode)
- `C`: Clear samples for the selected custom gesture (in Train Mode)
- `Q`: Quit safely

## Quick Start (Windows)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

Or double-click `run.bat`. To test gestures without moving your mouse:

```powershell
.\.venv\Scripts\python.exe main.py --dry-run
```

## License

MIT License. Built by **MeshFrontLab**.
