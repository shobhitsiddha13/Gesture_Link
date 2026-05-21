# Gesture Link - AI Motion Control

Gesture Link is a production-grade Python virtual mouse that uses OpenCV, MediaPipe Hands, PyAutoGUI, and NumPy to turn webcam hand motion into smooth desktop cursor control.

## Features

- Real-time single-hand tracking with MediaPipe Hands.
- Premium cursor movement with adaptive smoothing, prediction, dead-zone filtering, and speed boost.
- Left click with thumb and index pinch.
- Right click with thumb and middle finger pinch.
- Double click gesture.
- Closed fist drag and drop.
- Two-finger vertical scrolling.
- Open palm pause mode.
- Gesture cooldown and confidence frame filtering to reduce accidental actions.
- Multi-monitor screen mapping on Windows.
- Futuristic dark HUD with neon hand box, skeleton landmarks, FPS, status, and cursor trail.
- Adjustable settings through `settings.json` and command-line flags.

## Project Structure

```text
Gesture_Link/
|-- main.py
|-- hand_tracker.py
|-- gesture_controller.py
|-- ui_overlay.py
|-- utils.py
|-- config.py
|-- requirements.txt
`-- README.md
```

## Installation

Use Python 3.10 or 3.11 for the best MediaPipe compatibility on Windows.

```powershell
cd Gesture_Link
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run

```powershell
python main.py
```

Optional runtime tuning:

```powershell
python main.py --camera 1 --sensitivity 1.25 --smoothing 0.20
python main.py --no-mirror
```

Press `Q` or `Esc` to exit.

## Gesture Guide

- Move cursor: raise and move index finger.
- Left click: pinch thumb and index finger.
- Right click: pinch thumb and middle finger.
- Double click: tight thumb and index pinch while middle finger is extended.
- Drag and drop: make a closed fist, move the hand, then release.
- Scroll: extend index and middle fingers, then move both vertically.
- Pause tracking: open palm.

## Configuration

On first launch, `settings.json` is created beside the source files. Important values:

- `cursor.sensitivity`: raises or lowers cursor reach.
- `cursor.smoothing`: lower values feel smoother, higher values feel faster.
- `cursor.prediction`: adds forward motion prediction.
- `gesture.cooldown_seconds`: prevents repeated accidental clicks.
- `gesture.confidence_frames`: requires a gesture to be stable across frames.
- `tracking.frame_reduction`: creates a camera margin for better edge control.

## Performance Tips

- Use a 720p webcam feed at 30-60 FPS.
- Keep your hand well lit and avoid strong backlight.
- Use a plain background when possible.
- If CPU usage is high, lower camera resolution in `settings.json`.
- If cursor feels shaky, reduce `cursor.smoothing` or increase `cursor.dead_zone_px`.
- If cursor feels sluggish, increase `cursor.smoothing`, `cursor.sensitivity`, or `cursor.acceleration`.
- Set `tracking.model_complexity` to `0` for the lowest latency.

## Future Improvements

- Optional Kalman filter mode.
- Per-user gesture calibration wizard.
- Tray app with profile switching.
- Custom gesture bindings.
- Two-hand shortcuts for power users.
- Voice feedback and accessibility profiles.
- Signed Windows installer.

## Notes

PyAutoGUI controls the real system cursor. Keep the open-palm pause gesture in mind while testing, and press `Q` or `Esc` in the Gesture Link window to exit.
