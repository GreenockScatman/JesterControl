JesterControl

JesterControl is a lightweight, gesture-based media controller for Windows.
It uses your webcam and MediaPipe Hands
 to recognize hand gestures and trigger system actions such as play/pause, next track, and volume control. Designed to be as unobtrusive as possible, JesterControl can run silently from the system tray with minimal CPU load.

✨ Features

Real-time hand gesture recognition via webcam

Media controls (Play/Pause, Volume Up/Down, Next/Previous)

Customizable gestures and commands via YAML files

Optional HUD video window for debugging or visualization

Lightweight “tray app” mode – runs quietly in the background

Adaptive frame rate and low-power mode for laptops

⚙️ Installation

Clone or download the repo:

git clone https://github.com/yourusername/JesterControl.git
cd JesterControl


Install dependencies:

pip install -r requirements.txt


Typical requirements include:

mediapipe
opencv-python
pynput
pystray
pillow
pyyaml


Run the app:

python jestercontrol.py

🖐️ Default Gestures
Gesture	Action
🖐️ Open palm	Play / Pause
👍 Thumb up	Volume up
👎 Thumb down	Volume down
✊ Fist	Mute toggle
✌️ Go sign	Activate listening mode (arms gestures for 6 seconds)
🤏 Pinch	Continuous volume adjustment
⬅️ / ➡️ Swipe left/right	Previous / Next track

You can customize or add gestures in gestures.yaml and actions.yaml.

🧩 Tray Mode

When launched, JesterControl creates a system tray icon.
Right-click the icon to access:

✅ Show Video – Toggle the camera HUD and gesture overlay

❌ Exit – Quit the app completely

The tray icon allows the app to run invisibly in the background while gestures remain active.

🧠 Performance Tips

The app dynamically lowers its frame rate when idle

Uses the lightweight MediaPipe model (model_complexity=0)

Set TARGET_PROC_WIDTH in jestercontrol.py to reduce camera input resolution

Disable the HUD for minimal CPU use

🧾 License

MIT License © 2025 GreenockScatman
See LICENSE for details.
