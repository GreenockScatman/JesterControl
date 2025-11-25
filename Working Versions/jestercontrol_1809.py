# gesture_ctl_windows_pynput.py
# Windows-only: webcam hand gestures -> media/volume controls via pynput
# Requires: opencv-python, mediapipe, numpy, pynput
# Optional (better mute): pycaw, comtypes

import time
import cv2
import numpy as np
import mediapipe as mp
from pynput.keyboard import Key, Controller

keyboard = Controller()

# =========================
# System actions (pynput)
# =========================

def _tap_key(k):
    try:
        keyboard.press(k)
        keyboard.release(k)
    except Exception:
        pass

def play_pause():
    _tap_key(Key.media_play_pause)

def next_track():
    _tap_key(Key.media_next)

def prev_track():
    _tap_key(Key.media_previous)

def vol_up(step_percent=5):
    # Send multiple taps to approximate step size
    taps = max(1, step_percent // 2)
    for _ in range(taps):
        _tap_key(Key.media_volume_up)

def vol_down(step_percent=5):
    taps = max(1, step_percent // 2)
    for _ in range(taps):
        _tap_key(Key.media_volume_down)

def mute():
    # Prefer pycaw toggle (more reliable), else pynput media_mute if available
    try:
        from ctypes import POINTER, cast
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        devices = AudioUtilities.GetSpeakers()
        interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        endpoint = cast(interface, POINTER(IAudioEndpointVolume))
        is_muted = endpoint.GetMute()
        endpoint.SetMute(0 if is_muted else 1, None)
        return
    except Exception:
        pass
    # Fallback to media mute key if pynput exposes it
    if hasattr(Key, "media_volume_mute"):
        _tap_key(Key.media_volume_mute)

# =========================
# Gesture detection
# =========================

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_draw = mp.solutions.drawing_utils

def is_open_palm(pts):
    # Finger tips above PIP joints (y smaller) for index..pinky
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    return all(pts[t][1] < pts[p][1] for t, p in zip(tips, pips))

def is_fist(pts):
    # 1) fingertips below PIP joints (curled)
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    curled = all(pts[t][1] > pts[p][1] for t, p in zip(tips, pips))
    if not curled:
        return False
    # 2) thumb folded near palm center
    palm_c = np.mean(np.array([pts[i] for i in [0,1,5,9,13,17]]), axis=0)
    thumb_tip = np.array(pts[4])
    hand_w = np.linalg.norm(np.array(pts[5]) - np.array(pts[17])) + 1e-6
    return np.linalg.norm(thumb_tip - palm_c) < 0.5 * hand_w

def thumb_up(pts):
    wrist_y = pts[0][1]
    thumb_tip = pts[4]
    palm_cx = np.mean([pts[i][0] for i in [0,1,5,9,13,17]])
    lateral = abs(thumb_tip[0] - palm_cx) > 0.06
    return (thumb_tip[1] < wrist_y) and lateral

def thumb_down(pts):
    wrist_y = pts[0][1]
    thumb_tip = pts[4]
    palm_cx = np.mean([pts[i][0] for i in [0,1,5,9,13,17]])
    lateral = abs(thumb_tip[0] - palm_cx) > 0.06
    return (thumb_tip[1] > wrist_y) and lateral

def is_pinch(pts, thresh=0.25):
    # distance between index tip (8) and thumb tip (4) normalized by hand width
    d = np.linalg.norm(np.array(pts[8]) - np.array(pts[4]))
    hand_w = np.linalg.norm(np.array(pts[5]) - np.array(pts[17])) + 1e-6
    return (d / hand_w) < thresh  # typical pinch < 0.2–0.3

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam.")
        return

    cooldown_until = 0.0
    stable_label = None
    stable_count = 0
    REQ_CONSEC = 4     # frames required before firing a discrete action
    COOLDOWN = 0.6     # seconds between discrete triggers

    # Continuous pinch control
    pinch_active = False
    last_pinch_y = None
    PINCH_DEADZONE = 0.015
    CONT_VOL_STEP = 1

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Optional downscale for speed
        h0, w0 = frame.shape[:2]
        if max(h0, w0) > 960:
            scale = 960 / max(h0, w0)
            frame = cv2.resize(frame, (int(w0 * scale), int(h0 * scale)))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)

        label = None
        if res.multi_hand_landmarks:
            lh = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lh, mp_hands.HAND_CONNECTIONS)
            pts = [(lm.x, lm.y) for lm in lh.landmark]

            # Continuous pinch (volume scrub)
            if is_pinch(pts):
                label = "pinch"
                cy = pts[8][1]
                if not pinch_active:
                    pinch_active = True
                    last_pinch_y = cy
                else:
                    dy = (last_pinch_y - cy)
                    if abs(dy) > PINCH_DEADZONE:
                        steps = int(abs(dy) / PINCH_DEADZONE)
                        for _ in range(steps):
                            vol_up(CONT_VOL_STEP) if dy > 0 else vol_down(CONT_VOL_STEP)
                        last_pinch_y = cy
            else:
                # Not pinching → discrete gestures
                pinch_active = False
                last_pinch_y = None
                if is_open_palm(pts):      label = "palm"
                elif is_fist(pts):         label = "fist"
                elif thumb_up(pts):        label = "thumb_up"
                elif thumb_down(pts):      label = "thumb_down"

        # Debounce discrete actions: require N consecutive frames
        now = time.time()
        if label == stable_label and label is not None and label != "pinch":
            stable_count += 1
        else:
            stable_label = label if label != "pinch" else None
            stable_count = 1 if stable_label else 0

        if stable_label and stable_label != "pinch" and stable_count >= REQ_CONSEC and now >= cooldown_until:
            if stable_label == "palm":         play_pause()
            elif stable_label == "fist":       mute()
            elif stable_label == "thumb_up":   vol_up(5)
            elif stable_label == "thumb_down": vol_down(5)
            cooldown_until = now + COOLDOWN
            stable_count = 0

        # HUD
        hud = f"label={label or ''}  stable={stable_label or ''}:{stable_count}"
        cv2.putText(frame, hud, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.imshow("Gesture Control (q quits)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
