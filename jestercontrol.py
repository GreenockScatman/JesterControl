# gesture_app.py
# Config-driven gesture engine (static + continuous + dynamic) for Windows
# Uses: MediaPipe (hand landmarks), OpenCV (preview), YAML configs, pynput (media keys)
# Optional: pycaw for reliable system mute toggle
#
# Place gestures.yaml and actions.yaml next to this file.
#
# Controls:
#  - Close window or press 'q' to exit.

import os, time, math, collections
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple, Deque, Optional

import cv2
import numpy as np
import yaml
import mediapipe as mp
from pynput.keyboard import Key, Controller as KeyController

# -------------------------
# Actions backend (Windows)
# -------------------------
KEYBOARD = KeyController()

def _tap_key(k, taps=1):
    for _ in range(max(1, int(taps))):
        try:
            KEYBOARD.press(k); KEYBOARD.release(k)
        except Exception:
            pass

def action_media_play_pause(params=None): _tap_key(Key.media_play_pause)
def action_media_next(params=None):       _tap_key(Key.media_next)
def action_media_previous(params=None):   _tap_key(Key.media_previous)

def action_volume_up(params=None):
    step = int((params or {}).get("step", 5))
    # each tap is a small OS increment; repeat to approximate % steps
    taps = max(1, step // 2)
    _tap_key(Key.media_volume_up, taps=taps)

def action_volume_down(params=None):
    step = int((params or {}).get("step", 5))
    taps = max(1, step // 2)
    _tap_key(Key.media_volume_down, taps=taps)

def action_system_mute_toggle(params=None):
    # Prefer pycaw endpoint mute toggle (more reliable), else media mute key if available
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
    # fallback
    if hasattr(Key, "media_volume_mute"):
        _tap_key(Key.media_volume_mute)

# Continuous volume “step” used by pinch
def action_continuous_volume(params=None, direction=0):
    # direction: +1 = up, -1 = down
    step = int((params or {}).get("step", 1))
    if direction > 0: action_volume_up({"step": step})
    elif direction < 0: action_volume_down({"step": step})

def _resolve_num(val, feats: Dict[str, Any]) -> float:
    """
    Resolve a predicate operand:
      - numbers -> float(val)
      - strings that are feature names -> float(feats[name])
      - simple expressions like "0.5 * hand_width" -> eval with feats in scope
    Returns NaN if it can't be resolved; comparisons will then safely return False.
    """
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        # direct feature reference
        if val in feats and isinstance(feats[val], (int, float, bool)):
            return float(feats[val])
        # very small expression support with features (no builtins)
        try:
            import math as _math
            scope = {k: float(v) for k, v in feats.items() if isinstance(v, (int, float, bool))}
            scope.update({"pi": _math.pi, "abs": abs, "min": min, "max": max})
            return float(eval(val, {"__builtins__": {}}, scope))
        except Exception:
            return float("nan")
    return float("nan")

ACTIONS = {
    "media_play_pause": action_media_play_pause,
    "media_next": action_media_next,
    "media_previous": action_media_previous,
    "volume_up": action_volume_up,
    "volume_down": action_volume_down,
    "system_mute_toggle": action_system_mute_toggle,
    "continuous_volume": action_continuous_volume,  # special handling (direction passed separately)
}

# -------------------------
# Config loading
# -------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
GESTURES_PATH = os.path.join(HERE, "gestures.yaml")
ACTIONS_PATH  = os.path.join(HERE, "actions.yaml")

with open(GESTURES_PATH, "r", encoding="utf-8") as f:
    GCONF = yaml.safe_load(f)
with open(ACTIONS_PATH, "r", encoding="utf-8") as f:
    ACONF = yaml.safe_load(f)

# Pinch thresholds for HUD
PINCH_ENTER_T = None
PINCH_EXIT_T  = None
for g in GCONF.get("gestures", []):
    if g.get("name") == "pinch":
        ent = (g.get("thresholds", {}) or {}).get("enter", {})
        ext = (g.get("thresholds", {}) or {}).get("exit", {})
        PINCH_ENTER_T = ent.get("pinch_ratio", None)
        PINCH_EXIT_T  = ext.get("pinch_ratio", None)
        break

GLOBAL = GCONF.get("global", {})
BINDINGS = ACONF.get("bindings", {})
BACKEND = (ACONF.get("global", {}) or {}).get("backend", "pynput")
CONT_REPEAT_HZ = ((ACONF.get("global", {}) or {}).get("continuous", {}) or {}).get("default_repeat_rate_hz", 20)
CONT_ALLOW_COOLDOWN = ((ACONF.get("global", {}) or {}).get("continuous", {}) or {}).get("allow_while_cooldown", True)

FPS_HINT = GLOBAL.get("fps_hint", 30)
DEFAULT_CONSEC = GLOBAL.get("default_consecutive_frames", 4)
DEFAULT_COOLDOWN_MS = GLOBAL.get("default_cooldown_ms", 600)
EMA_ALPHA = (GLOBAL.get("smoothing", {}) or {}).get("landmarks_ema_alpha", 0.5)
USE_HAND_FRAME = (GLOBAL.get("normalization", {}) or {}).get("use_hand_frame", True)

EXCL_TIE = GLOBAL.get("exclusivity", {}).get("tie_breaker", "highest_priority_then_latest")

ACTIVATION = (GLOBAL.get("activation", {}) or {})
ACTIVATION_REQUIRED = bool(ACTIVATION.get("required", False))
ACTIVATION_WINDOW_MS = int(ACTIVATION.get("listening_window_ms", 5000))
ACTIVATION_GESTURES = set(ACTIVATION.get("gestures", []))
SHOW_LISTENING = bool(ACTIVATION.get("overlay_status", True))

# global state
ARMED_UNTIL = 0.0

# -------------------------
# Helpers & math utils
# -------------------------


def np_norm(a: np.ndarray) -> float:
    return float(np.linalg.norm(a))

def hand_width(pts: np.ndarray) -> float:
    # pts: (21,2) normalized coords
    return np_norm(pts[5] - pts[17]) + 1e-9

def palm_center(pts: np.ndarray) -> np.ndarray:
    idx = [0,1,5,9,13,17]
    return np.mean(pts[idx, :], axis=0)

def rotate_to_hand_frame(pts: np.ndarray) -> Tuple[np.ndarray, float]:
    # Rotate so vector 5->17 is horizontal (positive x)
    v = pts[17] - pts[5]
    ang = math.atan2(v[1], v[0])
    R = np.array([[ math.cos(-ang), -math.sin(-ang)],
                  [ math.sin(-ang),  math.cos(-ang)]], dtype=np.float32)
    pc = palm_center(pts)
    centered = pts - pc
    rot = centered @ R.T
    # shift back so origin roughly at palm center again
    rot += pc
    return rot, -ang

def signed_angle(u: np.ndarray, v: np.ndarray) -> float:
    # angle from u to v, signed by cross product z
    ux, uy = u
    vx, vy = v
    dot = ux*vx + uy*vy
    det = ux*vy - uy*vx
    return math.atan2(det, dot)

# ---------- HUD helpers ----------
def _bool_sym(val) -> str:
    if val is None: return "?"
    try:
        return "YES" if bool(val) else "NO"
    except Exception:
        return "?"

def draw_hud_lines(frame, lines, x=10, y=20, line_h=18):
    for i, txt in enumerate(lines):
        yy = y + i*line_h
        cv2.putText(frame, txt, (x, yy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,255,255), 1, cv2.LINE_AA)

def _activation_ok(name: str, now: float) -> bool:
    # Allow activation gestures to run anytime; gate all others.
    if not ACTIVATION_REQUIRED:
        return True
    if name in ACTIVATION_GESTURES:
        return True
    return now <= ARMED_UNTIL

# -------------------------
# MediaPipe setup
# -------------------------
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7,
)
mp_draw = mp.solutions.drawing_utils

# -------------------------
# Engine state
# -------------------------
@dataclass
class GestureState:
    stable_count: int = 0
    last_fired: float = 0.0
    active: bool = False
    cont_last_time: float = 0.0
    cont_anchor_last: Optional[float] = None  # scalar along selected axis for continuous
    label_cache: Optional[bool] = None

# track per-gesture states
GESTURE_STATES: Dict[str, GestureState] = {}

# per-anchor trajectories (timestamp, x, y) deques
ANCHOR_TRAILS: Dict[str, Deque[Tuple[float,float,float]]] = {
    "index_tip": collections.deque(maxlen=512),
    "thumb_tip": collections.deque(maxlen=512),
    "palm_center": collections.deque(maxlen=512),
    "pinch_midpoint": collections.deque(maxlen=512),
}

# history of per-frame booleans (for gates like open_palm fraction)
BOOL_HISTORY: Deque[Dict[str, bool]] = collections.deque(maxlen=256)
TIME_HISTORY: Deque[float] = collections.deque(maxlen=256)

# Determine pinch threshold from gestures.yaml (if present)
PINCH_LT = 0.24
for g in GCONF.get("gestures", []):
    if g.get("name") == "pinch":
        for p in g.get("predicates", []):
            if isinstance(p, dict) and "lt" in p and isinstance(p["lt"], list):
                feat, val = p["lt"][0], p["lt"][1]
                if feat == "pinch_ratio":
                    try:
                        PINCH_LT = float(val)
                    except Exception:
                        pass

# -------------------------
# Feature computation
# -------------------------
def compute_frame_features(pts_raw: np.ndarray) -> Dict[str, Any]:
    """
    pts_raw: (21,2) normalized image coords in [0,1]
    returns per-frame features (non-windowed)
    """
    feats: Dict[str, Any] = {}
    w = hand_width(pts_raw)
    pc = palm_center(pts_raw)

    # Rotate to hand frame if requested
    if USE_HAND_FRAME:
        pts, ang = rotate_to_hand_frame(pts_raw.copy())
    else:
        pts, ang = pts_raw, 0.0

    # Index mapping
    def tip(i): return pts[i]
    def pip(i): return pts[i-2]  # 8->6, 12->10, 16->14, 20->18

    # Extended/curled (y smaller = higher)
    def _rad(p):  # radial distance from palm center (normalized by hand width)
        return np.linalg.norm(p - pc) / (w + 1e-9)

    # Index finger
    r_i_tip = _rad(pts_raw[8]);  r_i_pip = _rad(pts_raw[6]);  r_i_mcp = _rad(pts_raw[5])
    # Middle finger
    r_m_tip = _rad(pts_raw[12]); r_m_pip = _rad(pts_raw[10]); r_m_mcp = _rad(pts_raw[9])
    # Ring finger
    r_r_tip = _rad(pts_raw[16]); r_r_pip = _rad(pts_raw[14]); r_r_mcp = _rad(pts_raw[13])
    # Pinky
    r_p_tip = _rad(pts_raw[20]); r_p_pip = _rad(pts_raw[18]); r_p_mcp = _rad(pts_raw[17])

    # Margins (tune if needed). Using hand-width-normalized units.
    EXT_MARGIN = 0.08   # tip must be at least this much farther than PIP/MCP to count as extended
    CUR_MARGIN = 0.02   # tip at least this much closer → curled

    def _extended(r_tip, r_pip, r_mcp):
        return (r_tip > r_pip + EXT_MARGIN) and (r_tip > r_mcp + EXT_MARGIN)

    def _curled(r_tip, r_pip, r_mcp):
        return (r_tip < r_pip - CUR_MARGIN) or (r_tip < r_mcp - CUR_MARGIN)

    feats["finger_extended.index"] = _extended(r_i_tip, r_i_pip, r_i_mcp)
    feats["finger_extended.middle"] = _extended(r_m_tip, r_m_pip, r_m_mcp)
    feats["finger_extended.ring"] = _extended(r_r_tip, r_r_pip, r_r_mcp)
    feats["finger_extended.pinky"] = _extended(r_p_tip, r_p_pip, r_p_mcp)

    feats["finger_curled.index"] = _curled(r_i_tip, r_i_pip, r_i_mcp)
    feats["finger_curled.middle"] = _curled(r_m_tip, r_m_pip, r_m_mcp)
    feats["finger_curled.ring"] = _curled(r_r_tip, r_r_pip, r_r_mcp)
    feats["finger_curled.pinky"] = _curled(r_p_tip, r_p_pip, r_p_mcp)

    # Thumb vs palm center
    thumb_tip_raw = pts_raw[4]
    feats["thumb_to_palmcenter_hand"] = np_norm(thumb_tip_raw - pc) / w
    feats["thumb_lateral_hand"] = abs(thumb_tip_raw[0] - pc[0]) / w

    # Wrist & thumb tip Y in hand frame (for up/down checks)
    feats["wrist.y_handframe"] = pts[0][1]
    thumb_tip_hf = pts[4]
    feats["thumb_tip.y_handframe"] = thumb_tip_hf[1]

    # Pinch ratio (distance between index & thumb tips)
    pinch_d = np_norm(pts_raw[8] - pts_raw[4])
    feats["pinch_ratio"] = pinch_d / w
    feats["pinch_active"] = bool(feats["pinch_ratio"] < PINCH_LT)

    # Anchors (for trails)
    anchors = {
        "index_tip": pts_raw[8],
        "thumb_tip": pts_raw[4],
        "palm_center": pc,
        "pinch_midpoint": (pts_raw[8] + pts_raw[4]) / 2.0,
    }

    return feats, anchors, w, pts, pc

def update_trails(now: float, anchors: Dict[str, np.ndarray]):
    for name, xy in anchors.items():
        trail = ANCHOR_TRAILS.get(name)
        if trail is not None:
            trail.append((now, float(xy[0]), float(xy[1])))

def slice_trail(trail: Deque[Tuple[float,float,float]], window_ms: int, now: float):
    tmin = now - window_ms / 1000.0
    pts = [(t,x,y) for (t,x,y) in trail if t >= tmin]
    return pts

def window_features(anchor_name: str, window_ms: int, now: float, w: float) -> Dict[str, float]:
    trail = ANCHOR_TRAILS[anchor_name]
    pts = slice_trail(trail, window_ms, now)
    if len(pts) < 2:
        return {}
    xs = np.array([p[1] for p in pts], dtype=np.float32)
    ys = np.array([p[2] for p in pts], dtype=np.float32)
    # displacement
    dx = float(xs[-1] - xs[0])
    dy = float(ys[-1] - ys[0])
    d = math.hypot(dx, dy)
    # path length
    path = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))
    straightness = (d / (path + 1e-9)) if path > 0 else 0.0
    horizontal_ratio = (abs(dx) / (d + 1e-9)) if d > 0 else 0.0
    dx_sign = 0
    if abs(dx) > 1e-6:
        dx_sign = 1 if dx > 0 else -1
    bbox_w = float(xs.max() - xs.min())
    # wag metrics (lateral oscillation): use lateral axis as x in hand frame approximation
    zero_cross = 0
    lateral = xs - xs.mean()
    for i in range(1, len(lateral)):
        if lateral[i-1] == 0: continue
        if (lateral[i-1] > 0 and lateral[i] < 0) or (lateral[i-1] < 0 and lateral[i] > 0):
            zero_cross += 1
    wag_amp = float(lateral.max() - lateral.min())
    vert_drift = abs(dy)
    # circle metrics
    # center: trajectory centroid
    cx, cy = float(xs.mean()), float(ys.mean())
    ang_acc = 0.0
    for i in range(len(xs)-1):
        u = np.array([xs[i] - cx, ys[i] - cy], dtype=np.float32)
        v = np.array([xs[i+1] - cx, ys[i+1] - cy], dtype=np.float32)
        if np_norm(u) < 1e-6 or np_norm(v) < 1e-6: continue
        ang_acc += signed_angle(u, v)
    radii = np.hypot(xs - cx, ys - cy)
    radius_mean = float(np.mean(radii))
    radius_std = float(np.std(radii))

    return {
        "displacement_hand": d / (w + 1e-9),
        "displacement_x_hand": abs(dx) / (w + 1e-9),
        "straightness": straightness,
        "horizontal_ratio": horizontal_ratio,
        "dx_sign": dx_sign,
        "bbox_width_hand": bbox_w / (w + 1e-9),
        "zero_crossings_lateral": zero_cross,
        "wag_amplitude_hand": wag_amp / (w + 1e-9),
        "vertical_drift_hand": vert_drift / (w + 1e-9),
        "angle_accum_rad": ang_acc,
        "radius_mean_hand": radius_mean / (w + 1e-9),
        "radius_std_hand": radius_std / (w + 1e-9),
    }

# -------------------------
# Predicate evaluation
# -------------------------
def eval_simple_pred(pred: Dict[str, Any], feats: Dict[str, Any]) -> bool:
    """
    Supports: lt/lte/gt/gte/between/true/false_if/all_true/any_true
    Now resolves right-hand operands that can be either numbers OR feature names OR simple expressions.
    """
    if "lt" in pred:
        f, v = pred["lt"][0], pred["lt"][1]
        x = _resolve_num(feats.get(f, float("nan")), feats)
        y = _resolve_num(v, feats)
        return (not (np.isnan(x) or np.isnan(y))) and (x < y)

    if "lte" in pred:
        f, v = pred["lte"][0], pred["lte"][1]
        x = _resolve_num(feats.get(f, float("nan")), feats)
        y = _resolve_num(v, feats)
        return (not (np.isnan(x) or np.isnan(y))) and (x <= y)

    if "gt" in pred:
        f, v = pred["gt"][0], pred["gt"][1]
        x = _resolve_num(feats.get(f, float("nan")), feats)
        y = _resolve_num(v, feats)
        return (not (np.isnan(x) or np.isnan(y))) and (x > y)

    if "gte" in pred:
        f, v = pred["gte"][0], pred["gte"][1]
        x = _resolve_num(feats.get(f, float("nan")), feats)
        y = _resolve_num(v, feats)
        return (not (np.isnan(x) or np.isnan(y))) and (x >= y)

    if "between" in pred:
        f, lo, hi = pred["between"][0], pred["between"][1], pred["between"][2]
        x  = _resolve_num(feats.get(f, float("nan")), feats)
        lo = _resolve_num(lo, feats)
        hi = _resolve_num(hi, feats)
        return (not (np.isnan(x) or np.isnan(lo) or np.isnan(hi))) and (lo <= x <= hi)

    if "true" in pred:
        name = pred["true"]
        return bool(feats.get(name, False))

    if "false_if" in pred:
        name = pred["false_if"]
        return not bool(feats.get(name, False))

    if "all_true" in pred:
        return all(bool(feats.get(n, False)) for n in pred["all_true"])

    if "any_true" in pred:
        return any(bool(feats.get(n, False)) for n in pred["any_true"])

    # Unknown predicate → default False
    return False

def eval_shape_gate(gate: Dict[str, Any], frame_bools: Deque[Dict[str,bool]], window_ms: int, now: float) -> bool:
    if not gate: return True
    frac_req = float(gate.get("fraction_required", 0.7))
    preds = gate.get("predicates", [])
    tmin = now - window_ms / 1000.0
    # indices matching time window
    count = 0; ok = 0
    for i in range(len(TIME_HISTORY)):
        t = TIME_HISTORY[i]
        if t < tmin: continue
        count += 1
        feats_bool = frame_bools[i]
        # Evaluate all preds on this frame's boolean features
        good = True
        for p in preds:
            # only boolean predicates used in gate
            if "all_true" in p:
                if not all(bool(feats_bool.get(n, False)) for n in p["all_true"]):
                    good = False; break
            elif "true" in p:
                if not bool(feats_bool.get(p["true"], False)):
                    good = False; break
            else:
                # other numeric types not supported in gate for simplicity
                pass
        if good: ok += 1
    if count == 0: return False
    return (ok / count) >= frac_req

# -------------------------
# Cooldown & exclusivity
# -------------------------
def can_fire(name: str, now: float, cooldown_ms: int) -> bool:
    st = GESTURE_STATES.setdefault(name, GestureState())
    return (now - st.last_fired) * 1000.0 >= cooldown_ms

def mark_fired(name: str, now: float):
    st = GESTURE_STATES.setdefault(name, GestureState())
    st.last_fired = now

# -------------------------
# Dispatch actions
# -------------------------
def run_action_for_gesture(name: str, gesture_conf: Dict[str,Any], direction_for_cont=0):
    binding = BINDINGS.get(name)
    if not binding: return
    action_name = binding.get("action")
    if not action_name: return
    fn = ACTIONS.get(action_name)
    if not fn: return
    params = dict(binding)
    params.pop("action", None)

    if action_name == "continuous_volume":
        fn(params, direction_for_cont)
    else:
        fn(params)

DEBUG_GESTURES = {"go_sign", "open_palm", "pinch"}  # edit as you like

def _fmt_bool(b): return "YES" if b else "NO"

def _pred_explain(pred: dict, feats: dict, phase: str = "enter") -> str:
    """Human-readable predicate inspector that mirrors eval logic."""
    try:
        # honor thresholds.enter/exit if present
        g_thresholds = {}  # caller can pass in gesture thresholds if you prefer
        if "all_true" in pred:
            names = pred["all_true"]
            vals = [bool(feats.get(n, False)) for n in names]
            status = "YES" if all(vals) else "NO"
            return f"all_true({','.join(n.split('.')[-1] for n in names)}): {status}"
        if "true" in pred:
            n = pred["true"]; v = bool(feats.get(n, False))
            return f"true({n.split('.')[-1]}): {'YES' if v else 'NO'}"
        if "false_if" in pred:
            n = pred["false_if"]; v = not bool(feats.get(n, False))
            return f"false_if({n.split('.')[-1]}): {'YES' if v else 'NO'}"
        # numeric types
        def _pair(op):
            f, v = op[0], op[1]
            x = _resolve_num(feats.get(f, float("nan")), feats)
            y = _resolve_num(v, feats)
            return f, x, v, y
        if "lt" in pred:
            f, x, v, y = _pair(pred["lt"])
            return f"{f} < {v}: {'YES' if x < y else 'NO'} [{x:.3f}<{y:.3f}]"
        if "lte" in pred:
            f, x, v, y = _pair(pred["lte"])
            return f"{f} <= {v}: {'YES' if x <= y else 'NO'} [{x:.3f}<={y:.3f}]"
        if "gt" in pred:
            f, x, v, y = _pair(pred["gt"])
            return f"{f} > {v}: {'YES' if x > y else 'NO'} [{x:.3f}>{y:.3f}]"
        if "gte" in pred:
            f, x, v, y = _pair(pred["gte"])
            return f"{f} >= {v}: {'YES' if x >= y else 'NO'} [{x:.3f}>={y:.3f}]"
        if "between" in pred:
            f, lo, hi = pred["between"][0], pred["between"][1], pred["between"][2]
            x  = _resolve_num(feats.get(f, float("nan")), feats)
            lo = _resolve_num(lo, feats); hi = _resolve_num(hi, feats)
            ok = (lo <= x <= hi)
            return f"{lo:.3f} <= {f} <= {hi:.3f}: {'YES' if ok else 'NO'} [{x:.3f}]"
        # Unknown shape → show raw keys so we can see what's up
        return f"pred? {list(pred.keys())}: {pred}"
    except Exception as e:
        return f"pred: ERR ({e})"


# -------------------------
# Main loop
# -------------------------
def main():
    global ARMED_UNTIL
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam."); return

    # EMA state
    ema_pts = None

    # To draw
    show_overlay = bool((GLOBAL.get("debug", {}) or {}).get("show_overlay", True))
    show_margins = bool((GLOBAL.get("debug", {}) or {}).get("show_feature_margins", False))

    # Pre-scan gestures
    GEST_LIST: List[Dict[str,Any]] = [g for g in GCONF.get("gestures", []) if g.get("enabled", True)]

    while True:
        ok, frame = cap.read()
        if not ok: break
        # Optional resize for speed
        h0, w0 = frame.shape[:2]
        if max(h0, w0) > 960:
            scale = 960 / max(h0, w0)
            frame = cv2.resize(frame, (int(w0*scale), int(h0*scale)))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        now = time.time()

        label_dbg = ""
        fired_this_frame: List[Tuple[str,int]] = []  # (name, priority)

        if res.multi_hand_landmarks:
            lh = res.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, lh, mp_hands.HAND_CONNECTIONS)

            # Collect normalized coords
            pts_raw = np.array([[lm.x, lm.y] for lm in lh.landmark], dtype=np.float32)

            # EMA smoothing
            if ema_pts is None:
                ema_pts = pts_raw.copy()
            else:
                ema_pts = EMA_ALPHA * pts_raw + (1.0 - EMA_ALPHA) * ema_pts
            pts_raw_smooth = ema_pts

            per_frame_feats, anchors, w, pts_hf, pc = compute_frame_features(pts_raw_smooth)

            # ---------- HUD content ----------
            ext_i = per_frame_feats["finger_extended.index"]
            ext_m = per_frame_feats["finger_extended.middle"]
            ext_r = per_frame_feats["finger_extended.ring"]
            ext_p = per_frame_feats["finger_extended.pinky"]

            cur_i = per_frame_feats["finger_curled.index"]
            cur_m = per_frame_feats["finger_curled.middle"]
            cur_r = per_frame_feats["finger_curled.ring"]
            cur_p = per_frame_feats["finger_curled.pinky"]

            pinch_ratio = per_frame_feats["pinch_ratio"]
            thumb_up_bool = (per_frame_feats["thumb_tip.y_handframe"] < per_frame_feats["wrist.y_handframe"])
            thumb_lat = per_frame_feats["thumb_lateral_hand"]

            hud_lines = []

            # Activation/listening status
            if SHOW_LISTENING:
                if not ACTIVATION_REQUIRED:
                    hud_lines.append("LISTENING")
                else:
                    ms_left = max(0, int((ARMED_UNTIL - now) * 1000))
                    hud_lines.append(f"LISTENING: {'YES' if now <= ARMED_UNTIL else 'no'}  ({ms_left} ms)")

            # Fingers
            hud_lines.append(
                f"Extended: I:{_bool_sym(per_frame_feats.get('finger_extended.index'))} "
                f"M:{_bool_sym(per_frame_feats.get('finger_extended.middle'))} "
                f"R:{_bool_sym(per_frame_feats.get('finger_extended.ring'))} "
                f"P:{_bool_sym(per_frame_feats.get('finger_extended.pinky'))}"
            )
            hud_lines.append(
                f"Curled  : I:{_bool_sym(per_frame_feats.get('finger_curled.index'))} "
                f"M:{_bool_sym(per_frame_feats.get('finger_curled.middle'))} "
                f"R:{_bool_sym(per_frame_feats.get('finger_curled.ring'))} "
                f"P:{_bool_sym(per_frame_feats.get('finger_curled.pinky'))}"
)

            # Thumb + pinch
            pr_line = f"pinch_ratio={pinch_ratio:.3f}"
            if PINCH_ENTER_T is not None and PINCH_EXIT_T is not None:
                pr_line += f"  (enter<{float(PINCH_ENTER_T):.2f}, exit>{float(PINCH_EXIT_T):.2f})"
            hud_lines.append(pr_line)
            hud_lines.append(f"thumb_up={_bool_sym(thumb_up_bool)}  thumb_lateral={thumb_lat:.2f}")

            # (Optional) show last winner label if you keep label_dbg
            hud_lines.append(f"last: {label_dbg}")

            # Draw it (small text)
            if label_dbg:
                hud_lines.append(label_dbg)
            
            #draw_hud_lines(frame, hud_lines, x=10, y=20, line_h=18)
            draw_hud_lines(frame, hud_lines, x=10, y=20, line_h=18)
            
            # Record booleans for shape gates
            bools_for_gate = {
                "finger_extended.index": per_frame_feats["finger_extended.index"],
                "finger_extended.middle": per_frame_feats["finger_extended.middle"],
                "finger_extended.ring": per_frame_feats["finger_extended.ring"],
                "finger_extended.pinky": per_frame_feats["finger_extended.pinky"],
                "pinch_active": per_frame_feats["pinch_active"],
            }
            BOOL_HISTORY.append(bools_for_gate)
            TIME_HISTORY.append(now)

            # Update anchor trails
            update_trails(now, anchors)

            # For continuous gestures, track axis deltas
            highest_by_group: Dict[str, Tuple[str,int]] = {}

            # Evaluate each gesture
            for g in GEST_LIST:
                
                gname = g["name"]
                gtype = g.get("type", "static")
                priority = int(g.get("priority", 50))
                excl_group = g.get("exclusivity_group", "shape")
                consec = int(g.get("consecutive_frames", DEFAULT_CONSEC if gtype!="continuous" else 1))
                cooldown_ms = int(g.get("cooldown_ms", DEFAULT_COOLDOWN_MS))
                preds = g.get("predicates", [])
                state = GESTURE_STATES.setdefault(gname, GestureState())

                # Build feature view for this gesture (merge with window feats if needed)
                feats = dict(per_frame_feats)

                if not _activation_ok(gname, now):
                    state.enter_count = 0
                    # allow activation gestures to arm even while not listening (handled by helper)
                    continue

                # Dynamic window features
                if gtype == "dynamic":
                    anchor = g.get("anchor", "palm_center")
                    window_ms = int(g.get("window_ms", 300))
                    wfeats = window_features(anchor, window_ms, now, w)
                    feats.update(wfeats)
                    # Optional shape gate
                    if g.get("shape_gate"):
                        if not eval_shape_gate(g["shape_gate"], BOOL_HISTORY, window_ms, now):
                            # reset stability if gating fails
                            state.stable_count = 0
                            continue

                # Evaluate all predicates for this gesture
                ok_all = True
                for p in preds:
                    if not eval_simple_pred(p, feats):
                        ok_all = False; break

                if gname in DEBUG_GESTURES:
                    # For dynamics, make sure feats already contains window features before explaining
                    exp_lines = [f"[{gname}]"]
                    for p in preds:
                        exp_lines.append("  " + _pred_explain(p, feats))
                    # draw a compact block starting lower on the screen
                    draw_hud_lines(frame, exp_lines, x=10, y=120 + 80*len(exp_lines)%200, line_h=18)


                # Continuous gestures special handling
                if gtype == "continuous":
                    # Activation gate for continuous gestures (e.g., pinch)
                    if not _activation_ok(gname, now):
                        # hard stop: don't count, don't activate, don't run hold updates
                        state.enter_count = 0
                        state.exit_count = 0
                        if state.active:
                            state.active = False
                            state.last_inactive = now
                        continue
                    if ok_all:
                        # mark active, run hold updates with axis deltas
                        state.active = True
                        hold = g.get("hold_updates", {})
                        anchor_name = hold.get("anchor", "index_tip")
                        axis = hold.get("axis", "y")
                        deadzone_hand = float(hold.get("deadzone_hand", 0.12))
                        invert_axis = bool(hold.get("invert_axis", False))
                        step_action = hold.get("step_action", "volume_step")
                        step_value = int(hold.get("step_value", 1))

                        # Direction from axis movement in last samples
                        trail = ANCHOR_TRAILS.get(anchor_name)
                        if trail and len(trail) >= 2:
                            # last two points
                            (_, x1, y1) = trail[-2]
                            (_, x2, y2) = trail[-1]
                            delta = (y2 - y1) if axis.lower()=="y" else (x2 - x1)
                            # Convert to "hand units" by dividing by w; but x,y are normalized 0..1,
                            # approximate scaling using hand width in screen coords: multiply by 1/w
                            delta_hand = delta / (w + 1e-9)
                            # deadzone thresholding & direction
                            if abs(delta_hand) >= deadzone_hand:
                                direction = -1 if (delta_hand > 0) else +1  # y grows downward; up is negative delta
                                if invert_axis: direction = -direction
                                # throttle repeat rate
                                if (now - state.cont_last_time) >= (1.0 / max(1, CONT_REPEAT_HZ)):
                                    run_action_for_gesture(gname, g, direction_for_cont=direction)
                                    state.cont_last_time = now
                        label_dbg = gname
                    else:
                        state.active = False
                    continue  # continuous gestures don't use consecutive firing below

                # Static/Dynamic: stability & cooldown
                if ok_all:
                    if state.active and gtype=="dynamic":
                        # dynamic gestures evaluated per-frame; use consec counter
                        state.stable_count += 1
                    else:
                        # consider as candidate this frame
                        state.stable_count = state.stable_count + 1
                else:
                    state.stable_count = 0
                    state.active = False
                    continue

                if state.stable_count >= consec and can_fire(gname, now, cooldown_ms):
                    # Exclusivity: keep highest priority per group for this frame
                    best = highest_by_group.get(excl_group)
                    if (best is None) or (priority > best[1]):
                        highest_by_group[excl_group] = (gname, priority)

            # After scanning all, fire winners per group
            # If continuous gestures active and you want them to suppress others:
            # "manipulator" group wins over others implicitly by priority (100 in YAML)
            # Fire winners (one per exclusivity group)
            for grp, (winner, prio) in highest_by_group.items():
                # If this is an activation gesture, arm the listening window
                if winner in ACTIVATION_GESTURES:
                    ARMED_UNTIL = max(ARMED_UNTIL, now + (ACTIVATION_WINDOW_MS / 1000.0))
                else:
                    # If activation is required and window is not armed, skip firing
                    if ACTIVATION_REQUIRED and now > ARMED_UNTIL:
                        continue

                run_action_for_gesture(winner, next(g for g in GEST_LIST if g["name"]==winner))
                mark_fired(winner, now)
                label_dbg = winner
                print(winner)

            # Overlay
            if show_overlay:
                # draw anchor trails (last ~0.5s)
                for name, trail in ANCHOR_TRAILS.items():
                    pts = slice_trail(trail, 500, now)
                    for i in range(1, len(pts)):
                        x1,y1 = pts[i-1][1], pts[i-1][2]
                        x2,y2 = pts[i][1], pts[i][2]
                        # convert normalized to pixels
                        X1,Y1 = int(x1*frame.shape[1]), int(y1*frame.shape[0])
                        X2,Y2 = int(x2*frame.shape[1]), int(y2*frame.shape[0])
                        cv2.line(frame, (X1,Y1), (X2,Y2), (0,255,0), 2)

            # HUD
            if SHOW_LISTENING and (not ACTIVATION_REQUIRED or now <= ARMED_UNTIL):
                if ACTIVATION_REQUIRED:
                    ms_left = max(0, int((ARMED_UNTIL - now) * 1000))
                    cv2.putText(frame, f"LISTENING {ms_left}ms", (10, 64),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)
                else:
                    cv2.putText(frame, "LISTENING", (10, 64),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        else:
            # No hand: reset stability for all static/dynamic gestures (keep cooldowns)
            for st in GESTURE_STATES.values():
                st.stable_count = 0
                st.active = False
        
        cv2.imshow("Gesture Control (q quits)", frame)
        if cv2.waitKey(1) & 0xFF == 'q': break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
