"""
Tekken 8 Hand Gesture Input Detector — Prototype (detection only, no injection)

Right hand -> buttons (identity-based, not finger count)
    index=1 (LP), middle=2 (RP), ring=3 (LK), pinky=4 (RK)
Left hand  -> 8-way direction (wrist -> index tip vector, atan2, 45 deg zones)

Requires: mediapipe>=0.10.30, opencv-python
On first run this script downloads hand_landmarker.task (~8MB) from Google's
model storage if not already present next to this file.

Verified against mediapipe 0.10.33 Tasks API (mediapipe.tasks.python.vision).
The legacy `mediapipe.solutions.hands` API is deprecated as of March 2023 —
this script does not use it, including for drawing (landmarks are drawn
manually via OpenCV so there is no dependency on the deprecated module).
"""

import cv2
import math
import os
import time
import urllib.request
from collections import deque
from datetime import datetime

import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.core.base_options import BaseOptions

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

CAMERA_INDEX = 0
NUM_HANDS = 2
MIN_HAND_DETECTION_CONFIDENCE = 0.6
MIN_HAND_PRESENCE_CONFIDENCE = 0.6
MIN_TRACKING_CONFIDENCE = 0.6

# Finger straightness = angle at PIP joint between (MCP-PIP) and (TIP-PIP)
# vectors, in degrees. ~180 = perfectly straight. Two thresholds give
# hysteresis so noise near the boundary doesn't flicker press/release.
EXTENDED_ANGLE_DEG = 160.0   # angle >= this -> extended
CURLED_ANGLE_DEG = 130.0     # angle <= this -> curled
# Between the two: keep previous state.

# Direction (left hand)
DIRECTION_MAGNITUDE_RATIO = 0.5   # |wrist->index_tip| / hand_scale must exceed this to leave NEUTRAL
DIRECTION_DEAD_ZONE_DEG = 6.0     # +/- band around each 45 deg boundary; inside it, keep previous zone

HAND_MISSING_RELEASE_FRAMES = 5   # consecutive missed frames before force-releasing held right-hand buttons

EVENT_LOG_MAXLEN = 10
LATENCY_WINDOW = 30               # frames averaged for the rolling latency readout

# ---------------------------------------------------------------------------
# FINGER / BUTTON MAPPING (identity-based, right hand only)
# ---------------------------------------------------------------------------

# NormalizedLandmark indices per finger: (MCP, PIP, TIP)
FINGER_JOINTS = {
    "index": (5, 6, 8),
    "middle": (9, 10, 12),
    "ring": (13, 14, 16),
    "pinky": (17, 18, 20),
}
FINGER_ORDER = ["index", "middle", "ring", "pinky"]

FINGER_TO_BUTTON_LABEL = {"index": "1", "middle": "2", "ring": "3", "pinky": "4"}
FINGER_TO_BUTTON_NAME = {"index": "LP", "middle": "RP", "ring": "LK", "pinky": "RK"}
FINGER_TO_BIT = {"index": 1, "middle": 2, "ring": 4, "pinky": 8}  # true bitmask, powers of 2

WRIST = 0
INDEX_TIP = 8
MIDDLE_MCP = 9

# 21-point hand skeleton, hardcoded so drawing does not depend on the
# deprecated mediapipe.solutions module.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),           # index
    (5, 9), (9, 10), (10, 11), (11, 12),      # middle
    (9, 13), (13, 14), (14, 15), (15, 16),    # ring
    (13, 17), (17, 18), (18, 19), (19, 20),   # pinky
    (0, 17),                                  # palm base
]

DIRECTIONS_8 = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]  # index i -> zone center i*45 deg


# ---------------------------------------------------------------------------
# MODEL DOWNLOAD
# ---------------------------------------------------------------------------

def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print(f"[setup] hand_landmarker.task not found, downloading from {MODEL_URL}")
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    print(f"[setup] saved to {MODEL_PATH}")


# ---------------------------------------------------------------------------
# GEOMETRY
# ---------------------------------------------------------------------------

def joint_angle_deg(mcp, pip, tip):
    """Angle at PIP between (MCP-PIP) and (TIP-PIP), in degrees.
    Uses x,y,z (MediaPipe's monocular-estimated depth) so the metric is
    less sensitive to in-plane hand rotation than a pure y-comparison.
    ~180 = finger straight, ~0 = finger fully curled."""
    v1 = (mcp.x - pip.x, mcp.y - pip.y, mcp.z - pip.z)
    v2 = (tip.x - pip.x, tip.y - pip.y, tip.z - pip.z)
    n1 = math.sqrt(v1[0] ** 2 + v1[1] ** 2 + v1[2] ** 2)
    n2 = math.sqrt(v2[0] ** 2 + v2[1] ** 2 + v2[2] ** 2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 180.0
    dot = v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]
    cos_theta = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(cos_theta))


def hand_scale(landmarks):
    """Wrist-to-middle-MCP distance, used to normalize direction magnitude
    and make the NEUTRAL threshold independent of distance-from-camera."""
    w, m = landmarks[WRIST], landmarks[MIDDLE_MCP]
    return math.hypot(m.x - w.x, m.y - w.y)


# ---------------------------------------------------------------------------
# PER-FINGER EXTEND/CURL STATE (hysteresis)
# ---------------------------------------------------------------------------

class FingerState:
    def __init__(self):
        self.extended = {f: False for f in FINGER_ORDER}

    def update(self, landmarks):
        angles = {}
        for f in FINGER_ORDER:
            mcp_i, pip_i, tip_i = FINGER_JOINTS[f]
            angle = joint_angle_deg(landmarks[mcp_i], landmarks[pip_i], landmarks[tip_i])
            angles[f] = angle
            if self.extended[f]:
                if angle <= CURLED_ANGLE_DEG:
                    self.extended[f] = False
            else:
                if angle >= EXTENDED_ANGLE_DEG:
                    self.extended[f] = True
        return dict(self.extended), angles

    def force_release_all(self):
        self.extended = {f: False for f in FINGER_ORDER}


def bitmask_from_extended(extended):
    mask = 0
    for f in FINGER_ORDER:
        if extended[f]:
            mask |= FINGER_TO_BIT[f]
    return mask


def label_from_extended(extended):
    labels = [FINGER_TO_BUTTON_LABEL[f] for f in FINGER_ORDER if extended[f]]
    return "+".join(labels) if labels else "-"


# ---------------------------------------------------------------------------
# DIRECTION (left hand, 8-way, hysteresis dead zone at boundaries)
# ---------------------------------------------------------------------------

class DirectionState:
    def __init__(self):
        self.current = "NEUTRAL"

    def update(self, landmarks):
        w = landmarks[WRIST]
        tip = landmarks[INDEX_TIP]
        scale = hand_scale(landmarks)

        # fist check (ignore thumb): if none of the four fingers are
        # extended, treat as neutral regardless of vector magnitude.
        fs_angles = {
            f: joint_angle_deg(*(landmarks[i] for i in FINGER_JOINTS[f]))
            for f in FINGER_ORDER
        }
        is_fist = all(a <= EXTENDED_ANGLE_DEG for a in fs_angles.values())

        dx = tip.x - w.x
        dy = tip.y - w.y
        mx, my = dx, -dy  # flip to math convention (y up) before atan2
        mag = math.hypot(mx, my)
        norm_mag = mag / scale if scale > 1e-9 else 0.0

        if is_fist or norm_mag < DIRECTION_MAGNITUDE_RATIO:
            self.current = "NEUTRAL"
            return self.current, norm_mag

        angle = math.degrees(math.atan2(my, mx)) % 360.0
        zone_width = 45.0
        nearest_zone = round(angle / zone_width) % 8
        nearest_center = nearest_zone * zone_width
        diff = (angle - nearest_center + 180.0) % 360.0 - 180.0
        dist_to_boundary = zone_width / 2.0 - abs(diff)
        candidate = DIRECTIONS_8[nearest_zone]

        if self.current == "NEUTRAL" or self.current not in DIRECTIONS_8:
            self.current = candidate
        elif candidate != self.current and dist_to_boundary > DIRECTION_DEAD_ZONE_DEG:
            self.current = candidate
        # else: inside dead zone or same zone -> keep previous

        return self.current, norm_mag


# ---------------------------------------------------------------------------
# EVENT LOG
# ---------------------------------------------------------------------------

class EventLog:
    def __init__(self, maxlen=EVENT_LOG_MAXLEN):
        self.events = deque(maxlen=maxlen)

    def push(self, text):
        ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        line = f"[{ts}] {text}"
        self.events.append(line)
        print(line)

    def lines(self):
        return list(self.events)


def diff_and_log(prev_extended, new_extended, log):
    for f in FINGER_ORDER:
        if new_extended[f] and not prev_extended[f]:
            log.push(f"PRESS   {FINGER_TO_BUTTON_NAME[f]} ({FINGER_TO_BUTTON_LABEL[f]})")
        elif not new_extended[f] and prev_extended[f]:
            log.push(f"RELEASE {FINGER_TO_BUTTON_NAME[f]} ({FINGER_TO_BUTTON_LABEL[f]})")


# ---------------------------------------------------------------------------
# DRAWING
# ---------------------------------------------------------------------------

def draw_landmarks(frame, landmarks, color):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for p in pts:
        cv2.circle(frame, p, 4, color, -1)


def draw_overlay(frame, right_label, left_dir, right_angles, latency_ms, avg_latency_ms, log_lines, right_present, left_present):
    h, w = frame.shape[:2]
    y = 30
    cv2.putText(frame, f"RIGHT (buttons): {right_label}  {'[no hand]' if not right_present else ''}",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    y += 30
    cv2.putText(frame, f"LEFT (direction): {left_dir}  {'[no hand]' if not left_present else ''}",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    y += 30
    cv2.putText(frame, f"latency: {latency_ms:.1f} ms  (avg/{LATENCY_WINDOW}: {avg_latency_ms:.1f} ms)",
                (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    y += 25
    if right_angles:
        angle_str = "  ".join(f"{FINGER_TO_BUTTON_NAME[f]}:{right_angles[f]:.0f}" for f in FINGER_ORDER)
        cv2.putText(frame, f"raw joint angles: {angle_str}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    y += 30

    cv2.putText(frame, "event log:", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    y += 20
    for line in log_lines[-10:]:
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        y += 18


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    ensure_model()

    options = mp_vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=NUM_HANDS,
        min_hand_detection_confidence=MIN_HAND_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MIN_HAND_PRESENCE_CONFIDENCE,
        min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[error] could not open camera index {CAMERA_INDEX}")
        return

    right_state = FingerState()
    left_dir_state = DirectionState()
    log = EventLog()

    latencies = deque(maxlen=LATENCY_WINDOW)
    right_missing_frames = 0
    frame_idx = 0
    t0 = time.perf_counter()

    print("[run] press 'q' to quit")

    try:
        while True:
            t_capture = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                print("[error] camera read failed")
                break

            frame = cv2.flip(frame, 1)  # mirror view; handedness label then matches actual hand
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((time.perf_counter() - t0) * 1000)
            result = detector.detect_for_video(mp_image, timestamp_ms)

            right_landmarks = None
            left_landmarks = None
            for hand_landmarks, handedness in zip(result.hand_landmarks, result.handedness):
                label = handedness[0].category_name  # "Left" or "Right"
                if label == "Right":
                    right_landmarks = hand_landmarks
                elif label == "Left":
                    left_landmarks = hand_landmarks

            right_label = "-"
            right_angles = {}
            if right_landmarks is not None:
                right_missing_frames = 0
                prev_extended = dict(right_state.extended)
                new_extended, right_angles = right_state.update(right_landmarks)
                diff_and_log(prev_extended, new_extended, log)
                right_label = label_from_extended(new_extended)
                draw_landmarks(frame, right_landmarks, (0, 255, 0))
            else:
                right_missing_frames += 1
                if right_missing_frames == HAND_MISSING_RELEASE_FRAMES:
                    prev_extended = dict(right_state.extended)
                    right_state.force_release_all()
                    diff_and_log(prev_extended, right_state.extended, log)
                right_label = label_from_extended(right_state.extended)

            left_dir = "NEUTRAL"
            if left_landmarks is not None:
                left_dir, _ = left_dir_state.update(left_landmarks)
                draw_landmarks(frame, left_landmarks, (255, 150, 0))
            else:
                left_dir = left_dir_state.current

            t_detect_end = time.perf_counter()
            latency_ms = (t_detect_end - t_capture) * 1000.0
            latencies.append(latency_ms)
            avg_latency_ms = sum(latencies) / len(latencies)

            draw_overlay(
                frame, right_label, left_dir, right_angles,
                latency_ms, avg_latency_ms, log.lines(),
                right_present=right_landmarks is not None,
                left_present=left_landmarks is not None,
            )

            cv2.imshow("Tekken 8 Gesture Detector (prototype - detection only)", frame)
            frame_idx += 1
            if frame_idx % LATENCY_WINDOW == 0:
                print(f"[latency] rolling avg over {LATENCY_WINDOW} frames: {avg_latency_ms:.1f} ms")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    main()