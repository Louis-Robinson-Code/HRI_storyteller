import time
import math
import json
import socket
import threading
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from collections import deque
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision

# ==============================================================================
# CONFIGURATION SETTINGS (MEDIAPIPE 0.10.30+ TASKS API & UDP BRIDGE)
# ==============================================================================
USE_WEBCAM_FALLBACK = True    # True = PC Webcam testing | False = NAO Ethernet Stream
NAO_IP = "169.254.82.131"      # NAO Ethernet IP when switching to live robot
NAO_PORT = 9559

UDP_LISTEN_IP = "0.0.0.0"
UDP_LISTEN_PORT = 5006        # Port receiving triggers from Choregraphe Universal Block

WEBCAM_INDEX = 0              # 0 = Default built-in webcam
MIRROR_CAMERA = True          # Mirrors webcam feed so left/right feels natural while testing

# Rescalable Display Window Settings
WINDOW_NAME = "NAO Hospital Storyteller - MediaPipe Tasks API (0.10.30+)"
DEFAULT_WIN_W = 1440
DEFAULT_WIN_H = 860

REQUIRED_HOLD_FRAMES = 6      # Debounce: consecutive matching frames required to confirm pose
ROLLING_BUFFER_SEC = 15.0     # Rolling history window for lookback/lookahead verification
HRI_ARCHIVE_PATH = "HRI.zip"
SAVED_POSES_JSON = "hri_extracted_poses.json"

POSE_MODEL_PATH = "pose_landmarker_lite.task"
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)


# ==============================================================================
# MEDIAPIPE 33 POSE LANDMARK INDICES & SKELETON CONNECTIONS (Tasks API Compatible)
# ==============================================================================
class PoseLandmarkIdx:
    NOSE = 0
    LEFT_EYE = 2
    RIGHT_EYE = 5
    LEFT_EAR = 7
    RIGHT_EAR = 8
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24


UPPER_BODY_CONNECTIONS = [
    (PoseLandmarkIdx.LEFT_SHOULDER, PoseLandmarkIdx.RIGHT_SHOULDER),
    (PoseLandmarkIdx.LEFT_SHOULDER, PoseLandmarkIdx.LEFT_ELBOW),
    (PoseLandmarkIdx.LEFT_ELBOW, PoseLandmarkIdx.LEFT_WRIST),
    (PoseLandmarkIdx.RIGHT_SHOULDER, PoseLandmarkIdx.RIGHT_ELBOW),
    (PoseLandmarkIdx.RIGHT_ELBOW, PoseLandmarkIdx.RIGHT_WRIST),
    (PoseLandmarkIdx.LEFT_SHOULDER, PoseLandmarkIdx.LEFT_HIP),
    (PoseLandmarkIdx.RIGHT_SHOULDER, PoseLandmarkIdx.RIGHT_HIP),
    (PoseLandmarkIdx.LEFT_HIP, PoseLandmarkIdx.RIGHT_HIP),
    (PoseLandmarkIdx.NOSE, PoseLandmarkIdx.LEFT_EYE),
    (PoseLandmarkIdx.NOSE, PoseLandmarkIdx.RIGHT_EYE),
]


# ==============================================================================
# NAO MOTOR ANGLE REFERENCE TARGETS (Radians -> Degrees)
# Maps NAO's physical joint angles to human MediaPipe thresholds + Kid Tolerance
# ==============================================================================
NAO_MOTOR_TARGETS = {
    "REACH_THE_SKY": {
        "key": "1",
        "nao_joints": {"LShoulderPitch": -1.45, "RShoulderPitch": -1.45, "LElbowRoll": -0.15, "RElbowRoll": 0.15},
        "target_elevation_deg": 145.0,
        "base_margin_deg": 35.0,
        "hold_sec": 1.0,
        "description": "Raise both hands high above your head"
    },
    "LONG_WAVE": {
        "key": "2",
        "nao_joints": {"RShoulderPitch": -1.10, "RShoulderRoll": -0.60, "RElbowRoll": 0.95, "RWristYaw": 0.60},
        "target_elevation_deg": 105.0,
        "base_margin_deg": 30.0,
        "hold_sec": 1.2,
        "description": "Raise a hand high and wave side-to-side"
    },
    "LOOK_UP": {
        "key": "3",
        "nao_joints": {"HeadPitch": -0.60, "HeadYaw": 0.0},
        "target_head_pitch_ratio": 0.24,
        "base_margin_deg": 25.0,
        "hold_sec": 1.0,
        "description": "Tilt your head and look up at the sky"
    },
    "ROWING": {
        "key": "4",
        "nao_joints": {"LShoulderPitch": 0.35, "RShoulderPitch": 0.35, "LElbowRoll": -1.10, "RElbowRoll": 1.10},
        "target_elbow_deg": 95.0,
        "base_margin_deg": 35.0,
        "hold_sec": 1.2,
        "description": "Pull both arms back & forth like rowing a boat"
    },
    "LOOK_AROUND": {
        "key": "5",
        "nao_joints": {"HeadYaw": 0.85, "HeadPitch": 0.05},
        "target_yaw_ratio": 0.28,
        "base_margin_deg": 25.0,
        "hold_sec": 1.0,
        "description": "Turn your head to look left and right"
    },
    "FLYING_NAO": {
        "key": "6",
        "nao_joints": {"LShoulderPitch": 0.05, "RShoulderPitch": 0.05, "LShoulderRoll": 1.25, "RShoulderRoll": -1.25},
        "target_abduction_deg": 90.0,
        "base_margin_deg": 32.0,
        "hold_sec": 1.0,
        "description": "Spread both arms out wide like wings"
    },
    "BOW_SHORT_1": {
        "key": "7",
        "nao_joints": {"HeadPitch": 0.45, "LHipPitch": -0.55, "RHipPitch": -0.55},
        "target_bow_ratio": 0.68,
        "base_margin_deg": 30.0,
        "hold_sec": 1.0,
        "description": "Lean your head and shoulders forward in a polite bow"
    },
    "CLAPPING_PLAIN": {
        "key": "8",
        "nao_joints": {"LShoulderPitch": 0.55, "RShoulderPitch": 0.55, "LShoulderRoll": -0.25, "RShoulderRoll": 0.25},
        "target_wrist_dist_ratio": 0.45,
        "base_margin_deg": 30.0,
        "hold_sec": 0.8,
        "description": "Bring both hands together in front of your chest to clap"
    }
}


# ==============================================================================
# 0. MODEL & POSE CONFIG INITIALIZATION
# ==============================================================================
def ensure_pose_landmarker_model(model_path=POSE_MODEL_PATH):
    """Downloads the official MediaPipe PoseLandmarker Lite task bundle if not present."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 100_000:
        return str(path)
    print(f"[INFO] Downloading MediaPipe PoseLandmarker model to '{model_path}'...")
    urllib.request.urlretrieve(POSE_MODEL_URL, str(path))
    print("[SUCCESS] PoseLandmarker model downloaded.")
    return str(path)


def extract_and_save_hri_poses(zip_path=HRI_ARCHIVE_PATH, output_json=SAVED_POSES_JSON):
    xar_content = None
    extracted_dir_xar = Path("HRI/behavior_1/behavior.xar")

    if Path(zip_path).exists():
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                for name in zf.namelist():
                    if name.endswith("behavior.xar"):
                        xar_content = zf.read(name).decode("utf-8", errors="ignore")
                        break
        except Exception as e:
            print(f"[WARN] Could not read {zip_path}: {e}")
    elif extracted_dir_xar.exists():
        xar_content = extracted_dir_xar.read_text(encoding="utf-8", errors="ignore")

    export_data = {
        "story_poses": NAO_MOTOR_TARGETS,
        "xar_boxes_found": [],
        "xar_speech_prompts": []
    }

    if xar_content:
        try:
            root = ET.fromstring(xar_content)
            boxes = set()
            prompts = []
            for elem in root.iter():
                tag = elem.tag.split("}")[-1]
                if tag == "Box":
                    b_name = elem.attrib.get("name", "").strip()
                    if b_name and b_name not in ("root", "Say", "Say Text", "Wait", "Delay"):
                        boxes.add(b_name)
                elif tag == "Parameter" and elem.attrib.get("name") == "Text":
                    txt = (elem.attrib.get("value") or "").strip()
                    if txt and txt not in prompts:
                        prompts.append(txt)
            export_data["xar_boxes_found"] = sorted(list(boxes))
            export_data["xar_speech_prompts"] = prompts
        except Exception as e:
            print(f"[WARN] Could not parse behavior.xar: {e}")

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(export_data, f, indent=2)
    print(f"[SAVED] Pose & Motor Angle Threshold Config -> {output_json}")
    return export_data["story_poses"]


# ==============================================================================
# 1. RESCALABLE CAMERA & NAO BRIDGE CONTROLLER
# ==============================================================================
class RescalableCameraController:
    def __init__(self, use_webcam=True, cam_index=0, nao_ip="169.254.10.10", nao_port=9559):
        self.use_webcam = use_webcam
        self.cap = None
        self.session = None
        self.video_service = None
        self.motion_service = None
        self.cam_client = None

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_EXPANDED)
        cv2.resizeWindow(WINDOW_NAME, DEFAULT_WIN_W, DEFAULT_WIN_H)
        cv2.createTrackbar("Kid Tolerance +%", WINDOW_NAME, 30, 50, lambda x: None)

        if self.use_webcam:
            self.cap = cv2.VideoCapture(cam_index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if not self.cap.isOpened():
                raise RuntimeError(f"[ERROR] Could not open PC webcam at index {cam_index}.")
            print("[SUCCESS] PC Webcam opened. Drag any window corner to rescale!")
        else:
            import qi
            self.session = qi.Session()
            self.session.connect(f"tcp://{nao_ip}:{nao_port}")
            self.video_service = self.session.service("ALVideoDevice")
            self.motion_service = self.session.service("ALMotion")
            self.cam_client = self.video_service.subscribeCamera("MediaPipeStory", 0, 2, 11, 30)
            print(f"[SUCCESS] Connected to NAO Ethernet Camera & Motion at {nao_ip}.")

    def get_kid_tolerance_multiplier(self):
        try:
            pct = cv2.getTrackbarPos("Kid Tolerance +%", WINDOW_NAME)
            return 1.0 + (pct / 100.0), pct
        except Exception:
            return 1.30, 30

    def get_frame(self):
        if self.use_webcam:
            ret, frame = self.cap.read()
            if not ret:
                return None
            if MIRROR_CAMERA:
                frame = cv2.flip(frame, 1)
            return frame
        else:
            nao_img = self.video_service.getImageRemote(self.cam_client)
            if nao_img is None:
                return None
            w, h = nao_img[0], nao_img[1]
            arr = np.frombuffer(nao_img[6], dtype=np.uint8).reshape((h, w, 3))
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    def mirror_pose_to_nao(self, pose_name):
        """Mode 1 (Tester Mirror Mode): Commands NAO motors to copy the confirmed human pose."""
        if pose_name not in NAO_MOTOR_TARGETS:
            return
        joints = NAO_MOTOR_TARGETS[pose_name]["nao_joints"]
        if self.use_webcam or self.motion_service is None:
            print(f"[MIRROR SIM] NAO copying confirmed pose -> {pose_name} {joints}")
            return
        try:
            names = list(joints.keys())
            angles = [float(joints[k]) for k in names]
            self.motion_service.setAngles(names, angles, 0.25)
        except Exception as e:
            print(f"[WARN] Could not send mirror angles to NAO: {e}")

    def cleanup(self):
        if self.cap:
            self.cap.release()
        if self.video_service and self.cam_client:
            try:
                self.video_service.unsubscribe(self.cam_client)
            except Exception:
                pass
        cv2.destroyAllWindows()


# ==============================================================================
# 2. GEOMETRY & CUSTOM SKELETON RENDERING HELPERS
# ==============================================================================
def calculate_angle_deg(a, b, c):
    ba = np.array([a[0] - b[0], a[1] - b[1]])
    bc = np.array([c[0] - b[0], c[1] - b[1]])
    norm_product = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
    cosine_angle = np.clip(np.dot(ba, bc) / norm_product, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine_angle)))


def draw_tasks_pose_skeleton(frame, landmarks, w, h):
    """Draws upper-body skeleton lines & joints directly from PoseLandmarker NormalizedLandmarks."""
    for start_idx, end_idx in UPPER_BODY_CONNECTIONS:
        p1, p2 = landmarks[start_idx], landmarks[end_idx]
        if getattr(p1, "visibility", 1.0) > 0.35 and getattr(p2, "visibility", 1.0) > 0.35:
            pt1 = (int(p1.x * w), int(p1.y * h))
            pt2 = (int(p2.x * w), int(p2.y * h))
            cv2.line(frame, pt1, pt2, (255, 255, 255), 2)

    for idx in range(0, 25):
        pt = landmarks[idx]
        if getattr(pt, "visibility", 1.0) > 0.35:
            cv2.circle(frame, (int(pt.x * w), int(pt.y * h)), 5, (0, 255, 255), -1)


# ==============================================================================
# 3. MEDIAPIPE TASKS API POSE EVALUATOR (CONTINUOUS + ROLLING BUFFER)
# ==============================================================================
class StoryPoseEvaluator:
    def __init__(self, pose_thresholds, model_path):
        self.pose_thresholds = pose_thresholds

        base_options = mp_tasks.BaseOptions(model_asset_path=model_path)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=0.55,
            min_pose_presence_confidence=0.55,
            min_tracking_confidence=0.55
        )
        self.landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self.last_timestamp_ms = 0

        # Mode Controls
        self.mirror_tester_mode = False   # Mode 1: NAO copies whatever confirmed pose you make
        self.forced_visual_pose = None    # Optional manual inspection overlay (Keys 1-8, 0 = Auto)

        # Debounce State (Thread 1)
        self.consecutive_match_count = 0
        self.last_candidate_pose = "NONE"
        self.confirmed_pose = "NONE"
        self.last_mirrored_pose = "NONE"

        # Temporal Histories for Dynamic Gestures
        self.wave_x_history = []
        self.row_elbow_history = []
        self.yaw_history = []
        self.clap_dist_history = []

        # Engagement Metrics
        self.total_frames = 0
        self.person_present_frames = 0
        self.attentive_frames = 0
        self.total_triggers_received = 0
        self.total_triggers_passed = 0

    def reset_engagement(self):
        self.total_frames = 0
        self.person_present_frames = 0
        self.attentive_frames = 0
        self.total_triggers_received = 0
        self.total_triggers_passed = 0
        self.consecutive_match_count = 0
        self.last_candidate_pose = "NONE"
        self.confirmed_pose = "NONE"
        print("[INFO] Engagement counters reset.")

    def _eval_reach_the_sky(self, frame, lm, w, h, tol_mult, draw=True):
        nose = lm[PoseLandmarkIdx.NOSE]
        l_sh, r_sh = lm[PoseLandmarkIdx.LEFT_SHOULDER], lm[PoseLandmarkIdx.RIGHT_SHOULDER]
        l_el, r_el = lm[PoseLandmarkIdx.LEFT_ELBOW], lm[PoseLandmarkIdx.RIGHT_ELBOW]
        l_wr, r_wr = lm[PoseLandmarkIdx.LEFT_WRIST], lm[PoseLandmarkIdx.RIGHT_WRIST]
        l_hip, r_hip = lm[PoseLandmarkIdx.LEFT_HIP], lm[PoseLandmarkIdx.RIGHT_HIP]

        l_elev = calculate_angle_deg((l_hip.x, l_hip.y), (l_sh.x, l_sh.y), (l_el.x, l_el.y))
        r_elev = calculate_angle_deg((r_hip.x, r_hip.y), (r_sh.x, r_sh.y), (r_el.x, r_el.y))

        req_angle = max(95.0, 145.0 - (35.0 * (tol_mult - 1.0) / 0.3))
        sky_y_norm = max(0.04, nose.y - (0.04 / tol_mult))
        sky_y_px = int(sky_y_norm * h)

        left_ok = (l_wr.y < sky_y_norm) and (l_elev >= req_angle)
        right_ok = (r_wr.y < sky_y_norm) and (r_elev >= req_angle)
        matched = left_ok and right_ok

        if draw:
            color = (0, 255, 0) if matched else (0, 0, 255)
            cv2.line(frame, (0, sky_y_px), (w, sky_y_px), color, 3)
            cv2.putText(frame, f"REACH THE SKY LINE (Req >= {int(req_angle)} deg | L:{int(l_elev)} R:{int(r_elev)})",
                        (20, max(35, sky_y_px - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.circle(frame, (int(l_wr.x * w), int(l_wr.y * h)), 12, (0, 255, 0) if left_ok else (0, 0, 255), -1)
            cv2.circle(frame, (int(r_wr.x * w), int(r_wr.y * h)), 12, (0, 255, 0) if right_ok else (0, 0, 255), -1)

        acc = int(np.clip(((min(l_elev, req_angle) + min(r_elev, req_angle)) / (2.0 * req_angle)) * 100, 0, 100))
        return matched, acc

    def _eval_long_wave(self, frame, lm, w, h, tol_mult, draw=True):
        l_sh, r_sh = lm[PoseLandmarkIdx.LEFT_SHOULDER], lm[PoseLandmarkIdx.RIGHT_SHOULDER]
        l_wr, r_wr = lm[PoseLandmarkIdx.LEFT_WRIST], lm[PoseLandmarkIdx.RIGHT_WRIST]

        sh_width = max(0.05, abs(l_sh.x - r_sh.x))
        wave_y_norm = ((l_sh.y + r_sh.y) / 2.0) + (0.08 * (tol_mult - 1.0))
        wave_y_px = int(wave_y_norm * h)

        active_wr = l_wr if l_wr.y < r_wr.y else r_wr
        hand_up = active_wr.y < wave_y_norm

        if hand_up:
            self.wave_x_history.append(active_wr.x / sh_width)
            if len(self.wave_x_history) > 22:
                self.wave_x_history.pop(0)

        sway = (max(self.wave_x_history) - min(self.wave_x_history)) if len(self.wave_x_history) >= 5 else 0.0
        req_sway = max(0.10, 0.22 / tol_mult)
        matched = hand_up and (sway >= req_sway)

        if draw:
            color = (0, 255, 0) if matched else (0, 165, 255)
            cv2.line(frame, (0, wave_y_px), (w, wave_y_px), color, 3)
            cv2.putText(frame, f"LONG WAVE LINE: Raise Hand & Wave (Sway: {sway:.2f}/{req_sway:.2f})",
                        (20, max(35, wave_y_px - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        acc = (50 if hand_up else 0) + (int(np.clip((sway / req_sway) * 50, 0, 50)) if hand_up else 0)
        return matched, acc

    def _eval_look_up(self, frame, lm, w, h, tol_mult, draw=True):
        nose = lm[PoseLandmarkIdx.NOSE]
        l_eye, r_eye = lm[PoseLandmarkIdx.LEFT_EYE], lm[PoseLandmarkIdx.RIGHT_EYE]
        l_sh, r_sh = lm[PoseLandmarkIdx.LEFT_SHOULDER], lm[PoseLandmarkIdx.RIGHT_SHOULDER]

        eye_y = (l_eye.y + r_eye.y) / 2.0
        sh_y = (l_sh.y + r_sh.y) / 2.0
        torso_neck_span = max(0.05, sh_y - eye_y)

        pitch_ratio = (nose.y - eye_y) / torso_neck_span
        thresh_ratio = 0.14 * tol_mult
        matched = pitch_ratio <= thresh_ratio

        if draw:
            nx, ny = int(nose.x * w), int(nose.y * h)
            target_y = int((eye_y + thresh_ratio * torso_neck_span) * h)
            color = (0, 255, 0) if matched else (0, 0, 255)
            cv2.line(frame, (nx - 140, target_y), (nx + 140, target_y), color, 3)
            cv2.putText(frame, f"LOOK UP: Tilt Nose Above Line ({pitch_ratio:.2f} <= {thresh_ratio:.2f})",
                        (max(20, nx - 220), max(35, target_y - 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

        acc = int(np.clip((1.0 - max(0.0, pitch_ratio - thresh_ratio) * 4.0) * 100, 0, 100))
        return matched, acc

    def _eval_rowing(self, frame, lm, w, h, tol_mult, draw=True):
        l_sh, r_sh = lm[PoseLandmarkIdx.LEFT_SHOULDER], lm[PoseLandmarkIdx.RIGHT_SHOULDER]
        l_el, r_el = lm[PoseLandmarkIdx.LEFT_ELBOW], lm[PoseLandmarkIdx.RIGHT_ELBOW]
        l_wr, r_wr = lm[PoseLandmarkIdx.LEFT_WRIST], lm[PoseLandmarkIdx.RIGHT_WRIST]

        l_elbow_deg = calculate_angle_deg((l_sh.x, l_sh.y), (l_el.x, l_el.y), (l_wr.x, l_wr.y))
        r_elbow_deg = calculate_angle_deg((r_sh.x, r_sh.y), (r_el.x, r_el.y), (r_wr.x, r_wr.y))
        avg_elbow = (l_elbow_deg + r_elbow_deg) / 2.0

        sh_y = (l_sh.y + r_sh.y) / 2.0
        hands_at_oar_height = (l_wr.y > sh_y - 0.08) and (r_wr.y > sh_y - 0.08)

        if hands_at_oar_height:
            self.row_elbow_history.append(avg_elbow)
            if len(self.row_elbow_history) > 25:
                self.row_elbow_history.pop(0)

        stroke_range = (max(self.row_elbow_history) - min(self.row_elbow_history)) if len(self.row_elbow_history) >= 5 else 0.0
        req_stroke = max(14.0, 28.0 / tol_mult)
        holding_oars = hands_at_oar_height and (avg_elbow < 110.0 * tol_mult) and (abs(l_elbow_deg - r_elbow_deg) < 40.0)
        matched = hands_at_oar_height and ((stroke_range >= req_stroke) or holding_oars)

        if draw:
            color = (0, 255, 0) if matched else (0, 165, 255)
            cv2.line(frame, (int(l_wr.x * w), int(l_wr.y * h)), (int(r_wr.x * w), int(r_wr.y * h)), color, 4)
            cv2.putText(frame, f"ROWING: Pull Both Arms (Swing: {int(stroke_range)}/{int(req_stroke)} deg)",
                        (20, max(35, int(sh_y * h) - 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        acc = int(np.clip(max(stroke_range / req_stroke, 0.85 if holding_oars else 0.2) * 100, 0, 100))
        return matched, acc

    def _eval_look_around(self, frame, lm, w, h, tol_mult, draw=True):
        nose = lm[PoseLandmarkIdx.NOSE]
        l_ear, r_ear = lm[PoseLandmarkIdx.LEFT_EAR], lm[PoseLandmarkIdx.RIGHT_EAR]

        ear_mid_x = (l_ear.x + r_ear.x) / 2.0
        head_width = max(0.03, abs(l_ear.x - r_ear.x))
        yaw_offset = abs(nose.x - ear_mid_x) / head_width

        self.yaw_history.append(nose.x - ear_mid_x)
        if len(self.yaw_history) > 25:
            self.yaw_history.pop(0)

        req_yaw = max(0.15, 0.28 / tol_mult)
        yaw_swing = ((max(self.yaw_history) - min(self.yaw_history)) / head_width) if len(self.yaw_history) >= 5 else 0.0
        matched = (yaw_offset >= req_yaw) or (yaw_swing >= req_yaw * 1.4)

        if draw:
            nx, ny = int(nose.x * w), int(nose.y * h)
            mid_x_px = int(ear_mid_x * w)
            bound_px = int(req_yaw * head_width * w)
            color = (0, 255, 0) if matched else (0, 0, 255)
            cv2.line(frame, (mid_x_px - bound_px, ny - 80), (mid_x_px - bound_px, ny + 80), color, 3)
            cv2.line(frame, (mid_x_px + bound_px, ny - 80), (mid_x_px + bound_px, ny + 80), color, 3)
            cv2.putText(frame, f"LOOK AROUND: Turn Head Past Lines (Yaw: {yaw_offset:.2f}/{req_yaw:.2f})",
                        (max(20, mid_x_px - 260), max(35, ny - 95)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

        acc = int(np.clip((max(yaw_offset, yaw_swing * 0.7) / req_yaw) * 100, 0, 100))
        return matched, acc

    def _eval_flying_nao(self, frame, lm, w, h, tol_mult, draw=True):
        l_sh, r_sh = lm[PoseLandmarkIdx.LEFT_SHOULDER], lm[PoseLandmarkIdx.RIGHT_SHOULDER]
        l_el, r_el = lm[PoseLandmarkIdx.LEFT_ELBOW], lm[PoseLandmarkIdx.RIGHT_ELBOW]
        l_wr, r_wr = lm[PoseLandmarkIdx.LEFT_WRIST], lm[PoseLandmarkIdx.RIGHT_WRIST]
        l_hip, r_hip = lm[PoseLandmarkIdx.LEFT_HIP], lm[PoseLandmarkIdx.RIGHT_HIP]

        l_abd = calculate_angle_deg((l_hip.x, l_hip.y), (l_sh.x, l_sh.y), (l_el.x, l_el.y))
        r_abd = calculate_angle_deg((r_hip.x, r_hip.y), (r_sh.x, r_sh.y), (r_el.x, r_el.y))

        min_abd = max(45.0, 90.0 - (25.0 * tol_mult))
        max_abd = min(145.0, 90.0 + (30.0 * tol_mult))

        sh_y = (l_sh.y + r_sh.y) / 2.0
        band_half = 0.14 * tol_mult
        top_px, bot_px = int(max(0.05, sh_y - band_half) * h), int(min(0.95, sh_y + band_half) * h)

        left_ok = (min_abd <= l_abd <= max_abd) and (abs(l_wr.y - sh_y) <= band_half)
        right_ok = (min_abd <= r_abd <= max_abd) and (abs(r_wr.y - sh_y) <= band_half)
        matched = left_ok and right_ok

        if draw:
            color = (0, 255, 0) if matched else (0, 0, 255)
            cv2.line(frame, (0, top_px), (w, top_px), color, 2)
            cv2.line(frame, (0, bot_px), (w, bot_px), color, 2)
            cv2.putText(frame, f"FLYING NAO BAND: Keep Wrists Inside ({int(min_abd)}-{int(max_abd)} deg)",
                        (20, max(35, top_px - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 2)

        acc = (50 if left_ok else 15) + (50 if right_ok else 15)
        return matched, acc

    def _eval_bow_short_1(self, frame, lm, w, h, tol_mult, draw=True):
        nose = lm[PoseLandmarkIdx.NOSE]
        l_sh, r_sh = lm[PoseLandmarkIdx.LEFT_SHOULDER], lm[PoseLandmarkIdx.RIGHT_SHOULDER]

        sh_y = (l_sh.y + r_sh.y) / 2.0
        sh_width = max(0.05, abs(l_sh.x - r_sh.x))

        nose_above_sh_ratio = (sh_y - nose.y) / sh_width
        bow_thresh_ratio = min(0.52, 0.36 * tol_mult)
        matched = nose_above_sh_ratio <= bow_thresh_ratio

        if draw:
            bow_line_y = int((sh_y - bow_thresh_ratio * sh_width) * h)
            color = (0, 255, 0) if matched else (0, 0, 255)
            cv2.line(frame, (0, bow_line_y), (w, bow_line_y), color, 3)
            cv2.putText(frame, f"BOW LINE: Dip Head Below Line ({nose_above_sh_ratio:.2f} <= {bow_thresh_ratio:.2f})",
                        (20, max(35, bow_line_y - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        acc = int(np.clip((1.0 - max(0.0, nose_above_sh_ratio - bow_thresh_ratio) * 2.5) * 100, 0, 100))
        return matched, acc

    def _eval_clapping_plain(self, frame, lm, w, h, tol_mult, draw=True):
        l_sh, r_sh = lm[PoseLandmarkIdx.LEFT_SHOULDER], lm[PoseLandmarkIdx.RIGHT_SHOULDER]
        l_wr, r_wr = lm[PoseLandmarkIdx.LEFT_WRIST], lm[PoseLandmarkIdx.RIGHT_WRIST]

        sh_width = max(0.05, abs(l_sh.x - r_sh.x))
        norm_dist = math.hypot(l_wr.x - r_wr.x, l_wr.y - r_wr.y) / sh_width

        self.clap_dist_history.append(norm_dist)
        if len(self.clap_dist_history) > 20:
            self.clap_dist_history.pop(0)

        req_dist = min(0.65, 0.42 * tol_mult)
        hands_close = norm_dist <= req_dist
        clapped_motion = (min(self.clap_dist_history) <= req_dist) and (max(self.clap_dist_history) > req_dist + 0.12)
        matched = hands_close or clapped_motion

        if draw:
            cx = int(((l_sh.x + r_sh.x) / 2.0) * w)
            cy = int((((l_sh.y + r_sh.y) / 2.0) + 0.12) * h)
            box_half = int((req_dist * 0.65 * sh_width) * w)
            color = (0, 255, 0) if matched else (0, 0, 255)
            cv2.rectangle(frame, (cx - box_half, cy - box_half), (cx + box_half, cy + box_half), color, 3)
            cv2.putText(frame, f"CLAP BOX: Wrists Inside Box (Dist: {norm_dist:.2f}/{req_dist:.2f})",
                        (20, max(35, cy - box_half - 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

        acc = int(np.clip((1.0 - max(0.0, norm_dist - req_dist)) * 100, 0, 100))
        return matched, acc

    def _evaluate_pose_by_name(self, pose_name, frame, lm, w, h, tol_mult, draw=True):
        dispatch = {
            "REACH_THE_SKY": self._eval_reach_the_sky,
            "LONG_WAVE": self._eval_long_wave,
            "LOOK_UP": self._eval_look_up,
            "ROWING": self._eval_rowing,
            "LOOK_AROUND": self._eval_look_around,
            "FLYING_NAO": self._eval_flying_nao,
            "BOW_SHORT_1": self._eval_bow_short_1,
            "CLAPPING_PLAIN": self._eval_clapping_plain
        }
        fn = dispatch.get(pose_name)
        if fn is None:
            return False, 0
        return fn(frame, lm, w, h, tol_mult, draw=draw)

    def get_engagement_breakdown(self):
        if self.total_frames == 0:
            return 0, 0, 0, 100, "INITIALIZING..."

        presence_pct = (self.person_present_frames / self.total_frames) * 100.0
        attention_pct = (self.attentive_frames / max(1, self.person_present_frames)) * 100.0
        participation_pct = 100.0 if self.total_triggers_received == 0 else (
            (self.total_triggers_passed / self.total_triggers_received) * 100.0
        )

        total_score = int(round(0.40 * presence_pct + 0.30 * attention_pct + 0.30 * participation_pct))
        if total_score >= 75:
            rating = "HIGHLY ENGAGED (Excellent!)"
        elif total_score >= 45:
            rating = "MODERATELY ENGAGED (Good)"
        else:
            rating = "LOW ENGAGEMENT (Gentle Prompt)"

        return total_score, int(presence_pct), int(attention_pct), int(participation_pct), rating

    def process_frame(self, frame, tol_mult=1.30, tol_pct=30):
        self.total_frames += 1
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        timestamp_ms = int(time.time() * 1000)
        if timestamp_ms <= self.last_timestamp_ms:
            timestamp_ms = self.last_timestamp_ms + 1
        self.last_timestamp_ms = timestamp_ms

        detection_result = self.landmarker.detect_for_video(mp_image, timestamp_ms)

        detected_pose = "NONE"
        best_acc = 0

        if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
            self.person_present_frames += 1
            lm = detection_result.pose_landmarks[0]

            # 1. Draw Skeleton & Bounding Box
            draw_tasks_pose_skeleton(frame, lm, w, h)
            xs = [pt.x * w for pt in lm if getattr(pt, "visibility", 1.0) > 0.35]
            ys = [pt.y * h for pt in lm if getattr(pt, "visibility", 1.0) > 0.35]
            if xs and ys:
                x1, y1 = max(0, int(min(xs)) - 25), max(0, int(min(ys)) - 35)
                x2, y2 = min(w, int(max(xs)) + 25), min(h, int(max(ys)) + 25)
                box_color = (0, 255, 0) if self.confirmed_pose != "NONE" else (255, 180, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 3)

            # Attention tracking
            nose = lm[PoseLandmarkIdx.NOSE]
            l_ear, r_ear = lm[PoseLandmarkIdx.LEFT_EAR], lm[PoseLandmarkIdx.RIGHT_EAR]
            ear_mid_x = (l_ear.x + r_ear.x) / 2.0
            if abs(nose.x - ear_mid_x) < 0.09:
                self.attentive_frames += 1

            # 2. Evaluate all poses (or forced visual test pose) against NAO motor thresholds
            poses_to_check = [self.forced_visual_pose] if self.forced_visual_pose else list(self.pose_thresholds.keys())
            for p_name in poses_to_check:
                matched, acc = self._evaluate_pose_by_name(
                    p_name, frame, lm, w, h, tol_mult, draw=(self.forced_visual_pose == p_name)
                )
                if matched and acc >= best_acc:
                    detected_pose = p_name
                    best_acc = acc

            # Draw threshold guide if auto-detected globally
            if self.forced_visual_pose is None and detected_pose != "NONE":
                self._evaluate_pose_by_name(detected_pose, frame, lm, w, h, tol_mult, draw=True)

            # 3. Debounce Logic (Require REQUIRED_HOLD_FRAMES consecutive frames)
            if detected_pose == self.last_candidate_pose and detected_pose != "NONE":
                self.consecutive_match_count += 1
            else:
                self.last_candidate_pose = detected_pose
                self.consecutive_match_count = 1

            if self.consecutive_match_count >= REQUIRED_HOLD_FRAMES:
                self.confirmed_pose = detected_pose
            else:
                self.confirmed_pose = "NONE"
        else:
            self.last_candidate_pose = "NONE"
            self.consecutive_match_count = 0
            self.confirmed_pose = "NONE"

        self._draw_hud(frame, detected_pose, best_acc, tol_pct)
        return frame, self.confirmed_pose

    def _draw_hud(self, frame, candidate_pose, pose_pct, tol_pct):
        h, w, _ = frame.shape
        total_score, pres_pct, att_pct, part_pct, rating = self.get_engagement_breakdown()
        hold_progress = min(100, int((self.consecutive_match_count / REQUIRED_HOLD_FRAMES) * 100))

        overlay = frame.copy()
        cv2.rectangle(overlay, (12, 12), (610, 285), (18, 18, 24), -1)
        cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

        mode_str = "MODE 1: TESTER MIRROR (NAO Copies You)" if self.mirror_tester_mode else "MODE 2: STORY ROLLING BUFFER (UDP :5006)"
        mode_col = (255, 200, 0) if self.mirror_tester_mode else (0, 220, 255)
        cv2.putText(frame, mode_str, (24, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, mode_col, 2)

        conf_col = (0, 255, 0) if self.confirmed_pose != "NONE" else (220, 220, 220)
        cv2.putText(frame, f"CONFIRMED POSE: {self.confirmed_pose}", (24, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.72, conf_col, 2)
        cv2.putText(frame, f"Candidate: {candidate_pose} ({pose_pct}%) | Debounce: {self.consecutive_match_count}/{REQUIRED_HOLD_FRAMES} | Kid Tol: +{tol_pct}%",
                    (24, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1)

        cv2.rectangle(frame, (24, 120), (590, 136), (70, 70, 70), -1)
        cv2.rectangle(frame, (24, 120), (24 + int(566 * (hold_progress / 100.0)), 136),
                      (0, 255, 0) if self.confirmed_pose != "NONE" else (0, 200, 255), -1)

        cv2.putText(frame, f"UDP Story Triggers Passed: {self.total_triggers_passed} / {self.total_triggers_received}",
                    (24, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        cv2.putText(frame, f"Presence: {pres_pct}% | Attention: {att_pct}% | Participation: {part_pct}%",
                    (24, 198), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (190, 190, 190), 1)
        cv2.putText(frame, f"ENGAGEMENT SCORE: {total_score}%", (24, 236), cv2.FONT_HERSHEY_SIMPLEX, 0.76, (255, 130, 255), 2)

        rating_color = (0, 255, 0) if total_score >= 75 else ((0, 215, 255) if total_score >= 45 else (0, 0, 255))
        cv2.putText(frame, f"RATING: {rating}", (24, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.68, rating_color, 2)

        cv2.rectangle(frame, (10, h - 72), (w - 10, h - 10), (18, 18, 24), -1)
        cv2.putText(frame, "[1]ReachSky [2]LongWave [3]LookUp [4]Rowing [5]LookAround [6]FlyingNAO [7]BowShort1 [8]Clapping",
                    (20, h - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        cv2.putText(frame, "[0] Auto-Detect All   |   [M] Toggle Mirror Tester Mode   |   [R] Reset Score   |   [Q] Quit",
                    (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 215, 215), 1)


# ==============================================================================
# 4. THREAD 2: ROBOT UDP TRIGGER LISTENER (LOOKBACK + LOOKAHEAD ROLLING BUFFER)
# ==============================================================================
def udp_trigger_listener_thread(rolling_buffer, thread_lock, evaluator, stop_event):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_LISTEN_IP, UDP_LISTEN_PORT))
    sock.settimeout(0.5)
    print(f"[THREAD 2] UDP Robot Trigger Listener active on {UDP_LISTEN_IP}:{UDP_LISTEN_PORT}")

    while not stop_event.is_set():
        try:
            data, addr = sock.recvfrom(2048)
            print(data)
        except socket.timeout:
            continue
        except Exception as e:
            if not stop_event.is_set():
                print(f"[UDP ERROR] {e}")
            continue

        try:
            msg = json.loads(data.decode("utf-8"))
        except Exception:
            continue

        target_pose = msg.get("target_pose", "").strip()
        print(target_pose)
        lookback_sec = float(msg.get("lookback_seconds", 10.0))
        lookahead_sec = float(msg.get("lookahead_seconds", 10.0))
        trigger_time = time.time()
        pose_matched = False

        evaluator.total_triggers_received += 1
        print(f"\n[UDP TRIGGER] NAO asked for '{target_pose}' (Lookback: {lookback_sec}s, Lookahead: {lookahead_sec}s)")

        # Step 1: Look Back (Check the last lookback_sec seconds in rolling_buffer)
        with thread_lock:
            for ts, pose in rolling_buffer:
                if (trigger_time - ts) <= lookback_sec and pose == target_pose:
                    pose_matched = True
                    break

        # Step 2: Look Ahead (If not done yet, wait up to lookahead_sec seconds)
        if not pose_matched:
            deadline = trigger_time + lookahead_sec
            while time.time() < deadline and not stop_event.is_set():
                with thread_lock:
                    for ts, pose in reversed(rolling_buffer):
                        if ts >= trigger_time and pose == target_pose:
                            pose_matched = True
                            break
                if pose_matched:
                    break
                time.sleep(0.05)

        # Step 3: Clear buffer on match so old poses don't satisfy the next story beat
        score, _, _, _, rating = evaluator.get_engagement_breakdown()
        if pose_matched:
            with thread_lock:
                rolling_buffer.clear()
            evaluator.total_triggers_passed += 1
            score, _, _, _, rating = evaluator.get_engagement_breakdown()
            reply = {"status": "SUCCESS", "pose": target_pose, "engagement_score": score, "rating": rating}
            print(f"[UDP REPLY -> NAO] SUCCESS for '{target_pose}' | Score: {score}% ({rating})")
        else:
            reply = {"status": "TIMEOUT", "pose": target_pose, "engagement_score": score, "rating": rating}
            print(f"[UDP REPLY -> NAO] TIMEOUT for '{target_pose}' | Score: {score}% ({rating})")

        sock.sendto(json.dumps(reply).encode("utf-8"), addr)

    sock.close()


# ==============================================================================
# 5. MAIN ENTRYPOINT (INITIALIZES ROLLING BUFFER + THREAD 1 & THREAD 2)
# ==============================================================================
def main():
    pose_thresholds = extract_and_save_hri_poses()
    model_path = ensure_pose_landmarker_model()

    rolling_buffer = deque()
    thread_lock = threading.Lock()
    stop_event = threading.Event()

    cam = RescalableCameraController(
        use_webcam=USE_WEBCAM_FALLBACK,
        cam_index=WEBCAM_INDEX,
        nao_ip=NAO_IP,
        nao_port=NAO_PORT
    )
    evaluator = StoryPoseEvaluator(pose_thresholds=pose_thresholds, model_path=model_path)

    # Start Thread 2: UDP Robot Trigger Listener
    listener_thread = threading.Thread(
        target=udp_trigger_listener_thread,
        args=(rolling_buffer, thread_lock, evaluator, stop_event),
        daemon=True
    )
    listener_thread.start()

    key_to_pose = {ord(cfg["key"]): p_name for p_name, cfg in NAO_MOTOR_TARGETS.items()}

    # Thread 1: Continuous Vision Loop
    try:
        while True:
            frame = cam.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            tol_mult, tol_pct = cam.get_kid_tolerance_multiplier()
            annotated_frame, confirmed_pose = evaluator.process_frame(frame, tol_mult=tol_mult, tol_pct=tol_pct)
            now = time.time()

            # Append (timestamp, confirmed_pose) to 15-second rolling buffer
            with thread_lock:
                rolling_buffer.append((now, confirmed_pose))
                while rolling_buffer and (now - rolling_buffer[0][0]) > ROLLING_BUFFER_SEC:
                    rolling_buffer.popleft()

            # Mode 1: Tester Mirror Mode -> Make NAO copy whatever confirmed pose you perform
            if evaluator.mirror_tester_mode and confirmed_pose != "NONE" and confirmed_pose != evaluator.last_mirrored_pose:
                cam.mirror_pose_to_nao(confirmed_pose)
                evaluator.last_mirrored_pose = confirmed_pose
            elif confirmed_pose == "NONE":
                evaluator.last_mirrored_pose = "NONE"

            cv2.imshow(WINDOW_NAME, annotated_frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                evaluator.mirror_tester_mode = not evaluator.mirror_tester_mode
                print(f"[MODE] Mirror Tester Mode: {'ON' if evaluator.mirror_tester_mode else 'OFF'}")
            elif key == ord('0'):
                evaluator.forced_visual_pose = None
                print("[VISUAL] Global Auto-Detect Overlay Enabled")
            elif key == ord('r'):
                evaluator.reset_engagement()
            elif key in key_to_pose:
                evaluator.forced_visual_pose = key_to_pose[key]
                print(f"[VISUAL] Inspecting Thresholds for: {evaluator.forced_visual_pose}")

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        stop_event.set()
        listener_thread.join(timeout=1.5)
        score, pres, att, part, rating = evaluator.get_engagement_breakdown()
        print("\n================ FINAL ENGAGEMENT SUMMARY ================")
        print(f"Final Score : {score}% -> {rating}")
        print(f"Breakdown   : Presence {pres}% | Attention {att}% | Participation {part}%")
        print("==========================================================")
        cam.cleanup()


if __name__ == "__main__":
    main()