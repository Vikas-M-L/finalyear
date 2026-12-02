from typing import Any, Dict, List, Union
import os
import cv2
import numpy as np
from PIL import Image
from src.config import resolve_image_path, load_config
from src.vision.model_loader import get_mediapipe_models


def _count_fingers(hand_landmarks) -> int:
    """
    Counts raised/extended fingers from hand landmarks.
    Tip indices: Thumb: 4, Index: 8, Middle: 12, Ring: 16, Pinky: 20
    """
    tips = [4, 8, 12, 16, 20]
    count = 0
    # Thumb: compare x-coordinates depending on orientation or tip vs pip
    for tip in tips[1:]:  # Index to pinky
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[tip - 2].y:
            count += 1
    # Thumb heuristic
    if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
        count += 1
    return count


def _calculate_angle(a, b, c) -> float:
    """Calculates angle ABC (in degrees) given three points a, b, c."""
    a, b, c = np.array(a), np.array(b), np.array(c)
    ba = a - b
    bc = c - b
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba == 0 or norm_bc == 0:
        return 180.0
    cosine = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine = np.clip(cosine, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def detect_human_anomalies(
    image_input: Union[str, Image.Image, np.ndarray]
) -> Dict[str, Any]:
    """
    Reports MediaPipe landmark observations without diagnosing anatomical errors.
    """
    cfg = load_config()
    penalties_cfg = cfg.get("evaluation", {}).get("anatomy", {}).get("penalties", {})
    extra_finger_pen = penalties_cfg.get("extra_fingers", 0.40)
    missing_finger_pen = penalties_cfg.get("missing_fingers", 0.20)
    extra_limb_pen = penalties_cfg.get("extra_limbs", 0.30)
    face_anomaly_pen = penalties_cfg.get("face_anomaly", 0.20)

    result: Dict[str, Any] = {
        "extra_fingers": False,
        "missing_fingers": False,
        "extra_limbs": False,
        "face_anomaly": False,
        "anomaly_score": 0.0,
        "details": [],
        "mediapipe_available": True,
        "anatomy_scoring_supported": False,
        "detected_objects": [],
        "hand_count": 0,
        "face_count": 0,
        "pose_detected": False,
    }

    # Load image
    if isinstance(image_input, str):
        resolved = resolve_image_path(image_input)
        img_bgr = cv2.imread(resolved)
        if img_bgr is None:
            result["details"].append(f"Image load failed for {image_input}")
            return result
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        img_rgb = np.array(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        img_rgb = image_input
    else:
        result["details"].append("Invalid image input type")
        return result

    hands, pose, face_mesh, available = get_mediapipe_models()
    if not available or hands is None or pose is None or face_mesh is None:
        result["mediapipe_available"] = False
        result["details"].append("MediaPipe not available in current environment")
        return result

    # 1. Hands & Fingers Check
    try:
        hand_result = hands.process(img_rgb)
        if hand_result.multi_hand_landmarks:
            result["hand_count"] = len(hand_result.multi_hand_landmarks)
            result["detected_objects"].append("hand")
            result["details"].append(f"Hands detected: {result['hand_count']} (landmark evidence)")
    except Exception as e:
        print(f"Hand detection error: {e}")

    # 2. Pose & Joint Check
    try:
        pose_result = pose.process(img_rgb)
        if pose_result.pose_landmarks:
            result["pose_detected"] = True
            result["detected_objects"].append("person")
            lm = pose_result.pose_landmarks.landmark
            try:
                # Left elbow angle (shoulder: 11, elbow: 13, wrist: 15)
                l_elbow_angle = _calculate_angle(
                    [lm[11].x, lm[11].y], [lm[13].x, lm[13].y], [lm[15].x, lm[15].y]
                )
                if all(getattr(lm[i], "visibility", 0.0) >= 0.5 for i in (11, 13, 15)):
                    result["details"].append(f"Left elbow projection: {l_elbow_angle:.1f}° (2D observation)")

                # Right elbow angle (shoulder: 12, elbow: 14, wrist: 16)
                r_elbow_angle = _calculate_angle(
                    [lm[12].x, lm[12].y], [lm[14].x, lm[14].y], [lm[16].x, lm[16].y]
                )
                if all(getattr(lm[i], "visibility", 0.0) >= 0.5 for i in (12, 14, 16)):
                    result["details"].append(f"Right elbow projection: {r_elbow_angle:.1f}° (2D observation)")
            except Exception:
                pass
    except Exception as e:
        print(f"Pose detection error: {e}")

    # 3. Face Count & Anomaly Check
    try:
        face_result = face_mesh.process(img_rgb)
        if face_result.multi_face_landmarks:
            num_faces = len(face_result.multi_face_landmarks)
            result["face_count"] = num_faces
            result["detected_objects"].extend(["face", "person"])
            # Multiple faces are valid for group images; no expected face count
            # is supplied to this detector, so count alone is not an anomaly.
            result["details"].append(f"Faces detected: {num_faces}")
    except Exception as e:
        print(f"Face mesh detection error: {e}")

    # Compute overall anomaly score (0.0 to 1.0)
    score = 0.0
    if result["extra_fingers"]:
        score += extra_finger_pen
    if result["missing_fingers"]:
        score += missing_finger_pen
    if result["extra_limbs"]:
        score += extra_limb_pen
    if result["face_anomaly"]:
        score += face_anomaly_pen

    result["anomaly_score"] = min(1.0, score)
    result["detected_objects"] = sorted(set(result["detected_objects"]))
    return result
