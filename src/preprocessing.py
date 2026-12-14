"""
Module tiền xử lý tọa độ khung xương (Pose Normalization, Smoothing & Kinematics):
- Làm mượt chuyển động (Temporal Smoothing) để triệt tiêu rung giật pixel của MediaPipe
- Chuẩn hóa tâm hông & tỷ lệ vai
- Tính vector vận tốc chuẩn xác (loại bỏ nhiễu rung)
- Cân bằng độ dài chuỗi 60 frames
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from src.config import SEQUENCE_LENGTH, USE_VELOCITY, NUM_LANDMARKS

LEFT_SHOULDER_IDX = 11
RIGHT_SHOULDER_IDX = 12
LEFT_HIP_IDX = 23
RIGHT_HIP_IDX = 24


def smooth_landmarks(sequence: np.ndarray, window_size: int = 3) -> np.ndarray:
    """
    Làm mượt tọa độ theo thời gian bằng bộ lọc Moving Average
    để khử hoàn toàn hiện tượng rung pixel (jitter) của MediaPipe.
    """
    T = sequence.shape[0]
    if T < window_size:
        return sequence

    smoothed = sequence.copy()
    for t in range(T):
        start = max(0, t - window_size // 2)
        end = min(T, t + window_size // 2 + 1)
        smoothed[t] = np.mean(sequence[start:end], axis=0)

    return smoothed


def normalize_pose_frame(landmarks: np.ndarray) -> np.ndarray:
    """Chuẩn hóa gốc tọa độ về tâm hông và chia tỉ lệ khoảng cách vai."""
    coords = landmarks[:, :3].copy()

    if np.all(coords == 0):
        return coords

    # 1. Tâm 2 hông làm gốc (0, 0, 0)
    left_hip = coords[LEFT_HIP_IDX]
    right_hip = coords[RIGHT_HIP_IDX]
    hip_center = (left_hip + right_hip) / 2.0
    normalized_coords = coords - hip_center

    # 2. Chuẩn hóa tỉ lệ theo khoảng cách vai
    left_shoulder = coords[LEFT_SHOULDER_IDX]
    right_shoulder = coords[RIGHT_SHOULDER_IDX]
    shoulder_dist = np.linalg.norm(left_shoulder - right_shoulder)

    if shoulder_dist < 1e-4:
        scale = 1.0
    else:
        scale = shoulder_dist

    normalized_coords = normalized_coords / scale
    return normalized_coords.astype(np.float32)


def compute_velocity(pose_sequence: np.ndarray) -> np.ndarray:
    """Tính vận tốc chuyển động đã được khử nhiễu."""
    T = pose_sequence.shape[0]
    velocity = np.zeros_like(pose_sequence)

    if T > 1:
        velocity[1:] = pose_sequence[1:] - pose_sequence[:-1]

    # Giới hạn ngưỡng vận tốc (clipping) để loại bỏ các cú nhảy bất thường
    velocity = np.clip(velocity, -2.0, 2.0)
    return velocity.astype(np.float32)


def adjust_sequence_length(
    sequence: np.ndarray, 
    target_length: int = SEQUENCE_LENGTH
) -> np.ndarray:
    """Uniform temporal sampling hoặc Zero-padding về chuẩn 60 frames."""
    T = sequence.shape[0]

    if T == 0:
        feature_dim = sequence.shape[1] if sequence.ndim > 1 else 1
        return np.zeros((target_length, feature_dim), dtype=np.float32)

    if T == target_length:
        return sequence

    if T > target_length:
        indices = np.linspace(0, T - 1, target_length, dtype=int)
        return sequence[indices]

    pad_len = target_length - T
    pad_shape = (pad_len,) + sequence.shape[1:]
    padding = np.zeros(pad_shape, dtype=sequence.dtype)
    return np.concatenate([sequence, padding], axis=0)


def preprocess_pose_sequence(
    raw_landmarks_sequence: np.ndarray,
    target_length: int = SEQUENCE_LENGTH,
    use_velocity: bool = USE_VELOCITY,
) -> np.ndarray:
    T = raw_landmarks_sequence.shape[0]

    if T == 0:
        dim_per_joint = 6 if use_velocity else 3
        total_features = NUM_LANDMARKS * dim_per_joint
        return np.zeros((target_length, total_features), dtype=np.float32)

    # 1. Khử rung pixel bằng bộ lọc thời gian
    smoothed_raw = smooth_landmarks(raw_landmarks_sequence, window_size=3)

    # 2. Chuẩn hóa tâm hông & tỷ lệ vai cho từng frame
    normalized_list = []
    for t in range(T):
        norm_pose = normalize_pose_frame(smoothed_raw[t])
        normalized_list.append(norm_pose)
    normalized_poses = np.array(normalized_list, dtype=np.float32)

    # 3. Tính vận tốc sạch (không bị nhiễu rung)
    if use_velocity:
        velocities = compute_velocity(normalized_poses)
        features = np.concatenate([normalized_poses, velocities], axis=-1)
    else:
        features = normalized_poses

    # 4. Flatten và chuẩn hóa độ dài về 60 frames
    flattened_features = features.reshape(T, -1)
    final_sequence = adjust_sequence_length(flattened_features, target_length=target_length)

    return final_sequence.astype(np.float32)