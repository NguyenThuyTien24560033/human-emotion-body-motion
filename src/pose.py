"""
Module trích xuất khung xương (Pose Landmarks) có cơ chế:
- Khóa cứng 1 mục tiêu duy nhất (Single-target continuity tracking)
- Lọc nhiễu nhảy cóc sang người khác (Outlier jump suppression)
- Tiết kiệm CPU (MediaPipe Lite + Auto-resize)
"""
from pathlib import Path
from typing import List
import cv2
import mediapipe as mp
import numpy as np

from src.config import (
    NUM_LANDMARKS,
    LANDMARK_DIMS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)


class PoseExtractor:
    """
    Lớp trích xuất Pose có cơ chế khóa mục tiêu cố định chống nhảy người.
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 0,
        min_detection_confidence: float = MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence: float = MIN_TRACKING_CONFIDENCE,
    ):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.previous_hip_center = None

    def extract_from_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        """Trích xuất 33 landmarks và lọc nhảy đối tượng."""
        h, w = frame_rgb.shape[:2]
        if w > 640:
            new_w = 640
            new_h = int(h * (640 / w))
            frame_rgb = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        results = self.pose.process(frame_rgb)

        if not results.pose_landmarks:
            return np.zeros((NUM_LANDMARKS, LANDMARK_DIMS), dtype=np.float32)

        landmarks = np.zeros((NUM_LANDMARKS, LANDMARK_DIMS), dtype=np.float32)
        for i, lm in enumerate(results.pose_landmarks.landmark):
            landmarks[i] = [lm.x, lm.y, lm.z, lm.visibility]

        # Kiểm tra tâm hông (Left hip: 23, Right hip: 24)
        current_hip_center = (landmarks[23, :2] + landmarks[24, :2]) / 2.0

        # Nếu đã có người ở frame trước, kiểm tra xem có bị nhảy cóc sang người khác không
        if self.previous_hip_center is not None:
            # Tính khoảng cách dịch chuyển của tâm người giữa 2 frame liên tiếp
            displacement = np.linalg.norm(current_hip_center - self.previous_hip_center)
            
            # Nếu tâm người đột ngột nhảy quá xa (trên 35% chiều rộng màn hình trong tích tắc 0.03s)
            # -> Chắc chắn là MediaPipe đã nhảy sang người khác! Ta bỏ qua bước nhảy này.
            if displacement > 0.35:
                # Giữ nguyên quán tính frame trước, không cho nhảy sang người thứ 2
                return np.zeros((NUM_LANDMARKS, LANDMARK_DIMS), dtype=np.float32)

        self.previous_hip_center = current_hip_center
        return landmarks

    def extract_from_video(
        self, 
        video_path: str | Path,
        frame_step: int = 2
    ) -> np.ndarray:
        path_str = str(video_path)
        cap = cv2.VideoCapture(path_str)

        if not cap.isOpened():
            return np.zeros((0, NUM_LANDMARKS, LANDMARK_DIMS), dtype=np.float32)

        sequence_landmarks = []
        frame_idx = 0
        self.previous_hip_center = None  # Reset lại cho mỗi video mới

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_step == 0:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                lm = self.extract_from_frame(frame_rgb)
                
                # Nếu frame bị bỏ do nhảy người, dùng lại frame gần nhất để chuỗi mượt mà
                if np.all(lm == 0) and len(sequence_landmarks) > 0:
                    lm = sequence_landmarks[-1].copy()
                    
                sequence_landmarks.append(lm)

            frame_idx += 1

        cap.release()

        if len(sequence_landmarks) == 0:
            return np.zeros((0, NUM_LANDMARKS, LANDMARK_DIMS), dtype=np.float32)

        return np.array(sequence_landmarks, dtype=np.float32)

    def close(self):
        self.pose.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()