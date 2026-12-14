"""
Module trích xuất Pose hàng loạt từ video gốc (data/raw/) với cơ chế tiết kiệm tài nguyên CPU.
"""
import sys
from pathlib import Path
from typing import List, Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from tqdm import tqdm
import json

from src.config import (
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    EMOTION_LABELS,
    SEQUENCE_LENGTH,
    USE_VELOCITY,
)
from src.pose import PoseExtractor
from src.preprocessing import preprocess_pose_sequence


def extract_all_videos():
    raw_dir = Path(RAW_DATA_DIR)
    processed_dir = Path(PROCESSED_DATA_DIR)
    processed_dir.mkdir(parents=True, exist_ok=True)

    video_extensions = [".mp4", ".avi", ".mov", ".mkv"]
    all_videos: List[Path] = []
    for ext in video_extensions:
        all_videos.extend(raw_dir.rglob(f"*{ext}"))

    if len(all_videos) == 0:
        print(f"[CẢNH BÁO] Không tìm thấy video nào trong thư mục: {raw_dir}")
        return

    print(f"\nTìm thấy {len(all_videos)} video trong {raw_dir}.")
    print("Đang chạy trích xuất với chế độ MediaPipe Lite & Auto-Resize (siêu nhẹ cho CPU)...\n")

    metadata_records: List[Dict[str, Any]] = []

    # Khởi tạo extractor chế độ nhẹ (complexity=0)
    with PoseExtractor(model_complexity=0) as extractor:
        for video_path in tqdm(all_videos, desc="Xử lý video"):
            try:
                parent_name = video_path.parent.name.lower()
                emotion_label = None
                for label in EMOTION_LABELS:
                    if label in parent_name or label in video_path.stem.lower():
                        emotion_label = label
                        break

                if emotion_label is None:
                    continue

                label_idx = EMOTION_LABELS.index(emotion_label)
                parts = video_path.stem.split("_")
                subject_id = parts[0] if len(parts) > 1 else "actor"

                # Trích xuất với frame_step=2 (lấy 15-20 FPS)
                raw_poses = extractor.extract_from_video(video_path, frame_step=2)
                if len(raw_poses) == 0:
                    continue

                # Tiền xử lý
                processed_seq = preprocess_pose_sequence(
                    raw_poses,
                    target_length=SEQUENCE_LENGTH,
                    use_velocity=USE_VELOCITY,
                )

                # Lưu mảng .npy
                save_filename = f"{subject_id}_{emotion_label}_{video_path.stem}.npy"
                save_path = processed_dir / save_filename
                np.save(save_path, processed_seq)

                metadata_records.append({
                    "file_path": str(save_path),
                    "label": label_idx,
                    "subject_id": subject_id,
                    "emotion": emotion_label,
                    "original_video": str(video_path),
                })

            except Exception as e:
                print(f"\n[Lỗi {video_path.name}]: {e}")

    # Ghi manifest
    meta_file = processed_dir / "dataset_manifest.json"
    with open(meta_file, "w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=4)

    print(f"\nTrích xuất hoàn tất nhẹ nhàng!")
    print(f"- Đã xử lý xong: {len(metadata_records)}/{len(all_videos)} video.")
    print(f"- Dữ liệu .npy đã sẵn sàng trong: {processed_dir}")


if __name__ == "__main__":
    extract_all_videos()