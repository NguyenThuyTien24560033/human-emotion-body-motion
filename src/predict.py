"""
Module suy luận cuối (End-to-End Prediction):
Nhận đầu vào là 1 file video (.mp4, .avi, .mov)
-> Trích xuất pose -> Chuẩn hóa & Vận tốc -> Nạp qua LSTM -> Trả về cảm xúc dự đoán và xác suất.
"""
import sys
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple

# Đảm bảo Python luôn nhận diện được package 'src'
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np

from src.config import (
    MODELS_DIR,
    EMOTION_LABELS,
    SEQUENCE_LENGTH,
    USE_VELOCITY,
)
from src.pose import PoseExtractor
from src.preprocessing import preprocess_pose_sequence
from src.model import get_model


class EmotionPredictor:
    """
    Pipeline dự đoán cảm xúc hoàn chỉnh từ một file video.
    """

    def __init__(
        self,
        checkpoint_path: str | Path = MODELS_DIR / "mock_best_lstm.pth",
        model_name: str = "lstm",
        device: str = None,
    ):
        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.checkpoint_path = Path(checkpoint_path)

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Không tìm thấy file checkpoint: {self.checkpoint_path}. "
                "Hãy chạy huấn luyện (train.py) trước khi dự đoán."
            )

        # 1. Khởi tạo mô hình và nạp trọng số
        self.model = get_model(model_name).to(self.device)
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        # 2. Khởi tạo MediaPipe Pose Extractor
        self.pose_extractor = PoseExtractor()

    def predict_video(self, video_path: str | Path) -> Dict[str, Any]:
        """
        Dự đoán cảm xúc cho một file video.

        Args:
            video_path: Đường dẫn file video.

        Returns:
            Dict chứa: predicted_emotion, confidence, all_probabilities.
        """
        video_path = Path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"File video không tồn tại: {video_path}")

        print(f"\n[1/3] Đang đọc video và trích xuất Pose bằng MediaPipe...")
        raw_poses = self.pose_extractor.extract_from_video(video_path)

        if len(raw_poses) == 0:
            raise ValueError(f"Không thể đọc được frame nào từ video: {video_path}")

        print(f"      -> Trích xuất thành công {len(raw_poses)} frames.")

        print(f"[2/3] Đang chuẩn hóa tọa độ & tính toán vector vận tốc chuyển động...")
        processed_sequence = preprocess_pose_sequence(
            raw_poses,
            target_length=SEQUENCE_LENGTH,
            use_velocity=USE_VELOCITY,
        )
        # processed_sequence shape: (60, 198)

        print(f"[3/3] Đang nạp chuỗi thời gian vào mạng LSTM để phân loại...")
        # Thêm chiều batch: (1, 60, 198)
        input_tensor = (
            torch.from_numpy(processed_sequence)
            .unsqueeze(0)
            .to(self.device)
        )

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        pred_idx = int(np.argmax(probs))
        pred_emotion = EMOTION_LABELS[pred_idx]
        confidence = float(probs[pred_idx])

        # Bảng xác suất chi tiết từng cảm xúc
        prob_dict = {
            emotion: float(probs[i])
            for i, emotion in enumerate(EMOTION_LABELS)
        }

        return {
            "predicted_emotion": pred_emotion,
            "confidence": confidence,
            "probabilities": prob_dict,
            "total_frames_processed": len(raw_poses),
        }

    def close(self):
        self.pose_extractor.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def main():
    parser = argparse.ArgumentParser(
        description="Dự đoán cảm xúc từ chuỗi chuyển động cơ thể trong video (Human Body Motion to Emotion)."
    )
    parser.add_argument(
        "--video",
        type=str,
        required=True,
        help="Đường dẫn tới file video (.mp4, .avi, .mov)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(MODELS_DIR / "mock_best_lstm.pth"),
        help="Đường dẫn tới file checkpoint model (.pth)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="lstm",
        choices=["lstm", "gru"],
        help="Loại kiến trúc mô hình (lstm hoặc gru)",
    )

    args = parser.parse_args()

    try:
        with EmotionPredictor(checkpoint_path=args.checkpoint, model_name=args.model) as predictor:
            result = predictor.predict_video(args.video)

            print("\n" + "=" * 50)
            print("         KẾT QUẢ DỰ ĐOÁN CẢM XÚC")
            print("=" * 50)
            print(f"Cảm xúc dự đoán:  {result['predicted_emotion'].upper()}")
            print(f"Độ tin cậy:       {result['confidence'] * 100:.2f}%\n")
            print("Xác suất chi tiết từng lớp cảm xúc:")
            for emotion, prob in result["probabilities"].items():
                bar = "█" * int(prob * 30)
                print(f"  - {emotion:<10}: {prob * 100:6.2f}%  {bar}")
            print("=" * 50)

    except Exception as e:
        print(f"\n[LỖI]: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()