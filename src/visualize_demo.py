"""
Module xuất Video trực quan hóa (Visualized Demo Output):
Vẽ khung xương (Skeleton) + Bảng HUD Cảm xúc và xuất file MP4 chuẩn H.264
mở được ngay trên Windows Media Player, QuickTime, Web browser...
"""
import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import torch
import numpy as np
import mediapipe as mp
import imageio

from src.config import (
    MODELS_DIR,
    RESULTS_DIR,
    EMOTION_LABELS,
    SEQUENCE_LENGTH,
    USE_VELOCITY,
)
from src.preprocessing import preprocess_pose_sequence
from src.model import get_model


EMOTION_COLORS = {
    "happy": (0, 255, 0),       # Xanh lá
    "sad": (255, 120, 0),       # Xanh dương
    "angry": (0, 0, 255),       # Đỏ
    "neutral": (220, 220, 220), # Xám bạc
}


def draw_hud(
    frame: np.ndarray,
    predicted_emotion: str,
    confidence: float,
    probabilities: dict,
) -> np.ndarray:
    """Vẽ bảng HUD thông số cảm xúc ở góc trên video."""
    h, w, _ = frame.shape
    overlay = frame.copy()

    box_w, box_h = min(340, w - 20), 180
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (25, 25, 25), -1)
    alpha = 0.7
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    main_color = EMOTION_COLORS.get(predicted_emotion, (0, 255, 255))
    cv2.putText(
        frame,
        "AI BODY MOTION ANALYSIS",
        (25, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (180, 180, 180),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"PREDICT: {predicted_emotion.upper()} ({confidence*100:.1f}%)",
        (25, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        main_color,
        2,
        cv2.LINE_AA,
    )

    start_y = 95
    for i, (emotion, prob) in enumerate(probabilities.items()):
        y_pos = start_y + i * 20
        cv2.putText(
            frame,
            f"{emotion:<7}:",
            (25, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1,
            cv2.LINE_AA,
        )
        bar_x = 95
        bar_max_w = 140
        cv2.rectangle(
            frame,
            (bar_x, y_pos - 10),
            (bar_x + bar_max_w, y_pos + 2),
            (70, 70, 70),
            1,
        )
        fill_w = int(prob * bar_max_w)
        c = EMOTION_COLORS.get(emotion, (255, 255, 255))
        cv2.rectangle(
            frame,
            (bar_x, y_pos - 10),
            (bar_x + fill_w, y_pos + 2),
            c,
            -1,
        )
        cv2.putText(
            frame,
            f"{prob*100:.0f}%",
            (bar_x + bar_max_w + 10, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    return frame


def create_visualized_video(
    video_path: str | Path,
    output_path: str | Path = None,
    checkpoint_path: str | Path = MODELS_DIR / "best_model_real.pth",
):
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Không tìm thấy video: {video_path}")

    if output_path is None:
        output_path = RESULTS_DIR / f"demo_visualized_{video_path.stem}.mp4"
    else:
        output_path = Path(output_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Nạp mô hình LSTM đã train
    model = get_model("lstm").to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # 2. Đọc video và trích xuất
    cap = cv2.VideoCapture(str(video_path))
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    target_w = 640
    target_h = int(orig_h * (target_w / orig_w))
    # Đảm bảo kích thước là số chẵn (yêu cầu của H.264)
    target_w = target_w if target_w % 2 == 0 else target_w + 1
    target_h = target_h if target_h % 2 == 0 else target_h + 1

    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    pose_model = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    print(f"\nĐang trực quan hóa video: {video_path.name}")
    print("Vui lòng đợi vài giây để hệ thống vẽ khung xương...")

    frames_cache = []
    raw_landmarks_buffer = []

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        frame_resized = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        frames_cache.append(frame_resized)

        frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        results = pose_model.process(frame_rgb)

        lm_frame = np.zeros((33, 4), dtype=np.float32)
        if results.pose_landmarks:
            for i, lm in enumerate(results.pose_landmarks.landmark):
                lm_frame[i] = [lm.x, lm.y, lm.z, lm.visibility]

        raw_landmarks_buffer.append(lm_frame)

    cap.release()
    pose_model.close()

    if len(raw_landmarks_buffer) == 0:
        print("[LỖI] Không thể đọc được frame nào!")
        return

    # 3. AI phân loại cảm xúc
    raw_np = np.array(raw_landmarks_buffer, dtype=np.float32)
    processed = preprocess_pose_sequence(raw_np, target_length=SEQUENCE_LENGTH, use_velocity=USE_VELOCITY)
    input_tensor = torch.from_numpy(processed).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    pred_idx = int(np.argmax(probs))
    pred_emotion = EMOTION_LABELS[pred_idx]
    confidence = float(probs[pred_idx])
    prob_dict = {EMOTION_LABELS[i]: float(probs[i]) for i in range(len(EMOTION_LABELS))}

    # 4. Vẽ khung xương và xuất ra bằng imageio (chuẩn H.264 tương thích 100% Windows)
    drawing_pose = mp_pose.Pose(static_image_mode=False, model_complexity=0)
    annotated_frames_rgb = []

    for frame in frames_cache:
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = drawing_pose.process(frame_rgb)

        if res.pose_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                res.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style(),
            )

        annotated_bgr = draw_hud(frame, pred_emotion, confidence, prob_dict)
        # Chuyển sang RGB để ghi file chuẩn
        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
        annotated_frames_rgb.append(annotated_rgb)

    drawing_pose.close()

    # Ghi file MP4 chuẩn H.264
    imageio.mimwrite(
        str(output_path),
        annotated_frames_rgb,
        fps=fps,
        codec="libx264",
        format="FFMPEG",
    )

    print("\n" + "=" * 60)
    print("      🎉 ĐÃ XUẤT VIDEO THÀNH PHẨM THÀNH CÔNG! 🎉")
    print("=" * 60)
    print(f"-> Cảm xúc AI dự đoán:  {pred_emotion.upper()} ({confidence*100:.1f}%)")
    print(f"-> Đường dẫn file video: {output_path}")
    print("-> Định dạng: MP4 H.264 (Mở được ngay trên Windows Media Player)")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, required=True, help="Đường dẫn file video đầu vào")
    parser.add_argument("--output", type=str, default=None, help="Đường dẫn file video đầu ra")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(MODELS_DIR / "best_model_real.pth"),
        help="Checkpoint mô hình đã train",
    )
    args = parser.parse_args()

    create_visualized_video(args.video, args.output, checkpoint_path=args.checkpoint)