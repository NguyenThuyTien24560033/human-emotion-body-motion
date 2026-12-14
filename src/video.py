"""
Module xử lý và trích xuất khung hình từ video bằng OpenCV.
"""
from pathlib import Path
from typing import List, Tuple, Dict, Any
import cv2
import numpy as np


def get_video_info(video_path: str | Path) -> Dict[str, Any]:
    """
    Lấy thông tin siêu dữ liệu (metadata) của video.
    
    Args:
        video_path: Đường dẫn tới file video.
        
    Returns:
        Dict chứa: fps, total_frames, width, height, duration_seconds.
    """
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    
    if not cap.isOpened():
        raise FileNotFoundError(f"Không thể mở file video: {path_str}")
        
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    duration = total_frames / fps if fps > 0 else 0.0
    
    cap.release()
    
    return {
        "fps": fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_seconds": duration,
    }


def load_video_frames(
    video_path: str | Path, 
    to_rgb: bool = True
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """
    Đọc toàn bộ các khung hình (frames) từ video.
    
    Args:
        video_path: Đường dẫn tới file video.
        to_rgb: Mặc định True. OpenCV đọc ảnh dạng BGR, nhưng MediaPipe 
                và PyTorch đều yêu cầu hệ màu RGB, nên ta chuyển đổi luôn ở đây.
                
    Returns:
        Tuple gồm (danh sách các frame dạng np.ndarray, dict thông tin video).
    """
    path_str = str(video_path)
    cap = cv2.VideoCapture(path_str)
    
    if not cap.isOpened():
        raise FileNotFoundError(f"Không thể mở video: {path_str}")
        
    info = get_video_info(video_path)
    frames: List[np.ndarray] = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if to_rgb:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
        frames.append(frame)
        
    cap.release()
    
    return frames, info


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        test_video = sys.argv[1]
        try:
            frames, meta = load_video_frames(test_video)
            print(f"Đọc video thành công: {test_video}")
            print(f"FPS: {meta['fps']}, Tổng frame: {meta['total_frames']}")
            print(f"Độ phân giải: {meta['width']}x{meta['height']}")
            print(f"Shape frame đầu tiên: {frames[0].shape}")
        except Exception as e:
            print(f"Lỗi: {e}")
    else:
        print("Cách dùng để test: python src/video.py <đường_dẫn_tới_video.mp4>")