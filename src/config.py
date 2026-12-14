"""
Cấu hình tập trung cho toàn bộ dự án Human Emotion Recognition from Body Motion.
"""
from pathlib import Path

# Đường dẫn thư mục gốc và dữ liệu
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = RESULTS_DIR / "models"

# Đảm bảo các thư mục luôn tồn tại
for directory in [RAW_DATA_DIR, PROCESSED_DATA_DIR, RESULTS_DIR, MODELS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Cấu hình Pose Extraction (MediaPipe)
# MediaPipe Pose cung cấp 33 landmarks trên cơ thể người
NUM_LANDMARKS = 33
# Mỗi landmark có 4 giá trị: (x, y, z, visibility)
LANDMARK_DIMS = 4  
MODEL_COMPLEXITY = 1  # 0: Lite, 1: Full, 2: Heavy
MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# Cấu hình Temporal Sequence (Chuỗi thời gian)
# Chuẩn hóa độ dài mỗi video về một số lượng frame cố định
SEQUENCE_LENGTH = 60  

# Cấu hình Feature Engineering
# Dùng tọa độ vị trí (x, y, z) + vận tốc chuyển động (dx, dy, dz)
USE_VELOCITY = True
# Nếu dùng cả vị trí (3) và vận tốc (3) thì mỗi điểm có 6 đặc trưng
# Tổng số features đưa vào model mỗi frame = NUM_LANDMARKS * 6 (hoặc * 3 nếu chỉ dùng vị trí)
FEATURE_DIM_PER_JOINT = 6 if USE_VELOCITY else 3
INPUT_FEATURE_SIZE = NUM_LANDMARKS * FEATURE_DIM_PER_JOINT

# Danh sách nhãn cảm xúc cơ bản (có thể điều chỉnh tùy theo dataset)
EMOTION_LABELS = ["happy", "sad", "angry", "neutral"]
NUM_CLASSES = len(EMOTION_LABELS)

# Cấu hình huấn luyện mô hình (Training Hyperparameters)
BATCH_SIZE = 16
HIDDEN_SIZE = 128
NUM_LSTM_LAYERS = 2
DROPOUT = 0.3
LEARNING_RATE = 1e-3
NUM_EPOCHS = 50
RANDOM_SEED = 42