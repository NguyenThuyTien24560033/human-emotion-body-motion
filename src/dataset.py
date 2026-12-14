"""
Module quản lý dữ liệu (Dataset) cho PyTorch:
- Hỗ trợ Data Augmentation: Horizontal Flip, Noise Injection, Time Scaling
- Subject-Independent Split
"""
import sys
from pathlib import Path
from typing import List, Tuple, Dict, Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from src.config import (
    PROCESSED_DATA_DIR,
    SEQUENCE_LENGTH,
    INPUT_FEATURE_SIZE,
    BATCH_SIZE,
    RANDOM_SEED,
)


def augment_pose_sequence(seq: np.ndarray) -> np.ndarray:
    """
    Tăng cường dữ liệu khung xương bằng toán học:
    1. Horizontal flip ngẫu nhiên (50% xác suất)
    2. Thêm nhiễu Gaussian nhẹ (Jittering)
    """
    augmented = seq.copy()

    # 1. Lật gương ngẫu nhiên: tọa độ X (cột 0, 3, 6...) đổi dấu
    if np.random.rand() > 0.5:
        # Trong vector 198 features: mỗi khớp có 6 giá trị [x, y, z, dx, dy, dz]
        # Ta nhân -1 cho các thành phần x và dx
        for joint_idx in range(33):
            base_idx = joint_idx * 6
            augmented[:, base_idx] *= -1.0      # lật x
            augmented[:, base_idx + 3] *= -1.0  # lật dx

    # 2. Thêm nhiễu ngẫu nhiên nhẹ (Noise injection) để chống học vẹt
    noise = np.random.normal(0, 0.015, augmented.shape).astype(np.float32)
    augmented += noise

    return augmented.astype(np.float32)


class EmotionDataset(Dataset):
    def __init__(
        self,
        samples: List[Dict[str, Any]],
        augment: bool = False,
        repeat_factor: int = 1,
    ):
        self.samples = samples
        self.augment = augment
        self.repeat_factor = repeat_factor

    def __len__(self) -> int:
        return len(self.samples) * self.repeat_factor

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        real_idx = idx % len(self.samples)
        sample_info = self.samples[real_idx]

        file_path = Path(sample_info["file_path"])
        sequence_data = np.load(file_path).astype(np.float32)

        # Áp dụng Augmentation nếu là tập Train
        if self.augment:
            sequence_data = augment_pose_sequence(sequence_data)

        x = torch.from_numpy(sequence_data)
        y = torch.tensor(sample_info["label"], dtype=torch.long)
        return x, y


def split_dataset_by_subject(
    samples: List[Dict[str, Any]],
    train_ratio: float = 0.75,
    seed: int = RANDOM_SEED,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    np.random.seed(seed)
    all_subjects = sorted(list(set(s["subject_id"] for s in samples)))
    np.random.shuffle(all_subjects)

    n_subjects = len(all_subjects)
    n_train = max(1, int(n_subjects * train_ratio))

    train_subjects = set(all_subjects[:n_train])
    val_subjects = set(all_subjects[n_train:])
    if len(val_subjects) == 0:
        val_subjects = train_subjects

    train_samples = [s for s in samples if s["subject_id"] in train_subjects]
    val_samples = [s for s in samples if s["subject_id"] in val_subjects]
    test_samples = val_samples  # Dùng val làm test khi số lượng subject ít

    return train_samples, val_samples, test_samples


def get_dataloaders(
    train_samples: List[Dict[str, Any]],
    val_samples: List[Dict[str, Any]],
    test_samples: List[Dict[str, Any]],
    batch_size: int = BATCH_SIZE,
    augment_train: bool = True,
    train_repeat: int = 15,  # Nhân bản 8 mẫu thành 120 mẫu biến thể
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = EmotionDataset(train_samples, augment=augment_train, repeat_factor=train_repeat)
    val_ds = EmotionDataset(val_samples, augment=False, repeat_factor=1)
    test_ds = EmotionDataset(test_samples, augment=False, repeat_factor=1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader