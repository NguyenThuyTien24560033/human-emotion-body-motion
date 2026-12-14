"""
Module huấn luyện mô hình phân loại cảm xúc (Training Loop):
- Tự động nạp dữ liệu thật từ data/processed/dataset_manifest.json
- Chia tập theo Subject (người diễn) để chống rò rỉ dữ liệu
- Huấn luyện LSTM/GRU, lưu best checkpoint vào results/models/best_model_real.pth
"""
import sys
import json
from pathlib import Path
from typing import Dict, Any, Tuple, List

# Đảm bảo Python luôn nhận diện được package 'src'
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from src.config import (
    MODELS_DIR,
    RESULTS_DIR,
    PROCESSED_DATA_DIR,
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    RANDOM_SEED,
)
from src.model import get_model
from src.dataset import (
    split_dataset_by_subject,
    get_dataloaders,
)


def load_real_manifest(manifest_path: Path) -> List[Dict[str, Any]]:
    """Nạp danh sách các file .npy đã trích xuất từ dataset_manifest.json."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file manifest tại: {manifest_path}. "
            "Hãy chạy 'python -m src.extract_dataset' trước."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    # Đảm bảo file_path là đối tượng Path hợp lệ
    for r in records:
        r["file_path"] = Path(r["file_path"])

    return records


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
) -> Tuple[float, float]:
    """Huấn luyện mô hình qua 1 epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        logits = model(x_batch)
        loss = criterion(logits, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x_batch.size(0)
        _, preds = torch.max(logits, 1)
        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)

    epoch_loss = running_loss / total if total > 0 else 0.0
    epoch_acc = correct / total if total > 0 else 0.0
    return epoch_loss, epoch_acc


def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float]:
    """Đánh giá mô hình trên tập validation."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            logits = model(x_batch)
            loss = criterion(logits, y_batch)

            running_loss += loss.item() * x_batch.size(0)
            _, preds = torch.max(logits, 1)
            correct += (preds == y_batch).sum().item()
            total += y_batch.size(0)

    val_loss = running_loss / total if total > 0 else 0.0
    val_acc = correct / total if total > 0 else 0.0
    return val_loss, val_acc


def run_training(
    train_loader: DataLoader,
    val_loader: DataLoader,
    model_name: str = "lstm",
    num_epochs: int = 30,
    learning_rate: float = LEARNING_RATE,
    save_name: str = "best_model_real.pth",
) -> Dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n==================================================")
    print(f"Huấn luyện trên Dữ liệu thật: {model_name.upper()}")
    print(f"Thiết bị: {device} | Số epochs: {num_epochs}")
    print(f"==================================================\n")

    model = get_model(model_name).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    best_checkpoint_path = MODELS_DIR / save_name

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    for epoch in range(1, num_epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] "
            f"| Train Loss: {train_loss:.4f} - Train Acc: {train_acc*100:.1f}% "
            f"| Val Loss: {val_loss:.4f} - Val Acc: {val_acc*100:.1f}%",
            end="",
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "model_name": model_name,
                },
                best_checkpoint_path,
            )
            print("  --> [LƯU BEST MODEL]")
        else:
            print()

    # Lưu lịch sử
    history_path = RESULTS_DIR / f"history_{model_name}_real.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=4)

    print(f"\nHuấn luyện thành công!")
    print(f"Model checkpoint tốt nhất được lưu tại: {best_checkpoint_path}")
    return history


if __name__ == "__main__":
    torch.manual_seed(RANDOM_SEED)

    manifest_file = PROCESSED_DATA_DIR / "dataset_manifest.json"
    samples = load_real_manifest(manifest_file)
    print(f"Đã nạp {len(samples)} mẫu dữ liệu thực tế từ: {manifest_file}")

    train_s, val_s, test_s = split_dataset_by_subject(samples)
    print(f"Phân chia tập: Train={len(train_s)}, Val={len(val_s)}, Test={len(test_s)}")

    train_loader, val_loader, test_loader = get_dataloaders(
        train_s, val_s, test_s, batch_size=2
    )

    run_training(
        train_loader=train_loader,
        val_loader=val_loader,
        model_name="lstm",
        num_epochs=20,
        save_name="best_model_real.pth",
    )