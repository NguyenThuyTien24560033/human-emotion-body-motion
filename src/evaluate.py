"""
Module đánh giá mô hình phân loại cảm xúc trên tập kiểm thử (Test Set):
- Nạp dữ liệu thật từ data/processed/dataset_manifest.json (Subject-Independent Split)
- Tính toán Accuracy, Macro Precision, Macro Recall, Macro F1
- Vẽ và lưu biểu đồ Ma trận nhầm lẫn (Confusion Matrix)
- Vẽ và lưu đường cong huấn luyện (Training Curve)
- Xuất file kết quả chi tiết metrics.json
"""
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional

# Đảm bảo Python luôn nhận diện được package 'src'
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
)
from torch.utils.data import DataLoader

from src.config import (
    MODELS_DIR,
    RESULTS_DIR,
    PROCESSED_DATA_DIR,
    EMOTION_LABELS,
    NUM_CLASSES,
)
from src.model import get_model
from src.dataset import EmotionDataset, split_dataset_by_subject
from src.train import load_real_manifest


def evaluate_model(
    model: torch.nn.Module,
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chạy suy luận trên toàn bộ tập test và thu thập nhãn thực tế cùng nhãn dự đoán."""
    model.eval()
    all_preds: List[int] = []
    all_targets: List[int] = []
    all_probs: List[np.ndarray] = []

    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            logits = model(x_batch)
            probs = torch.softmax(logits, dim=-1)

            preds = torch.argmax(probs, dim=-1)

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(y_batch.numpy().tolist())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_targets), np.array(all_preds), np.array(all_probs)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    save_path: Path,
):
    """Vẽ và lưu ma trận nhầm lẫn (Confusion Matrix) dạng ảnh."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        title="Confusion Matrix - Body Emotion Recognition",
        ylabel="True Label (Nhãn thực tế)",
        xlabel="Predicted Label (Nhãn dự đoán)",
    )

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Điền giá trị số vào từng ô
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ Confusion Matrix tại: {save_path}")


def plot_training_curves(history_path: Path, save_path: Path):
    """Vẽ biểu đồ Loss và Accuracy qua các Epochs từ file JSON."""
    if not history_path.exists():
        print(f"Không tìm thấy file lịch sử {history_path} để vẽ biểu đồ.")
        return

    with open(history_path, "r", encoding="utf-8") as f:
        history = json.load(f)

    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Đồ thị Loss
    ax1.plot(epochs, history["train_loss"], "b-o", label="Train Loss")
    ax1.plot(epochs, history["val_loss"], "r-o", label="Val Loss")
    ax1.set_title("Training & Validation Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True)

    # Đồ thị Accuracy
    ax2.plot(epochs, [a * 100 for a in history["train_acc"]], "b-o", label="Train Acc")
    ax2.plot(epochs, [a * 100 for a in history["val_acc"]], "r-o", label="Val Acc")
    ax2.set_title("Training & Validation Accuracy (%)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.legend()
    ax2.grid(True)

    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Đã lưu biểu đồ Training Curves tại: {save_path}")


def build_real_test_loader(batch_size: int = 2) -> DataLoader:
    """Nạp tập test thực tế từ dataset_manifest.json theo Subject-Independent Split."""
    manifest_file = PROCESSED_DATA_DIR / "dataset_manifest.json"
    samples = load_real_manifest(manifest_file)
    _, _, test_samples = split_dataset_by_subject(samples)

    if len(test_samples) == 0:
        raise ValueError("Tập test rỗng sau khi chia theo subject.")

    test_ds = EmotionDataset(test_samples, augment=False, repeat_factor=1)
    return DataLoader(test_ds, batch_size=batch_size, shuffle=False)


def run_evaluation(
    checkpoint_name: str = "best_model_real.pth",
    model_name: str = "lstm",
    test_loader: Optional[DataLoader] = None,
) -> Dict[str, Any]:
    """Hàm điều phối toàn bộ quá trình kiểm thử và trích xuất chỉ số."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = MODELS_DIR / checkpoint_name

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file checkpoint: {checkpoint_path}")

    if test_loader is None:
        test_loader = build_real_test_loader()

    # 1. Nạp mô hình và trọng số
    model = get_model(model_name).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    print(f"Đã nạp thành công checkpoint từ epoch {checkpoint.get('epoch', '?')}")

    # 2. Suy luận trên tập test
    y_true, y_pred, _ = evaluate_model(model, test_loader, device)

    # 3. Tính toán các chỉ số thống kê
    acc = accuracy_score(y_true, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))

    print("\n================ BÁO CÁO KẾT QUẢ ĐÁNH GIÁ (TEST SET) ================")
    print(f"Accuracy:        {acc * 100:.2f}%")
    print(f"Macro Precision: {precision * 100:.2f}%")
    print(f"Macro Recall:    {recall * 100:.2f}%")
    print(f"Macro F1-Score:  {f1 * 100:.2f}%")
    print("----------------------------------------------------------------------")
    print("Chi tiết từng lớp cảm xúc:")
    print(
        classification_report(
            y_true,
            y_pred,
            target_names=EMOTION_LABELS,
            labels=list(range(NUM_CLASSES)),
            zero_division=0,
        )
    )

    # 4. Lưu kết quả ra file JSON
    metrics = {
        "accuracy": float(acc),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "emotion_labels": EMOTION_LABELS,
    }
    metrics_file = RESULTS_DIR / "metrics.json"
    with open(metrics_file, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    print(f"Đã lưu các chỉ số vào file: {metrics_file}")

    # 5. Vẽ và xuất biểu đồ
    cm_path = RESULTS_DIR / "confusion_matrix.png"
    plot_confusion_matrix(cm, EMOTION_LABELS, cm_path)

    real_history_path = RESULTS_DIR / f"history_{model_name}_real.json"
    fallback_history_path = RESULTS_DIR / f"history_{model_name}.json"
    history_path = real_history_path if real_history_path.exists() else fallback_history_path

    curves_path = RESULTS_DIR / "training_curves.png"
    plot_training_curves(history_path, curves_path)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đánh giá mô hình nhận diện cảm xúc trên tập test.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="best_model_real.pth",
        help="Tên file checkpoint trong results/models/",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="lstm",
        choices=["lstm", "gru"],
        help="Kiến trúc mô hình (lstm hoặc gru)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size khi chạy đánh giá",
    )
    args = parser.parse_args()

    loader = build_real_test_loader(batch_size=args.batch_size)
    run_evaluation(
        checkpoint_name=args.checkpoint,
        model_name=args.model,
        test_loader=loader,
    )