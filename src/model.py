"""
Module định nghĩa kiến trúc mô hình học sâu phân loại cảm xúc từ chuỗi chuyển động cơ thể.
Hỗ trợ cả kiến trúc LSTM và GRU bằng PyTorch.
"""
import sys
from pathlib import Path

# Đảm bảo Python luôn nhận diện được package 'src'
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from src.config import (
    INPUT_FEATURE_SIZE,
    HIDDEN_SIZE,
    NUM_LSTM_LAYERS,
    NUM_CLASSES,
    DROPOUT,
)


class EmotionLSTM(nn.Module):
    """
    Mô hình phân loại chuỗi thời gian dựa trên LSTM (Long Short-Term Memory).
    """

    def __init__(
        self,
        input_size: int = INPUT_FEATURE_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LSTM_LAYERS,
        num_classes: int = NUM_CLASSES,
        dropout: float = DROPOUT,
    ):
        super(EmotionLSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_classes = num_classes

        # LSTM Layer
        # batch_first=True giúp đầu vào có dạng: (batch_size, seq_len, input_size)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Lớp Dropout chống quá khớp (overfitting)
        self.dropout = nn.Dropout(p=dropout)

        # Lớp phân loại Fully Connected
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass của mô hình.

        Args:
            x: Tensor đầu vào shape (batch_size, seq_len, input_size).

        Returns:
            Logits chưa qua softmax, shape (batch_size, num_classes).
        """
        # lstm_out shape: (batch_size, seq_len, hidden_size)
        # h_n shape: (num_layers, batch_size, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Lấy hidden state của bước thời gian cuối cùng: (batch_size, hidden_size)
        # lstm_out[:, -1, :] tương đương với trạng thái ở frame thứ 60
        last_time_step = lstm_out[:, -1, :]

        # Qua dropout và lớp tuyến tính
        out = self.dropout(last_time_step)
        logits = self.fc(out)

        return logits


class EmotionGRU(nn.Module):
    """
    Mô hình thay thế dựa trên GRU (Gated Recurrent Unit).
    Nhẹ hơn LSTM, ít tham số hơn, dùng để so sánh (experiment comparison).
    """

    def __init__(
        self,
        input_size: int = INPUT_FEATURE_SIZE,
        hidden_size: int = HIDDEN_SIZE,
        num_layers: int = NUM_LSTM_LAYERS,
        num_classes: int = NUM_CLASSES,
        dropout: float = DROPOUT,
    ):
        super(EmotionGRU, self).__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gru_out, h_n = self.gru(x)
        last_time_step = gru_out[:, -1, :]
        out = self.dropout(last_time_step)
        logits = self.fc(out)
        return logits


def get_model(model_name: str = "lstm", **kwargs) -> nn.Module:
    """
    Factory function khởi tạo mô hình theo tên.
    """
    name = model_name.lower()
    if name == "lstm":
        return EmotionLSTM(**kwargs)
    elif name == "gru":
        return EmotionGRU(**kwargs)
    else:
        raise ValueError(f"Không hỗ trợ mô hình: {model_name}. Chỉ chọn 'lstm' hoặc 'gru'.")


if __name__ == "__main__":
    # Test nhanh forward pass của mô hình
    batch_size = 4
    seq_len = 60
    features = INPUT_FEATURE_SIZE  # 198

    # Tạo batch dữ liệu ngẫu nhiên giả lập
    mock_input = torch.randn(batch_size, seq_len, features)

    # 1. Test LSTM
    lstm_model = get_model("lstm")
    lstm_output = lstm_model(mock_input)
    print("Test LSTM Model thành công!")
    print(f"Input shape:  {mock_input.shape} (batch={batch_size}, seq_len={seq_len}, features={features})")
    print(f"Output shape: {lstm_output.shape} (batch={batch_size}, classes={NUM_CLASSES})")
    
    # Đếm số lượng tham số
    total_params = sum(p.numel() for p in lstm_model.parameters() if p.requires_grad)
    print(f"Tổng số tham số có thể huấn luyện (Trainable Parameters): {total_params:,}")

    # 2. Test GRU
    gru_model = get_model("gru")
    gru_output = gru_model(mock_input)
    print("\nTest GRU Model thành công!")
    print(f"Output shape: {gru_output.shape}")