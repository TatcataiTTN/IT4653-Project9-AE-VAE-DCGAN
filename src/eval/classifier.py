"""Bộ phân loại CNN nhỏ cho MNIST (vai D).

Dùng cho ba việc: (1) đếm phân bố nhãn của ảnh GAN sinh ra (phát hiện mode collapse), (2) đo độ tin cậy của phân loại dọc
đường nội suy (E2), (3) lấy đặc trưng 128 chiều để tính khoảng cách Fréchet riêng "FD-MNIST" (chỉ số phụ, KHÔNG phải FID chuẩn).

Huấn luyện một lần với seed 0 trên tập train và lưu lại; dùng cùng một bộ phân loại cho mọi mô hình để so sánh công bằng.
Mọi kết luận bằng bộ phân loại này kế thừa sai số của nó: nó phải được báo cáo độ chính xác trên tập test.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import iterate_batches, make_generator
from src.run_log import set_seed


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),       # (32,14,14)
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2),      # (64,7,7)
            nn.Flatten(),
        )
        self.fc = nn.Sequential(nn.Linear(64 * 7 * 7, 128), nn.ReLU())
        self.out = nn.Linear(128, 10)

    def features(self, x):
        """Đặc trưng 128 chiều (trước lớp cuối)."""
        return self.fc(self.conv(x))

    def forward(self, x):
        return self.out(self.features(x))


@torch.no_grad()
def accuracy(clf, x, y, batch=2000) -> float:
    clf.eval()
    ok = sum((clf(x[i:i + batch]).argmax(1) == y[i:i + batch]).sum().item() for i in range(0, len(x), batch))
    return ok / len(x)


def train_classifier(data, seed: int = 0, epochs: int = 5, batch_size: int = 128, lr: float = 1e-3, device=None, log=print):
    device = device or data.x_train.device
    set_seed(seed, deterministic=True)
    clf = Classifier().to(device)
    opt = torch.optim.Adam(clf.parameters(), lr)
    gen = make_generator(seed, device)
    for ep in range(1, epochs + 1):
        clf.train()
        for idx in iterate_batches(len(data.x_train), batch_size, gen, device):
            loss = F.cross_entropy(clf(data.x_train[idx]), data.y_train[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        log(f"  [classifier] epoch {ep}/{epochs} val_acc={accuracy(clf, data.x_val, data.y_val):.4f}")
    return clf.eval(), {"val_acc": accuracy(clf, data.x_val, data.y_val), "test_acc": accuracy(clf, data.x_test, data.y_test),
                        "epochs": epochs, "seed": seed}


def load_or_train(path: str, data, device=None, log=print):
    """Nạp bộ phân loại từ `path` nếu có, nếu không thì huấn luyện (seed 0) rồi lưu. Trả về (clf, thông tin)."""
    device = device or data.x_train.device
    if os.path.exists(path):
        ck = torch.load(path, map_location=device, weights_only=False)
        clf = Classifier().to(device)
        clf.load_state_dict(ck["state_dict"])
        return clf.eval(), ck["info"]
    clf, info = train_classifier(data, device=device, log=log)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"state_dict": clf.state_dict(), "info": info}, path)
    return clf, info
