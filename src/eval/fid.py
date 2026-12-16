"""Khoảng cách Fréchet (FID) giữa ảnh sinh và ảnh thật (vai D).

    FD(N(m1, S1), N(m2, S2)) = ||m1 - m2||^2 + Tr(S1 + S2 - 2 (S1 S2)^(1/2))

Với mỗi tập ảnh, lấy đặc trưng từ một mạng cố định, ước lượng trung bình m và hiệp phương sai S, rồi tính công thức trên.
Hai chỉ số dùng chung hàm này, chỉ khác bộ trích đặc trưng:
  * FID   : đặc trưng 2048 chiều của Inception-v3 (torchvision, huấn luyện trên ImageNet). Ảnh MNIST xám 28x28 phải nhân
            3 kênh và phóng lên 299x299. LƯU Ý TRUNG THỰC: đây là Inception của TORCHVISION chứ không phải bản TensorFlow
            gốc dùng cho FID công bố, nên số này chỉ so sánh TƯƠNG ĐỐI giữa các mô hình trong bài này, không so với số trên
            bài báo khác (Chong & Forsyth 2020 cũng cho thấy FID thiên lệch theo số mẫu: mọi mô hình phải dùng cùng số mẫu).
  * FD-MNIST (cột fid_clf): đặc trưng 128 chiều của bộ phân loại MNIST tự huấn luyện (src/eval/classifier.py). Chỉ số riêng
            của nhóm, gọi đúng tên "FD-MNIST", không gọi là FID.

Trọng số Inception: nạp từ file `inception_v3_google-0cc3c7bd.pth` (đường dẫn truyền vào, hoặc biến môi trường
BTL_INCEPTION_WEIGHTS, hoặc tìm trong /kaggle/input và ~/.cache/torch). Kaggle chạy offline nên file này phải đưa lên
dưới dạng dataset (xem 04_De-xuat-va-ke-hoach/Chia-viec-theo-tai-khoan-Kaggle.md mục 4).
"""
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

WEIGHTS_NAME = "inception_v3_google-0cc3c7bd.pth"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def find_inception_weights(path: str = None):
    cands = [path, os.environ.get("BTL_INCEPTION_WEIGHTS")]
    cands += glob.glob(f"/kaggle/input/**/{WEIGHTS_NAME}", recursive=True)
    cands += [os.path.expanduser(f"~/.cache/torch/hub/checkpoints/{WEIGHTS_NAME}")]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


class InceptionFeatures:
    """Inception-v3 (2048 chiều, sau avgpool). Đầu vào: ảnh [0,1] dạng (N,1,H,W) xám hoặc (N,3,H,W) RGB."""

    def __init__(self, weights_path: str, device):
        import torchvision
        # transform_input=True mô phỏng đúng cách torchvision dùng trọng số ImageNet đã huấn luyện
        net = torchvision.models.inception_v3(weights=None, aux_logits=True, transform_input=True, init_weights=False)
        net.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.fc = net.fc.to(device).eval()                       # giữ lớp phân loại 1000 lớp ImageNet để tính Inception Score
        net.fc = torch.nn.Identity()
        self.net = net.to(device).eval()
        self.device = device
        self.mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x01: torch.Tensor, batch: int = 100) -> torch.Tensor:
        feats = []
        for i in range(0, len(x01), batch):
            x = x01[i:i + batch].to(self.device)
            if x.shape[1] == 1:                                  # ảnh xám (MNIST) -> 3 kênh; ảnh RGB (CelebA) giữ nguyên
                x = x.repeat(1, 3, 1, 1)
            x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
            feats.append(self.net((x - self.mean) / self.std).float().cpu())
        return torch.cat(feats)

    @torch.no_grad()
    def probs_from_features(self, feats: torch.Tensor, batch: int = 2000) -> torch.Tensor:
        """Xác suất 1000 lớp ImageNet từ đặc trưng 2048 chiều (lớp fc gốc), dùng cho Inception Score."""
        return torch.cat([torch.softmax(self.fc(feats[i:i + batch].to(self.device)), 1).cpu() for i in range(0, len(feats), batch)])


@torch.no_grad()
def classifier_features(clf, x01: torch.Tensor, batch: int = 2000) -> torch.Tensor:
    clf.eval()
    return torch.cat([clf.features(x01[i:i + batch]).float().cpu() for i in range(0, len(x01), batch)])


def stats(feats: torch.Tensor):
    """Trung bình và hiệp phương sai (float64) của đặc trưng (N,d)."""
    f = feats.double().numpy()
    return f.mean(0), np.cov(f, rowvar=False)


def frechet_distance(m1, s1, m2, s2) -> float:
    """FD giữa hai Gaussian. Tính Tr((S1 S2)^(1/2)) bằng cách đối xứng hóa: với A = S1^(1/2) (S2) S1^(1/2) (đối xứng, nửa xác
    định dương) thì Tr((S1 S2)^(1/2)) = sum sqrt(eig(A)). Ổn định hơn scipy.linalg.sqrtm và nhanh hơn."""
    w1, v1 = np.linalg.eigh(s1)
    sqrt_s1 = (v1 * np.sqrt(np.clip(w1, 0, None))) @ v1.T
    a = sqrt_s1 @ s2 @ sqrt_s1
    eig = np.linalg.eigvalsh((a + a.T) / 2)
    tr_covmean = np.sqrt(np.clip(eig, 0, None)).sum()
    diff = m1 - m2
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * tr_covmean)


def fd_to_real(gen_feats: torch.Tensor, real_stats) -> float:
    m, s = stats(gen_feats)
    return frechet_distance(m, s, *real_stats)
