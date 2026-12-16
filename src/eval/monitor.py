"""Theo dõi GAN trong lúc huấn luyện (E11, E13, E15): sinh ảnh từ một bộ nhiễu CỐ ĐỊNH rồi đo nhanh bằng bộ phân loại MNIST.

Mỗi lần gọi trả về: phân bố nhãn (hist, n_classes, entropy_bits, mean_conf) và FD-MNIST nhẹ (fd_light) so với thống kê
của tập test. Dùng n nhỏ (1 000 đến 2 000 ảnh) cho nhanh, nên fd_light chỉ để xem XU HƯỚNG theo thời gian, không so với FD-MNIST
đầy đủ 10 000 ảnh ở bảng kết quả (FD thiên lệch theo số mẫu). Nhiễu sinh bằng seed MONITOR_SEED riêng, không đụng tới bộ sinh số
ngẫu nhiên của vòng huấn luyện, nên bật hay tắt theo dõi không làm đổi kết quả huấn luyện.
"""
import torch

from src.data import make_generator
from src.eval.fid import classifier_features, fd_to_real
from src.eval.metrics import label_stats

MONITOR_SEED = 1234


class Monitor:
    def __init__(self, clf, real_clf_stats, z_dim: int, device, n: int = 2000, conditional: bool = False):
        self.clf, self.real, self.n = clf, real_clf_stats, n
        self.z = torch.randn(n, z_dim, generator=make_generator(MONITOR_SEED, device), device=device)
        self.y = (torch.arange(n, device=device) % 10) if conditional else None

    @torch.no_grad()
    def __call__(self, G) -> dict:
        imgs = torch.cat([(G(self.z[i:i + 1000], None if self.y is None else self.y[i:i + 1000]) + 1) / 2
                          for i in range(0, self.n, 1000)]).clamp(0, 1)
        out = label_stats(self.clf, imgs)
        out["fd_light"] = fd_to_real(classifier_features(self.clf, imgs), self.real)
        out["n_mon"] = self.n
        return out
