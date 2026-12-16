"""Precision, recall, density, coverage giữa ảnh thật và ảnh sinh (Kynkäänniemi et al. 2019; Naeem et al. 2020).

FID gộp hai thứ vào một số: ảnh sinh có NÉT, giống thật không (fidelity) và có PHỦ hết sự đa dạng của dữ liệu không (coverage).
Bốn chỉ số này tách hai thứ đó ra, dùng k láng giềng gần nhất trong không gian đặc trưng (ở đây: 128 chiều của bộ phân loại MNIST):
    precision  tỉ lệ ảnh sinh rơi vào "vùng" của ảnh thật (hình cầu bán kính = khoảng cách tới láng giềng thứ k)      -> độ nét
    recall     tỉ lệ ảnh thật rơi vào vùng của ảnh sinh                                                          -> độ phủ
    density    như precision nhưng đếm số hình cầu chứa mỗi ảnh sinh (chia k), ít nhạy với ngoại lai
    coverage   tỉ lệ ảnh thật có ít nhất một ảnh sinh trong hình cầu của chính nó
"""
import torch


def _kth_radius(x: torch.Tensor, k: int, chunk: int = 2048) -> torch.Tensor:
    r = []
    for i in range(0, len(x), chunk):
        d = torch.cdist(x[i:i + chunk], x)
        r.append(d.kthvalue(k + 1, dim=1).values)            # +1: bỏ khoảng cách 0 tới chính nó
    return torch.cat(r)


def _within(a: torch.Tensor, b: torch.Tensor, rb: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Ma trận đếm: với mỗi điểm của a, số điểm j của b có ||a - b_j|| <= rb_j."""
    cnt = []
    for i in range(0, len(a), chunk):
        cnt.append((torch.cdist(a[i:i + chunk], b) <= rb[None, :]).sum(1))
    return torch.cat(cnt)


@torch.no_grad()
def prdc(real: torch.Tensor, fake: torch.Tensor, k: int = 5, device=None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    real, fake = real.float().to(device), fake.float().to(device)
    r_real, r_fake = _kth_radius(real, k), _kth_radius(fake, k)
    fake_in_real = _within(fake, real, r_real)               # số hình cầu thật chứa mỗi ảnh sinh
    real_in_fake = _within(real, fake, r_fake)
    nn_fake_to_real = []                                     # coverage: ảnh sinh gần nhất của mỗi ảnh thật có nằm trong hình cầu của ảnh thật đó không
    for i in range(0, len(real), 2048):
        nn_fake_to_real.append(torch.cdist(real[i:i + 2048], fake).min(1).values)
    nn_d = torch.cat(nn_fake_to_real)
    return {"precision": float((fake_in_real > 0).float().mean()), "recall": float((real_in_fake > 0).float().mean()),
            "density": float(fake_in_real.float().mean() / k), "coverage": float((nn_d <= r_real).float().mean()), "prdc_k": k}
