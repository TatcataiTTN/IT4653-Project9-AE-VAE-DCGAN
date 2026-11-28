"""Siêu tham số cho thí nghiệm khảo sát E9: đọc tên biến thể, tạo bộ tối ưu và lịch tốc độ học (vai C).

Mỗi biến thể của E9 đổi MỘT thứ so với cấu hình gốc (giống ablation của E4), ghi trong cột `variant` của kế hoạch:
    lr_3e-4          tốc độ học (AE/VAE: của cả mô hình; GAN: của cả G và D)
    lrg_1e-4         tốc độ học riêng của G          lrd_4e-4   tốc độ học riêng của D
    bs_64            kích thước batch
    beta_4           hệ số của KL trong VAE (beta-VAE, Higgins et al. 2017); beta = 1 là VAE chuẩn
    b1_0.9           beta1 của Adam (động lượng bậc một)
    opt_adamw        bộ tối ưu: adam | adamw | sgd | rmsprop
    wd_1e-4          weight decay
    sched_cos        lịch tốc độ học: cosine giảm dần về 0 theo epoch (mặc định: không đổi)
    heldout_3        (E7, E9) chữ số bị loại khỏi tập huấn luyện
    ep_60, z_100     chỉ là nhãn cho dễ đọc: số epoch và chiều ẩn vẫn lấy từ kế hoạch, bộ chạy kiểm hai nhãn này khớp với kế hoạch
Nhiều thay đổi ghép bằng dấu "+", ví dụ "lrg_1e-4+lrd_4e-4" (TTUR, Heusel et al. 2017). Số epoch và chiều ẩn lấy từ cột
`epochs`, `latent_dim` của kế hoạch, không đặt trong biến thể.

Cấu hình gốc (giữ đúng như E1 và E4, để mọi lượt cũ cho cùng số):
    AE/VAE: Adam(lr=1e-3, betas=(0.9, 0.999)), batch 128, beta = 1, không weight decay, không lịch
    GAN   : Adam(lr=2e-4, betas=(0.5, 0.999)) cho cả G và D, batch 128 (Radford et al. 2016)
"""
import math

import torch

OPTIMIZERS = ("adam", "adamw", "sgd", "rmsprop")
KEYS = {"lr": float, "lrg": float, "lrd": float, "bs": int, "beta": float, "b1": float, "opt": str, "wd": float, "sched": str,
        "heldout": int, "ep": int, "z": int}


def parse_variant(variant: str) -> dict:
    """'lrg_1e-4+lrd_4e-4' -> {'lrg': 1e-4, 'lrd': 4e-4}. Chuỗi rỗng hoặc 'baseline' -> {}. Khóa lạ báo lỗi."""
    out = {}
    if not variant or variant == "baseline":
        return out
    for part in variant.split("+"):
        key, sep, val = part.partition("_")
        if not sep or key not in KEYS:
            raise ValueError(f"biến thể không hiểu được: {part!r} (khóa hợp lệ: {sorted(KEYS)})")
        out[key] = KEYS[key](val)
    if "opt" in out and out["opt"] not in OPTIMIZERS:
        raise ValueError(f"bộ tối ưu phải thuộc {OPTIMIZERS}, nhận {out['opt']!r}")
    if "sched" in out and out["sched"] not in ("cos",):
        raise ValueError(f"lịch tốc độ học chỉ có 'cos', nhận {out['sched']!r}")
    return out


def make_optimizer(params, name: str = "adam", lr: float = 1e-3, beta1: float = 0.9, weight_decay: float = 0.0):
    """Bộ tối ưu theo tên. Với name='adam', beta1=0.9, weight_decay=0 thì giống hệt torch.optim.Adam(params, lr) mặc định.
    SGD dùng momentum 0,9 (giá trị thường dùng); RMSprop dùng alpha 0,99 (mặc định của PyTorch)."""
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, betas=(beta1, 0.999), weight_decay=weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, betas=(beta1, 0.999), weight_decay=weight_decay if weight_decay else 1e-2)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    if name == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, alpha=0.99, weight_decay=weight_decay)
    raise ValueError(f"bộ tối ưu phải thuộc {OPTIMIZERS}, nhận {name!r}")


def set_epoch_lr(optimizer, base_lr: float, epoch: int, epochs: int, sched: str = None) -> float:
    """Đặt tốc độ học cho epoch (đếm từ 1). sched=None: giữ base_lr. 'cos': base_lr * (1 + cos(pi * (epoch-1)/epochs)) / 2."""
    lr = base_lr if not sched else base_lr * 0.5 * (1 + math.cos(math.pi * (epoch - 1) / epochs))
    for g in optimizer.param_groups:
        g["lr"] = lr
    return lr
