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
    --- thêm cho E10 đến E15 (đợt 2) ---
    anneal_10        (E10) KL annealing: beta tăng tuyến tính từ 0 tới beta trong 10 epoch đầu (Bowman et al. 2016)
    fb_0.5           (E10) free bits: KL của mỗi chiều ẩn không bị phạt dưới 0,5 nat (Kingma et al. 2016)
    gloss_sat        (E11, E13) loss G dạng BÃO HÒA: cực tiểu log(1 - D(G(z))) (Goodfellow 2014) thay cho dạng không bão hòa
    dsteps_5         (E11) cập nhật D ở mọi bước, cập nhật G mỗi 5 bước (D học nhiều gấp 5)
    bn_0             (E11, E13) bỏ BatchNorm ở cả G và D
    r1_10            (E11) phạt R1 trên ảnh thật với gamma = 10 (Mescheder et al. 2018)
    ckpt_1           (E12) lưu checkpoint ở các mốc epoch 1, 5, 10, 20, 30
    budget_200       (E14) dừng khi tổng thời gian của các bước cập nhật đạt 200 giây; lưu checkpoint ở 25, 50, 100, 200 giây
    mon_100          (E13) theo dõi mỗi 100 bước: phân bố nhãn, FD-MNIST nhẹ, chuẩn gradient, khung ảnh cho GIF
    --- thêm cho E17, E18 (đợt 2, phần của anh Tân và chị Tươi) ---
    dw_2             (E17) độ rộng D: số kênh mọi lớp Conv của D nhân với hệ số này (0.5: D yếu đi, 2: D mạnh lên)
    sn_1             (E17) chuẩn hóa phổ (spectral normalization, Miyato et al. 2018) mọi lớp Conv/Linear của D, THAY cho BatchNorm
                     của D (cách dùng của bài SN-GAN); G giữ nguyên
    recon_mse        (E18) hàm tái tạo của AE/VAE: bce (gốc, Bernoulli) | mse (tổng bình phương, Gaussian sigma^2 = 1/2)
                     | l1 (tổng trị tuyệt đối, Laplace b = 1) | gauss (Gaussian có sigma chung học được)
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
        "heldout": int, "ep": int, "z": int,
        "anneal": int, "fb": float, "gloss": str, "dsteps": int, "bn": int, "r1": float, "ckpt": int, "budget": float, "mon": int,
        "dw": float, "sn": int, "recon": str}
RECON_LOSSES = ("bce", "mse", "l1", "gauss")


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
    if "gloss" in out and out["gloss"] not in ("sat", "ns"):
        raise ValueError(f"gloss phải là 'sat' (bão hòa) hoặc 'ns' (không bão hòa), nhận {out['gloss']!r}")
    if "recon" in out and out["recon"] not in RECON_LOSSES:
        raise ValueError(f"recon phải thuộc {RECON_LOSSES}, nhận {out['recon']!r}")
    if "dw" in out and not out["dw"] > 0:
        raise ValueError(f"dw phải dương, nhận {out['dw']!r}")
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
