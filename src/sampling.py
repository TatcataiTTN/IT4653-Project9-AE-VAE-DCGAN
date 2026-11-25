"""Lưu/nạp checkpoint và sinh ảnh từ AE, VAE, GAN, CVAE, CGAN (dùng chung cho đánh giá E2, E3, E6, E8).

Ảnh trả về luôn nằm trong [0, 1], dạng (N,C,H,W), để mọi mô hình đi qua cùng một quy trình đánh giá.

Sinh mẫu từ AE: AE không có phân phối tiên nghiệm, nên lấy z từ Gaussian khớp với phân bố latent của tập TRAIN
(trung bình và hiệp phương sai), đã được lưu trong checkpoint. Phải ghi rõ điều này trong báo cáo.

Mô hình có điều kiện (CVAE, CGAN): nhãn cân bằng `balanced_labels(n)` = 0,1,...,9,0,1,... nên mỗi lớp có số mẫu gần bằng nhau.
"""
import torch

from src.ae_vae.models import build_model

CONDITIONAL = ("CVAE", "CGAN")


def balanced_labels(n: int, device) -> torch.Tensor:
    return torch.arange(n, device=device) % 10


def fit_gaussian(z: torch.Tensor):
    """Trung bình và hiệp phương sai (cộng 1e-6*I cho ổn định) của z (N,d), tính bằng float64."""
    z = z.double()
    mean = z.mean(0)
    zc = z - mean
    cov = zc.T @ zc / (len(z) - 1) + 1e-6 * torch.eye(z.shape[1], dtype=torch.float64, device=z.device)
    return mean.float(), cov.float()


def sample_gaussian(mean, cov, n: int, gen: torch.Generator) -> torch.Tensor:
    L = torch.linalg.cholesky(cov.double()).float()
    eps = torch.randn(n, len(mean), generator=gen, device=mean.device)
    return mean + eps @ L.T


def save_checkpoint(path: str, model, kind: str, z_dim: int, config: dict, latent_stats=None) -> None:
    """`kind` in {AE, VAE, CVAE, GAN, CGAN}. Với GAN/CGAN, `model` là Generator (D không cần cho đánh giá)."""
    torch.save({"kind": kind, "z_dim": z_dim, "config": config, "state_dict": model.state_dict(),
                "latent_mean": None if latent_stats is None else latent_stats[0].cpu(),
                "latent_cov": None if latent_stats is None else latent_stats[1].cpu()}, path)


def load_checkpoint(path: str, device):
    """Trả về (kind, model ở chế độ eval, ckpt dict)."""
    ck = torch.load(path, map_location=device, weights_only=False)
    arch = ck["config"].get("arch", "mnist")
    if ck["kind"] in ("GAN", "CGAN"):
        from src.gan.models import Generator
        model = Generator(ck["z_dim"], use_bn=ck["config"].get("use_bn", True), arch=arch, n_classes=10 if ck["kind"] == "CGAN" else 0)
    else:
        model = build_model(ck["kind"], ck["z_dim"], arch)
    model.load_state_dict(ck["state_dict"])
    return ck["kind"], model.to(device).eval(), ck


@torch.no_grad()
def generate(kind: str, model, ck: dict, n: int, gen: torch.Generator, device, batch: int = 1000, labels: torch.Tensor = None) -> torch.Tensor:
    """Sinh n ảnh ([0,1]) từ mô hình đã nạp. Mô hình có điều kiện dùng `labels` (mặc định: nhãn cân bằng)."""
    z_dim = ck["z_dim"]
    if kind == "AE":
        z_all = sample_gaussian(ck["latent_mean"].to(device), ck["latent_cov"].to(device), n, gen)
    else:
        z_all = torch.randn(n, z_dim, generator=gen, device=device)
    if kind in CONDITIONAL and labels is None:
        labels = balanced_labels(n, device)
    out = []
    for i in range(0, n, batch):
        z = z_all[i:i + batch]
        y = None if labels is None else labels[i:i + batch].to(device)
        if kind in ("GAN", "CGAN"):
            out.append((model(z, y) + 1) / 2)                # Generator trả tanh [-1,1] -> [0,1]
        else:
            out.append(torch.sigmoid(model.decode(z, y)))
    return torch.cat(out).clamp(0, 1)
