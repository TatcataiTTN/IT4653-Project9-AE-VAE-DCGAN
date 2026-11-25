"""Thí nghiệm E2: bản đồ không gian ẩn 2D và nội suy tuyến tính, AE đặt cạnh VAE (vai A).

Chỉ ĐÁNH GIÁ từ checkpoint của E1 (z=2 cho bản đồ, z=32 cho nội suy), không huấn luyện lại.
Nội suy: với hai ảnh x1, x2 lấy z1 = Enc(x1), z2 = Enc(x2) (VAE: dùng mu), rồi giải mã z(t) = (1-t) z1 + t z2, t = 0..1.
Giả thuyết H2 (chưa kiểm chứng): VAE cho không gian ẩn liên tục hơn nên ảnh dọc đường nội suy giống chữ số hơn.
Đo bằng độ tin cậy của bộ phân loại MNIST dọc đường (xác suất lớp lớn nhất): thấp = ảnh trung gian "không giống chữ số nào".
Ba số đo mỗi mô hình (trung bình trên các cặp ảnh):
    mean_conf   độ tin cậy trung bình dọc đường
    min_conf    độ tin cậy thấp nhất ở các bước TRONG ĐƯỜNG (bỏ hai đầu mút, vì hai đầu là ảnh thật được tái tạo)
    step_cv     hệ số biến thiên của khoảng cách L2 giữa hai ảnh liên tiếp: nhỏ = đường nội suy "đều bước" (số đo riêng của nhóm)
"""
import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@torch.no_grad()
def encode_mean(model, x: torch.Tensor, batch: int = 2000) -> torch.Tensor:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        e = model.encode(x[i:i + batch])
        out.append((e[0] if isinstance(e, tuple) else e).cpu())
    return torch.cat(out)


def choose_pairs(y: torch.Tensor, n_pairs: int = 8, seed: int = 0):
    """Chọn n_pairs cặp chỉ số ảnh test khác nhãn, cố định theo seed (cùng cặp cho AE và VAE, mọi seed huấn luyện)."""
    rng = np.random.RandomState(seed)
    yl = y.cpu().numpy()
    pairs, used = [], set()
    while len(pairs) < n_pairs:
        a, b = rng.randint(0, len(yl), 2)
        if yl[a] != yl[b] and (yl[a], yl[b]) not in used:
            used.add((yl[a], yl[b]))
            pairs.append((int(a), int(b)))
    return pairs


@torch.no_grad()
def interpolate(model, x1: torch.Tensor, x2: torch.Tensor, steps: int = 10) -> torch.Tensor:
    """Ảnh giải mã dọc đường nội suy: (steps, 1, 28, 28), t chia đều từ 0 đến 1 gồm cả hai đầu."""
    model.eval()
    z1, z2 = encode_mean(model, torch.stack([x1, x2]).to(next(model.parameters()).device))
    t = torch.linspace(0, 1, steps).view(-1, 1)
    z = ((1 - t) * z1 + t * z2).to(next(model.parameters()).device)
    return torch.sigmoid(model.decoder(z)).cpu()


@torch.no_grad()
def path_stats(clf, paths: torch.Tensor) -> dict:
    """`paths`: (P, steps, 1, 28, 28). Trả về mean_conf, min_conf, step_cv trung bình trên P cặp, và đường cong theo bước."""
    P, S = paths.shape[:2]
    dev = next(clf.parameters()).device
    probs = torch.softmax(clf(paths.reshape(P * S, 1, 28, 28).to(dev)), 1).max(1).values.view(P, S).cpu()
    d = (paths[:, 1:] - paths[:, :-1]).flatten(2).norm(dim=2)               # (P, S-1)
    cv = (d.std(1) / d.mean(1).clamp_min(1e-8))
    return {"mean_conf": float(probs.mean()), "min_conf": float(probs[:, 1:-1].min(1).values.mean()),
            "step_cv": float(cv.mean()), "conf_by_step": probs.mean(0).tolist()}


def latent_scatter(models: dict, x: torch.Tensor, y: torch.Tensor, path: str, n_points: int = 5000, seed: int = 0) -> None:
    """Hình bản đồ ẩn 2D: mỗi mô hình một ô, CÙNG tập điểm test, CÙNG giới hạn trục. `models`: {tên: mô hình z=2}."""
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(x), min(n_points, len(x)), replace=False)
    zs = {k: encode_mean(m, x[idx]).numpy() for k, m in models.items()}
    lim = max(np.abs(z).max() for z in zs.values()) * 1.05
    fig, axs = plt.subplots(1, len(zs), figsize=(4.2 * len(zs), 4), sharex=True, sharey=True)
    for ax, (name, z) in zip(np.atleast_1d(axs), zs.items()):
        sc = ax.scatter(z[:, 0], z[:, 1], c=y[idx].cpu().numpy(), cmap="tab10", s=3)
        ax.set_title(f"{name} (z=2), {len(idx)} ảnh test", fontsize=10)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
    fig.colorbar(sc, ax=np.atleast_1d(axs).tolist(), label="nhãn")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def interpolation_figure(models: dict, x: torch.Tensor, pairs, path: str, steps: int = 10, n_rows: int = 4) -> None:
    """Hình ghép: mỗi cặp ảnh hai hàng (AE rồi VAE) cùng bước nội suy. Chỉ vẽ n_rows cặp đầu để hình đọc được."""
    names = list(models)
    rows = pairs[:n_rows]
    fig, axs = plt.subplots(len(rows) * len(names), steps, figsize=(steps * 0.75, len(rows) * len(names) * 0.8))
    for r, (a, b) in enumerate(rows):
        for k, name in enumerate(names):
            imgs = interpolate(models[name], x[a], x[b], steps)
            for s in range(steps):
                ax = axs[r * len(names) + k, s]
                ax.imshow(imgs[s, 0], cmap="gray", vmin=0, vmax=1)
                ax.axis("off")
            axs[r * len(names) + k, 0].set_title(name, fontsize=7, loc="left")
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def interpolation_paths(model, x: torch.Tensor, pairs, steps: int = 10) -> torch.Tensor:
    return torch.stack([interpolate(model, x[a], x[b], steps) for a, b in pairs])
