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
import math
import os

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


# ------------------------------------------------------------------ E16: lerp so với slerp (phần của anh Long)
def choose_pairs_balanced(y: torch.Tensor, n_same: int = 50, n_diff: int = 50, seed: int = 2026):
    """n_same cặp cùng chữ số rồi n_diff cặp khác chữ số (chỉ số ảnh test), cố định theo seed, không lặp cặp."""
    rng = np.random.RandomState(seed)
    yl = y.cpu().numpy()
    by = {d: np.flatnonzero(yl == d) for d in range(10)}
    pairs, seen = [], set()
    while len(pairs) < n_same:
        a = int(rng.randint(len(yl)))
        b = int(rng.choice(by[yl[a]]))
        if a != b and (a, b) not in seen:
            seen.add((a, b))
            pairs.append((a, b))
    while len(pairs) < n_same + n_diff:
        a, b = (int(v) for v in rng.randint(0, len(yl), 2))
        if yl[a] != yl[b] and (a, b) not in seen:
            seen.add((a, b))
            pairs.append((a, b))
    return pairs


def _prior(model, ck, d, device):
    """Tiên nghiệm dùng để lấy mẫu: VAE N(0, I); AE Gaussian khớp với mã của tập train (lưu trong checkpoint).
    Trả về (m, L) với Sigma = L L^T; nội suy làm trong tọa độ đã chuẩn hóa u = L^{-1}(z - m)."""
    if ck.get("latent_mean") is not None:
        m = ck["latent_mean"].to(device).float()
        L = torch.linalg.cholesky(ck["latent_cov"].to(device).double()).float()
    else:
        m, L = torch.zeros(d, device=device), torch.eye(d, device=device)
    return m, L


def interp_u(u1: torch.Tensor, u2: torch.Tensor, t: torch.Tensor, method: str) -> torch.Tensor:
    """u1, u2: (P, d); t: (S,). Trả về (P, S, d).
    lerp:  (1-t) u1 + t u2.   slerp (White 2016): [sin((1-t) w) u1 + sin(t w) u2] / sin w, w = góc giữa u1 và u2;
    slerp giữ chuẩn của u gần với chuẩn hai đầu mút, trong khi lerp kéo chuẩn nhỏ lại ở giữa đường."""
    t = t.view(1, -1, 1)
    a, b = u1[:, None], u2[:, None]
    if method == "lerp":
        return (1 - t) * a + t * b
    if method != "slerp":
        raise ValueError(method)
    cos = (u1 * u2).sum(1) / (u1.norm(dim=1) * u2.norm(dim=1)).clamp_min(1e-12)
    w = torch.arccos(cos.clamp(-1 + 1e-7, 1 - 1e-7)).view(-1, 1, 1)
    sw = torch.sin(w)
    out = (torch.sin((1 - t) * w) * a + torch.sin(t * w) * b) / sw
    near = (sw.view(-1) < 1e-4)                         # hai đầu gần cùng hướng: slerp suy biến về lerp
    if near.any():
        out[near] = ((1 - t) * a + t * b)[near]
    return out


@torch.no_grad()
def interp_images(model, ck, x: torch.Tensor, pairs, method: str, steps: int = 11):
    """Ảnh dọc đường nội suy (P, S, 1, 28, 28) trên CPU và u dọc đường (P, S, d)."""
    dev = next(model.parameters()).device
    ia = torch.tensor([p[0] for p in pairs])
    ib = torch.tensor([p[1] for p in pairs])
    z1, z2 = encode_mean(model, x[ia].to(dev)).to(dev), encode_mean(model, x[ib].to(dev)).to(dev)
    m, L = _prior(model, ck, z1.shape[1], dev)
    Linv = torch.linalg.inv(L.double()).float()
    u1, u2 = (z1 - m) @ Linv.T, (z2 - m) @ Linv.T
    u = interp_u(u1, u2, torch.linspace(0, 1, steps, device=dev), method)
    z = m + u @ L.T
    P, S, d = z.shape
    imgs = torch.sigmoid(model.decode(z.reshape(P * S, d))).view(P, S, *x.shape[1:])
    return imgs.cpu(), u.cpu()


@torch.no_grad()
def interp_experiment(model, ck, clf, x: torch.Tensor, y: torch.Tensor, pairs, method: str, steps: int = 11) -> dict:
    """Số đo E16, trung bình trên các cặp (kèm tách cùng/khác chữ số):
        mean_conf, min_conf   độ tin cậy của bộ phân loại dọc đường (min chỉ xét bước bên trong)
        third_class_rate      tỉ lệ bước bên trong bị phân vào lớp KHÔNG phải nhãn của hai đầu mút ("chữ số thứ ba")
        path_len              tổng khoảng cách L2 giữa hai ảnh liên tiếp (độ dài đường đi trong không gian ảnh)
        step_cv               hệ số biến thiên của các bước đó (nhỏ = đều bước)
        logp                  log mật độ chuẩn hóa log N(u; 0, I) dọc đường; logp_drop = trung bình hai đầu trừ min bên trong
                              (âm với lerp: giữa đường chuẩn của u nhỏ lại nên mật độ CAO hơn, nhưng nằm ngoài "vỏ điển hình")
        unorm_dip             1 - min_bên_trong ||u|| / trung bình ||u|| hai đầu: lerp kéo u vào gần gốc, slerp thì không (White 2016)"""
    imgs, u = interp_images(model, ck, x, pairs, method, steps)
    P, S = imgs.shape[:2]
    dev = next(clf.parameters()).device
    pr = torch.softmax(clf(imgs.reshape(P * S, *imgs.shape[2:]).to(dev)), 1).cpu().view(P, S, -1)
    conf, pred = pr.max(2)
    ya = y.cpu()[torch.tensor([p[0] for p in pairs])].view(-1, 1)
    yb = y.cpu()[torch.tensor([p[1] for p in pairs])].view(-1, 1)
    third = ((pred != ya) & (pred != yb))[:, 1:-1].float().mean(1)
    dist = (imgs[:, 1:] - imgs[:, :-1]).flatten(2).norm(dim=2)
    d = u.shape[2]
    logp = -0.5 * u.pow(2).sum(2) - 0.5 * d * math.log(2 * math.pi)
    drop = 0.5 * (logp[:, 0] + logp[:, -1]) - logp[:, 1:-1].min(1).values
    un = u.norm(dim=2)
    dip = 1 - un[:, 1:-1].min(1).values / (0.5 * (un[:, 0] + un[:, -1])).clamp_min(1e-8)
    same = (ya == yb).view(-1)
    per = {"mean_conf": conf.mean(1), "min_conf": conf[:, 1:-1].min(1).values, "third_class_rate": third,
           "path_len": dist.sum(1), "step_cv": dist.std(1) / dist.mean(1).clamp_min(1e-8), "logp_drop": drop, "unorm_dip": dip}
    out = {k: float(v.mean()) for k, v in per.items()}
    for tag, mask in (("same", same), ("diff", ~same)):
        if mask.any():
            out.update({f"{k}_{tag}": float(v[mask].mean()) for k, v in per.items()})
    out.update(conf_by_step=conf.mean(0).tolist(), logp_by_step=logp.mean(0).tolist(), unorm_by_step=u.norm(dim=2).mean(0).tolist(),
               n_same=int(same.sum()), n_diff=int((~same).sum()))
    return out


def save_path_grid(model, ck, x: torch.Tensor, pairs, method: str, path: str, steps: int = 11) -> None:
    """Lưu ảnh nội suy của cặp cùng chữ số đầu tiên và cặp khác chữ số đầu tiên (PNG và .npy để ghép hình sau)."""
    from src.viz import save_grid
    import torch as _t
    sel = [pairs[0], pairs[len(pairs) // 2]]          # choose_pairs_balanced: nửa đầu cùng chữ số, nửa sau khác chữ số
    imgs, _ = interp_images(model, ck, x, sel, method, steps)
    np.save(path.replace(".png", ".npy"), imgs.numpy().astype(np.float16))
    save_grid(_t.cat([imgs[0], imgs[1]]), path, os.path.basename(path)[:-4], ncols=steps)
