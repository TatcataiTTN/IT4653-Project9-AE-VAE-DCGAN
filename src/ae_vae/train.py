"""Huấn luyện và đo AE / VAE / CVAE (vai A).

Hàm mất mát (ảnh x trong [0,1], decoder cho logit, mô hình Bernoulli theo từng pixel):
    reconstruction  BCE(x, sigmoid(logit)) cộng trên mọi pixel (784 với MNIST, 12 288 với CelebA), trung bình theo batch
    KL              KL( N(mu, sigma^2) || N(0, I) ) = -1/2 * sum_j (1 + logvar_j - mu_j^2 - exp(logvar_j)), trung bình theo batch
    VAE / CVAE      loss = BCE + beta * KL           (beta = 1 là VAE chuẩn; -loss chính là ELBO)
    AE              loss = BCE
Lưu ý với CelebA: ảnh màu có giá trị liên tục trong [0,1], BCE với nhãn liên tục không phải log-likelihood đúng nghĩa
(chỉ là một hàm mất mát tái tạo hợp lý, phổ biến trong các bài hướng dẫn VAE); nêu rõ điều này khi báo cáo E6.

Chỉ số trên tập test (đo ở chế độ eval, không dùng dữ liệu test để chọn gì):
    recon_mse     MSE trung bình trên pixel, giải mã từ z = mu (xác định, không ngẫu nhiên) -> so sánh được giữa AE và VAE
    bce           BCE mỗi ảnh tại z được lấy mẫu từ q(z|x) (VAE) hoặc z = Enc(x) (AE).  bce + kl = -ELBO ước lượng (1 mẫu)
    kl            KL mỗi ảnh (chỉ VAE, CVAE)
    active_units  số chiều có Var_x[mu_j(x)] > 0.01 (Burda et al. 2016): chiều nào gần như không đổi theo x là chiều đã "sập"
Mô hình CVAE nhận nhãn y ở cả encoder và decoder; AE/VAE bỏ qua y (giao diện chung).
"""
import json
import math
import os
import time

import torch
import torch.nn.functional as F

from src.ae_vae.models import VARIATIONAL, build_model, count_params
from src.data import iterate_batches, make_generator
from src.hparams import make_optimizer, set_epoch_lr
from src.run_log import set_seed
from src.sampling import fit_gaussian, generate, save_checkpoint
from src.viz import save_grid

SNAPSHOT_EPOCHS = (1, 5, 10, 20, 30)
GRID_SEED = 2024          # cùng nhiễu cố định cho lưới ảnh của AE, VAE và GAN


def bce_loss(logits, x):
    """BCE cộng trên pixel, trung bình theo batch."""
    return F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / x.shape[0]


LOG_SIGMA_MIN = math.log(1e-3)       # sigma học được (E18) không xuống dưới 1e-3, tránh loss tiến về -vô cực


def recon_loss(logits, x, kind: str = "bce", log_sigma=None):
    """Hàm tái tạo (E18), cộng trên pixel, trung bình theo batch. Mọi kiểu đều dùng cùng giá trị trung bình sigmoid(logit) của
    decoder, nên cách sinh ảnh và các chỉ số đo (recon_mse, bce) không đổi; chỉ đổi giả định phân phối p(x|z):
        bce    Bernoulli: BCE(x, sigmoid(logit))                         (gốc, E1)
        mse    Gaussian sigma^2 = 1/2:  sum (x - mean)^2                 (cách viết "MSE cộng trên pixel" phổ biến)
        l1     Laplace b = 1:           sum |x - mean|
        gauss  Gaussian sigma chung học được: sum (x - mean)^2 / (2 sigma^2) + D log sigma   (bỏ hằng số D/2 log 2 pi)"""
    if kind == "bce":
        return bce_loss(logits, x)
    mean = torch.sigmoid(logits)
    b = x.shape[0]
    if kind == "mse":
        return (mean - x).pow(2).sum() / b
    if kind == "l1":
        return (mean - x).abs().sum() / b
    if kind == "gauss":
        ls = log_sigma.clamp(min=LOG_SIGMA_MIN)
        return ((mean - x).pow(2).sum() / b) * 0.5 * torch.exp(-2 * ls) + x[0].numel() * ls
    raise ValueError(f"hàm tái tạo không hợp lệ: {kind!r}")


def kl_divergence(mu, logvar):
    """KL(q(z|x) || N(0,I)) cộng trên chiều ẩn, trung bình theo batch. Luôn >= 0."""
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum() / mu.shape[0]


def vae_loss(logits, x, mu, logvar, beta: float = 1.0, free_bits: float = 0.0, recon: str = "bce", log_sigma=None):
    """Trả về (loss, tái tạo, kl). `recon` (E18): xem recon_loss; mặc định 'bce' giữ đúng công thức cũ. `free_bits` > 0 (E10): KL của mỗi chiều (trung bình theo batch) chỉ bị phạt khi vượt ngưỡng,
    loss dùng sum_j max(KL_j, free_bits); giá trị `kl` trả về vẫn là KL thật để ghi nhật ký."""
    bce = bce_loss(logits, x) if recon == "bce" else recon_loss(logits, x, recon, log_sigma)
    if free_bits <= 0:                                   # đúng công thức cũ (E1): giữ nguyên thứ tự phép tính để tái lập từng chữ số
        kl = kl_divergence(mu, logvar)
        return bce + beta * kl, bce, kl
    kl_dim = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean(0)
    kl = kl_dim.sum()
    return bce + beta * kl_dim.clamp(min=free_bits).sum(), bce, kl


def latent_stats_of(model, x_train):
    """Gaussian khớp lên mã của tập train (chỉ AE cần, để lấy mẫu sinh ảnh)."""
    model.eval()
    with torch.no_grad():
        z_tr = torch.cat([model.encode(x_train[i:i + 5000]) for i in range(0, len(x_train), 5000)])
    model.train()
    return fit_gaussian(z_tr)


def _save_mid(model, kind, z_dim, x_train, path, config):
    """Checkpoint giữa chừng (E12 theo epoch, E14 theo giây GPU)."""
    stats = latent_stats_of(model, x_train) if kind == "AE" else None
    save_checkpoint(path, model, kind, z_dim, config, latent_stats=stats)


@torch.no_grad()
def evaluate_recon(model, x: torch.Tensor, seed: int = 0, batch: int = 1000, y: torch.Tensor = None) -> dict:
    """Đo chỉ số tái tạo trên tập x (xem docstring đầu file). `y`: nhãn, chỉ CVAE dùng."""
    model.eval()
    variational = model.kind in VARIATIONAL
    gen = make_generator(seed, x.device)
    n_pix = x[0].numel()
    sq, bce, kl = 0.0, 0.0, 0.0
    mus = []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        yb = None if y is None else y[i:i + batch]
        if variational:
            mu, logvar = model.encode(xb, yb)
            eps = torch.randn(mu.shape, generator=gen, device=x.device)
            z_s = mu + torch.exp(0.5 * logvar) * eps
            bce += F.binary_cross_entropy_with_logits(model.decode(z_s, yb), xb, reduction="sum").item()
            kl += kl_divergence(mu, logvar).item() * len(xb)
        else:
            mu = model.encode(xb, yb)
            bce += F.binary_cross_entropy_with_logits(model.decode(mu, yb), xb, reduction="sum").item()
        sq += (torch.sigmoid(model.decode(mu, yb)) - xb).pow(2).sum().item()
        mus.append(mu)
    n = len(x)
    mu_all = torch.cat(mus)
    return {"recon_mse": sq / (n * n_pix), "bce": bce / n, "kl": (kl / n) if variational else None,
            "active_units": int((mu_all.var(0) > 0.01).sum()), "n": n}


@torch.no_grad()
def _snapshot(model, z_dim, x_train, out_dir, epoch, device):
    """Lưu lưới ảnh sinh ra với nhiễu cố định (cùng seed cho mọi mô hình) ở epoch hiện tại.
    CVAE: lưới 10x10, mỗi HÀNG là một lớp 0..9."""
    model.eval()
    ck = {"z_dim": z_dim}
    if model.kind == "AE":
        mean, cov = fit_gaussian(torch.cat([model.encode(x_train[i:i + 5000]) for i in range(0, len(x_train), 5000)]))
        ck.update(latent_mean=mean, latent_cov=cov)
    if model.kind == "CVAE":
        imgs = generate("CVAE", model, ck, 100, make_generator(GRID_SEED, device), device, labels=torch.arange(100, device=device) // 10)
        save_grid(imgs, os.path.join(out_dir, f"samples_epoch{epoch:02d}.png"), f"CVAE z={z_dim} epoch {epoch} (mỗi hàng một lớp)", ncols=10)
    else:
        imgs = generate(model.kind, model, ck, 64, make_generator(GRID_SEED, device), device)
        save_grid(imgs, os.path.join(out_dir, f"samples_epoch{epoch:02d}.png"), f"{model.kind} z={z_dim} epoch {epoch}")
    model.train()


def train_ae_vae(kind: str, z_dim: int, seed: int, data, epochs: int = 30, batch_size: int = 128, lr: float = 1e-3,
                 beta: float = 1.0, device=None, out_dir: str = None, snapshot_epochs=SNAPSHOT_EPOCHS, log=print,
                 arch: str = "mnist", optimizer: str = "adam", beta1: float = 0.9, weight_decay: float = 0.0, sched: str = None,
                 anneal_epochs: int = 0, free_bits: float = 0.0, ckpt_epochs=(), budget_s: float = 0.0, recon: str = "bce") -> dict:
    """Huấn luyện một AE, VAE hoặc CVAE. Nếu có `out_dir`: lưu model.pt, history.json và lưới ảnh theo epoch.
    `optimizer`, `beta1`, `weight_decay`, `sched` (E9): mặc định cho đúng Adam(lr) như E1, xem src/hparams.py.
    `recon` (E18): hàm tái tạo bce | mse | l1 | gauss (sigma chung học được, cùng bộ tối ưu và lr với mô hình).
    Đợt 2: `anneal_epochs`, `free_bits` (E10); `ckpt_epochs` lưu model_epXX.pt (E12); `budget_s` > 0 (E14): dừng khi tổng thời gian
    các bước cập nhật đạt budget_s giây, lưu model_bXXX.pt ở 1/8, 1/4, 1/2 và toàn bộ ngân sách. Mặc định giữ đúng hành vi cũ."""
    device = device or data.x_train.device
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)           # lưới ảnh theo epoch được ghi ngay trong lúc huấn luyện
    set_seed(seed, deterministic=True)
    model = build_model(kind, z_dim, arch).to(device)
    variational = kind in VARIATIONAL
    log_sigma = None
    params = list(model.parameters())
    if recon == "gauss":                              # khởi tạo sigma = 1; tham số nằm ngoài mô hình nên checkpoint giữ nguyên dạng
        log_sigma = torch.zeros((), device=device, requires_grad=True)
        params.append(log_sigma)
    opt = make_optimizer(params, optimizer, lr, beta1, weight_decay)
    gen = make_generator(seed, device)
    history, status, t0 = [], "ok", time.time()
    ck_cfg = {"seed": seed, "lr": lr, "beta": beta, "dataset": data.name, "arch": arch, "anneal_epochs": anneal_epochs, "free_bits": free_bits}
    steps_per_epoch = -(-len(data.x_train) // batch_size)
    clock = None
    if budget_s:
        from src.budget import BudgetClock, budget_marks
        clock = BudgetClock(budget_marks(budget_s), device)
    gstep, budget_log = 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        if sched:
            set_epoch_lr(opt, lr, epoch, epochs, sched)
        t_ep = time.time()
        sums, steps = torch.zeros(3, device=device), 0
        if clock:
            clock.start()
        for idx in iterate_batches(len(data.x_train), batch_size, gen, device):
            x, y = data.x_train[idx], data.y_train[idx]
            if variational:
                logits, mu, logvar = model(x, y)
                b_t = beta * min(1.0, gstep / (anneal_epochs * steps_per_epoch)) if anneal_epochs else beta
                loss, bce, kl = vae_loss(logits, x, mu, logvar, b_t, free_bits, recon, log_sigma)
            else:
                logits, _ = model(x, y)
                bce = bce_loss(logits, x) if recon == "bce" else recon_loss(logits, x, recon, log_sigma)
                loss, kl = bce, torch.zeros((), device=device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sums += torch.stack([loss.detach(), bce.detach(), kl.detach()])
            steps += 1
            gstep += 1
            if clock and gstep % 20 == 0:
                for mark in clock.crossed():
                    clock.pause()
                    if out_dir:
                        _save_mid(model, kind, z_dim, data.x_train, os.path.join(out_dir, f"model_b{int(mark):03d}.pt"),
                                  {**ck_cfg, "budget_mark_s": mark, "epoch": epoch, "step": gstep})
                    budget_log.append({"mark_s": mark, "epoch": epoch, "step": gstep})
                    clock.start()
                if clock.done():
                    break
        if clock:
            clock.pause()
        tr = (sums / max(steps, 1)).tolist()
        val = evaluate_recon(model, data.x_val, seed=0, y=data.y_val)
        history.append({"epoch": epoch, "train_loss": tr[0], "train_bce": tr[1], "train_kl": tr[2], "val_bce": val["bce"],
                        "val_kl": val["kl"], "val_mse": val["recon_mse"], "sec": time.time() - t_ep})
        if log_sigma is not None:
            history[-1]["sigma"] = float(log_sigma.detach().clamp(min=LOG_SIGMA_MIN).exp())
        if not all(map(lambda v: v == v and abs(v) != float("inf"), tr)):       # NaN hoặc inf
            status = "diverged"
            log(f"  [{kind} z={z_dim} s={seed}] loss không hữu hạn ở epoch {epoch}, dừng")
            break
        if out_dir and snapshot_epochs and epoch in snapshot_epochs:
            _snapshot(model, z_dim, data.x_train, out_dir, epoch, device)
        if out_dir and epoch in (ckpt_epochs or ()):
            _save_mid(model, kind, z_dim, data.x_train, os.path.join(out_dir, f"model_ep{epoch:02d}.pt"), {**ck_cfg, "epoch": epoch})
        if clock and clock.done():
            log(f"  [{kind} z={z_dim} s={seed}] hết ngân sách {budget_s:.0f}s GPU ở epoch {epoch} (bước {gstep})")
            break
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            log(f"  [{kind} z={z_dim} s={seed}] epoch {epoch:2d}/{epochs} loss={tr[0]:.2f} bce={tr[1]:.2f} kl={tr[2]:.2f} "
                f"val_mse={val['recon_mse']:.5f} ({time.time() - t_ep:.1f}s)")
    train_time = time.time() - t0
    test = evaluate_recon(model, data.x_test, seed=0, y=data.y_test)
    result = {"status": status, "train_time_s": train_time, "metrics": test, "history": history,
              "n_params": count_params(model), "epochs_done": len(history), "budget_log": budget_log,
              "update_time_s": clock.used if clock else None, "recon": recon,
              "sigma": float(log_sigma.detach().clamp(min=LOG_SIGMA_MIN).exp()) if log_sigma is not None else None}
    if out_dir:
        stats = None
        if kind == "AE" and status == "ok":
            model.eval()
            with torch.no_grad():
                z_tr = torch.cat([model.encode(data.x_train[i:i + 5000]) for i in range(0, len(data.x_train), 5000)])
            stats = fit_gaussian(z_tr)
        save_checkpoint(os.path.join(out_dir, "model.pt"), model, kind, z_dim,
                        {"seed": seed, "epochs": epochs, "batch_size": batch_size, "lr": lr, "beta": beta, "dataset": data.name, "arch": arch,
                         "optimizer": optimizer, "beta1": beta1, "weight_decay": weight_decay, "sched": sched,
                         "anneal_epochs": anneal_epochs, "free_bits": free_bits,
                         **({"recon": recon, "sigma": result["sigma"]} if recon != "bce" else {})},
                        latent_stats=stats)
        json.dump({"history": history, "test": test, "train_time_s": train_time, "n_params": result["n_params"], "budget_log": budget_log},
                  open(os.path.join(out_dir, "history.json"), "w"), indent=1)
    return result
