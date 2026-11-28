"""Huấn luyện DCGAN, các biến thể ablation của E4, và CGAN có điều kiện nhãn của E8 (vai B).

Trò chơi minimax (Goodfellow et al. 2014):  min_G max_D  E_x[log D(x)] + E_z[log(1 - D(G(z)))].
Cài đặt thực tế (mỗi bước):
    D: cực tiểu hóa   BCE(D(x), nhãn_thật) + BCE(D(G(z).detach()), 0)
    G: hàm mất mát KHÔNG BÃO HÒA  BCE(D(G(z)), 1)   (thay cho cực tiểu log(1-D(G(z))), vì cái sau cho gradient ~0
       lúc đầu khi D còn thắng áp đảo; xem Goodfellow 2014 mục 3)

Các biến thể (chỉ đổi MỘT thứ so với baseline, đúng nguyên tắc ablation):
    baseline          lr_D = lr_G = 2e-4, Adam beta1 = 0.5, có BatchNorm, nhãn thật = 1
    no_bn             bỏ BatchNorm ở cả G và D
    lr_d_1e-3         lr của D = 1e-3 (D học nhanh hơn G 5 lần)
    label_smooth_0.9  nhãn thật = 0.9 thay vì 1 (làm mượt một phía, Salimans et al. 2016)
    r1_gp             (đề xuất, chưa có trong kế hoạch chính thức) phạt gradient zero-centered trên dữ liệu thật:
                      loss_D += (gamma/2) * E_x ||grad_x D(x)||^2, gamma = 1  (Mescheder et al. 2018)

CGAN (E8): `conditional=True`. Mỗi mini-batch dùng nhãn của chính batch ảnh thật cho cả ảnh giả, nên D phải học
"ảnh này có đúng là chữ số y không" chứ không chỉ "ảnh này thật hay giả". Chỉ chạy với biến thể baseline.

Mỗi bước ghi loss_D, loss_G vào losses.csv (hỏng có thể chỉ thấy ở loss theo bước chứ không thấy ở trung bình epoch).
Lần chạy hỏng (loss không hữu hạn) được GHI NHẬN với status="diverged", không bị giấu.
"""
import json
import os
import time

import torch
import torch.nn.functional as F

from src.data import iterate_batches, make_generator
from src.gan.models import Discriminator, Generator, init_weights
from src.hparams import make_optimizer, set_epoch_lr
from src.run_log import set_seed
from src.sampling import save_checkpoint
from src.viz import save_grid

VARIANTS = {
    "baseline": {},
    "no_bn": {"use_bn": False},
    "lr_d_1e-3": {"lr_d": 1e-3},
    "label_smooth_0.9": {"real_label": 0.9},
    "r1_gp": {"r1_gamma": 1.0},
}
SNAPSHOT_EPOCHS = (1, 5, 10, 20, 30)
GRID_SEED = 2024          # cùng nhiễu cố định với lưới ảnh của AE/VAE


def variant_config(variant: str) -> dict:
    if variant not in VARIANTS:
        raise ValueError(f"biến thể phải thuộc {list(VARIANTS)}, nhận {variant!r}")
    cfg = {"use_bn": True, "lr_d": 2e-4, "real_label": 1.0, "r1_gamma": 0.0}
    cfg.update(VARIANTS[variant])
    return cfg


def train_dcgan(variant: str, z_dim: int, seed: int, data, epochs: int = 30, batch_size: int = 128, lr_g: float = 2e-4,
                beta1: float = 0.5, device=None, out_dir: str = None, snapshot_epochs=SNAPSHOT_EPOCHS, log=print,
                arch: str = "mnist", conditional: bool = False, optimizer: str = "adam", lr_d: float = None, sched: str = None) -> dict:
    """Huấn luyện một DCGAN/CGAN. Nếu có `out_dir`: lưu model.pt (Generator), losses.csv, history.json, lưới ảnh theo epoch.
    `optimizer`, `lr_d`, `sched` (E9): ghi đè cấu hình của biến thể; mặc định cho đúng Adam như E4, xem src/hparams.py."""
    cfg = variant_config(variant)
    if lr_d is not None:
        cfg["lr_d"] = lr_d
    cfg.update(optimizer=optimizer, lr_g=lr_g, beta1=beta1, sched=sched)
    device = device or data.x_train.device
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)           # lưới ảnh theo epoch được ghi ngay trong lúc huấn luyện
    set_seed(seed, deterministic=True)
    n_cls = 10 if conditional else 0
    G, D = Generator(z_dim, cfg["use_bn"], arch, n_cls).to(device), Discriminator(cfg["use_bn"], arch, n_cls).to(device)
    G.apply(init_weights)
    D.apply(init_weights)
    opt_g = make_optimizer(G.parameters(), optimizer, lr_g, beta1)
    opt_d = make_optimizer(D.parameters(), optimizer, cfg["lr_d"], beta1)
    bce = F.binary_cross_entropy_with_logits
    gen = make_generator(seed, device)
    n_grid = 100 if conditional else 64                              # CGAN: lưới 10x10, mỗi hàng một lớp
    fixed_z = torch.randn(n_grid, z_dim, generator=make_generator(GRID_SEED, device), device=device)
    fixed_y = torch.arange(n_grid, device=device) // 10 if conditional else None
    x_all = data.x_train * 2 - 1                                  # [0,1] -> [-1,1] cho khớp tanh
    step_losses, history, status, t0 = [], [], "ok", time.time()
    for epoch in range(1, epochs + 1):
        G.train()
        D.train()
        if sched:
            set_epoch_lr(opt_g, lr_g, epoch, epochs, sched)
            set_epoch_lr(opt_d, cfg["lr_d"], epoch, epochs, sched)
        t_ep = time.time()
        ep_d, ep_g = [], []
        for idx in iterate_batches(len(x_all), batch_size, gen, device):
            x = x_all[idx]
            y = data.y_train[idx] if conditional else None
            b = x.shape[0]
            if cfg["r1_gamma"] > 0:
                x = x.clone().requires_grad_(True)
            z = torch.randn(b, z_dim, generator=gen, device=device)
            fake = G(z, y)
            # --- bước D ---
            d_real = D(x, y)
            loss_d = bce(d_real, torch.full_like(d_real, cfg["real_label"])) + bce(D(fake.detach(), y), torch.zeros(b, device=device))
            if cfg["r1_gamma"] > 0:
                grad, = torch.autograd.grad(d_real.sum(), x, create_graph=True)
                loss_d = loss_d + 0.5 * cfg["r1_gamma"] * grad.pow(2).flatten(1).sum(1).mean()
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()
            # --- bước G (không bão hòa): muốn D coi ảnh giả là thật ---
            loss_g = bce(D(fake, y), torch.ones(b, device=device))
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()
            ep_d.append(loss_d.detach())
            ep_g.append(loss_g.detach())
        ld, lg = torch.stack(ep_d).cpu(), torch.stack(ep_g).cpu()          # chỉ đồng bộ GPU một lần mỗi epoch
        step_losses.append((ld, lg))
        history.append({"epoch": epoch, "loss_d": ld.mean().item(), "loss_g": lg.mean().item(), "sec": time.time() - t_ep})
        if not (torch.isfinite(ld).all() and torch.isfinite(lg).all()):
            status = "diverged"
            log(f"  [GAN {variant} s={seed}] loss không hữu hạn ở epoch {epoch}, dừng (ghi nhận là lần chạy hỏng)")
            break
        if out_dir and snapshot_epochs and epoch in snapshot_epochs:
            G.eval()
            with torch.no_grad():
                name = "CGAN (mỗi hàng một lớp)" if conditional else f"DCGAN {variant}"
                save_grid((G(fixed_z, fixed_y) + 1) / 2, os.path.join(out_dir, f"samples_epoch{epoch:02d}.png"),
                          f"{name} z={z_dim} epoch {epoch}", ncols=10 if conditional else 8)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            log(f"  [GAN {variant} s={seed}] epoch {epoch:2d}/{epochs} loss_D={history[-1]['loss_d']:.3f} loss_G={history[-1]['loss_g']:.3f} "
                f"({time.time() - t_ep:.1f}s)")
    train_time = time.time() - t0
    result = {"status": status, "train_time_s": train_time, "history": history, "epochs_done": len(history),
              "loss_d_last": history[-1]["loss_d"] if history else None, "loss_g_last": history[-1]["loss_g"] if history else None,
              "n_params_g": sum(p.numel() for p in G.parameters()), "n_params_d": sum(p.numel() for p in D.parameters()), "config": cfg}
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "losses.csv"), "w") as f:
            f.write("step,loss_d,loss_g\n")
            k = 0
            for ld, lg in step_losses:
                for a, b_ in zip(ld.tolist(), lg.tolist()):
                    f.write(f"{k},{a:.5f},{b_:.5f}\n")
                    k += 1
        save_checkpoint(os.path.join(out_dir, "model.pt"), G, "CGAN" if conditional else "GAN", z_dim,
                        {"seed": seed, "epochs": epochs, "batch_size": batch_size, "variant": variant, "dataset": data.name,
                         "arch": arch, **cfg})
        json.dump({"history": history, "train_time_s": train_time, "config": cfg, "status": status},
                  open(os.path.join(out_dir, "history.json"), "w"), indent=1)
    return result
