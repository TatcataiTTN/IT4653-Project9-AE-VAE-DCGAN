# -*- coding: utf-8 -*-
"""Hình kết quả chi tiết cho báo cáo (PDF) và slide bảo vệ (PNG), vẽ từ results/ và nhật ký của repo. Không gõ số tay:
mọi con số dùng trong lời giải thích được ghi ra out/so_lieu.json (cho slide) và out/so_lieu.tex (macro \\kq... cho báo cáo).

    python3 ve_hinh.py                       # đọc results/ ở gốc repo (lên ba cấp)
    BTL_DATA_DIR=/đường/dẫn python3 ve_hinh.py   # thêm hình dữ liệu thật: thư mục có mnist/ và fashion/ chứa t10k-*-ubyte.gz

Ảnh lưới (samples_epochXX.png) là ảnh do mô hình SINH ra trong lúc huấn luyện (seed 0, cùng nhiễu cố định), không phải ảnh dữ liệu.
"""
import gzip
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("BTL_REPO") or os.path.normpath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(REPO, "results")
OUT = os.path.join(HERE, "out")
os.makedirs(os.path.join(OUT, "png"), exist_ok=True)
os.makedirs(os.path.join(OUT, "pdf"), exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.formatter.use_locale": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
COL = {"AE": "#3F78B8", "VAE": "#7557B0", "DCGAN": "#C0443F", "CVAE": "#7557B0", "CGAN": "#C0443F"}
ZS = (2, 8, 32, 128)
ZCOL = {2: "#9ecae1", 8: "#4292c6", 32: "#08519c", 128: "#08306b"}
SEEDS = (0, 1, 2)
VARS = ["baseline", "no_bn", "lr_d_1e-3", "label_smooth_0.9"]
VNAME = {"baseline": "baseline", "no_bn": "bỏ BatchNorm", "lr_d_1e-3": "lr của D = 10⁻³", "label_smooth_0.9": "nhãn thật 0,9"}
SO = {}                                    # số dùng trong lời giải thích


def vn(x, nd=3):
    """Số kiểu Việt Nam: dấu phẩy thập phân."""
    return f"{x:.{nd}f}".replace(".", ",")


def save(fig, name):
    fig.savefig(os.path.join(OUT, "pdf", name + ".pdf"))
    fig.savefig(os.path.join(OUT, "png", name + ".png"), dpi=200)
    plt.close(fig)
    print("  hình", name)


def hist(run):
    p = os.path.join(RES, run, "history.json")
    return json.load(open(p)) if os.path.exists(p) else None


def grid(run, epoch, rows=None, cols=None):
    """Ảnh lưới 8×8 của run ở epoch; bỏ dòng tiêu đề phía trên; lấy rows×cols ô góc trên trái nếu cần."""
    p = os.path.join(RES, run, f"samples_epoch{epoch:02d}.png")
    if not os.path.exists(p):
        return None
    im = np.asarray(Image.open(p).convert("RGB"))
    h, w = im.shape[:2]
    im = im[h - w:, :, :]
    if rows or cols:
        # cắt đúng ở khe trắng giữa các ô: tìm các dải hàng/cột gần như trắng hoàn toàn
        def cut(profile, k):
            white = profile > 235
            starts = [i for i in range(1, len(white)) if white[i] and not white[i - 1]]
            return starts[k - 1] if k and k <= len(starts) else len(profile)
        g = im.mean(2)
        im = im[: cut(g.mean(1), rows), : cut(g.mean(0), cols), :]
    return im


def show(ax, im, title=None):
    ax.imshow(im)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)


def band(ax, xs, arr, color, label, ls="-"):
    arr = np.array(arr, dtype=float)
    m, s = arr.mean(0), arr.std(0)
    ax.plot(xs, m, ls, color=color, lw=1.6, label=label)
    if len(arr) > 1:
        ax.fill_between(xs, m - s, m + s, color=color, alpha=0.18, lw=0)
    return m


# ------------------------------------------------------------------------------------------------ F01 dữ liệu thật
def f_du_lieu():
    root = os.environ.get("BTL_DATA_DIR")
    if not root or not os.path.exists(os.path.join(root, "mnist", "t10k-images-idx3-ubyte.gz")):
        print("  (bỏ qua F01: chưa đặt BTL_DATA_DIR)")
        return

    def load(d):
        x = np.frombuffer(gzip.open(os.path.join(root, d, "t10k-images-idx3-ubyte.gz")).read(), np.uint8, offset=16).reshape(-1, 28, 28)
        y = np.frombuffer(gzip.open(os.path.join(root, d, "t10k-labels-idx1-ubyte.gz")).read(), np.uint8, offset=8)
        return x, y
    fashion_names = ["áo phông", "quần", "áo len", "váy", "áo khoác", "dép quai", "sơ mi", "giày thể thao", "túi", "bốt"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3))
    for ax, (d, names, title) in zip(axes, [("mnist", [str(i) for i in range(10)], "MNIST (tập test)"),
                                            ("fashion", fashion_names, "Fashion-MNIST (tập test)")]):
        x, y = load(d)
        rows = []
        for c in range(10):
            idx = np.where(y == c)[0][:8]
            rows.append(np.concatenate([np.pad(x[i], 1, constant_values=255) for i in idx], 1))
        ax.imshow(255 - np.concatenate(rows, 0), cmap="gray")
        ax.set_yticks([30 * c + 15 for c in range(10)]); ax.set_yticklabels(names, fontsize=7)
        ax.set_xticks([]); ax.set_title(title)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.tight_layout()
    save(fig, "F01_du_lieu")


# ------------------------------------------------------------------------------------------------ F02, F03 đường học E1
def f_hoc_e1():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
    for ax, model in zip(axes, ("AE", "VAE")):
        for z in ZS:
            hs = [hist(f"E1-{model}-z{z}-s{s}") for s in SEEDS]
            arr = [[e["val_mse"] for e in h["history"]] for h in hs if h]
            xs = np.arange(1, len(arr[0]) + 1)
            m = band(ax, xs, arr, ZCOL[z], f"z = {z}")
            SO[f"e1_{model}_z{z}_valmse_ep20"] = float(m[19]); SO[f"e1_{model}_z{z}_valmse_ep30"] = float(m[-1])
        ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_title(f"{model}: sai số tái tạo trên tập kiểm định")
        ax.grid(alpha=0.25, which="both")
    axes[0].set_ylabel("MSE/pixel (log)"); axes[1].legend(ncol=2, loc="upper right")
    fig.tight_layout()
    save(fig, "F02_hoc_e1")
    for model in ("AE", "VAE"):
        a, b = SO[f"e1_{model}_z32_valmse_ep20"], SO[f"e1_{model}_z32_valmse_ep30"]
        SO[f"e1_{model}_z32_giam_20_30_pct"] = 100 * (a - b) / a

    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3))
    for z in ZS:
        hs = [hist(f"E1-VAE-z{z}-s{s}") for s in SEEDS]
        xs = np.arange(1, 31)
        mb = band(axes[0], xs, [[e["val_bce"] for e in h["history"]] for h in hs], ZCOL[z], f"z = {z}")
        mk = band(axes[1], xs, [[e["val_kl"] for e in h["history"]] for h in hs], ZCOL[z], f"z = {z}")
        band(axes[2], xs, [[e["val_bce"] + e["val_kl"] for e in h["history"]] for h in hs], ZCOL[z], f"z = {z}")
        SO[f"e1_VAE_z{z}_kl_ep30"] = float(mk[-1]); SO[f"e1_VAE_z{z}_bce_ep30"] = float(mb[-1])
    for ax, t in zip(axes, ("BCE (tái tạo)", "KL (nat/ảnh)", "−ELBO = BCE + KL")):
        ax.set_title(f"VAE: {t}"); ax.set_xlabel("epoch"); ax.grid(alpha=0.25)
    axes[0].set_ylim(top=140); axes[2].set_ylim(top=160); axes[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "F03_vae_bce_kl")


# ------------------------------------------------------------------------------------------------ F04 ảnh sinh theo z, F05 theo epoch
def f_anh_sinh():
    fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.5))
    for r, model in enumerate(("AE", "VAE")):
        for c, z in enumerate(ZS):
            show(axes[r, c], grid(f"E1-{model}-z{z}-s0", 30, 5, 5), f"{model}, z = {z}")
    fig.tight_layout(pad=0.4)
    save(fig, "F04_anh_sinh_theo_z")

    eps = (1, 5, 10, 20, 30)
    fig, axes = plt.subplots(3, 5, figsize=(6.3, 4.0))
    for r, (run, lab) in enumerate((("E1-AE-z32-s0", "AE"), ("E1-VAE-z32-s0", "VAE"), ("E4-DCGAN-z32-baseline-s0", "DCGAN"))):
        for c, e in enumerate(eps):
            show(axes[r, c], grid(run, e, 4, 4), f"epoch {e}" if r == 0 else None)
        axes[r, 0].set_ylabel(lab, fontsize=10, color=COL[lab]); axes[r, 0].yaxis.set_visible(True); axes[r, 0].set_yticks([])
    fig.tight_layout(pad=0.4)
    save(fig, "F05_anh_sinh_theo_epoch")


# ------------------------------------------------------------------------------------------------ F06 nội suy, F07 bản đồ ẩn
def f_e2():
    st = json.load(open(os.path.join(RES, "E2", "e2_stats.json")))["stats"]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5))
    xs = np.arange(10)
    for model in ("AE", "VAE"):
        arr = [st[f"{model}-z32-s{s}"]["conf_by_step"] for s in SEEDS if f"{model}-z32-s{s}" in st]
        band(axes[0], xs, arr, COL[model], model)
        SO[f"e2_{model}_tin_cay_giua"] = float(np.mean([a[4:6] for a in arr]))
        mins = [st[f"{model}-z32-s{s}"]["min_conf"] for s in SEEDS]
        means = [st[f"{model}-z32-s{s}"]["mean_conf"] for s in SEEDS]
        axes[1].scatter(means, mins, color=COL[model], s=36, label=model, zorder=3)
    axes[0].set_xlabel("bước nội suy (0 = ảnh đầu, 9 = ảnh cuối)"); axes[0].set_ylabel("độ tin cậy của bộ phân loại")
    axes[0].set_title("Độ tin cậy dọc đường (8 cặp, 3 seed)"); axes[0].legend(); axes[0].grid(alpha=0.25)
    axes[1].set_xlabel("độ tin cậy trung bình"); axes[1].set_ylabel("độ tin cậy thấp nhất")
    axes[1].set_title("Mỗi điểm một seed"); axes[1].legend(); axes[1].grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "F06_noi_suy_tin_cay")

    ims = [np.asarray(Image.open(os.path.join(RES, "E2", f"latent_map_z2_s{s}.png")).convert("RGB")) for s in SEEDS]
    fig, axes = plt.subplots(3, 1, figsize=(6.3, 6.9))
    for ax, im, s in zip(axes, ims, SEEDS):
        show(ax, im, f"seed {s}")
    fig.tight_layout(pad=0.3)
    save(fig, "F07_ban_do_an_3_seed")

    im = np.asarray(Image.open(os.path.join(RES, "E2", "interp_z32_s1.png")).convert("RGB"))
    fig, ax = plt.subplots(figsize=(6.3, 5.4))
    show(ax, im)
    save(fig, "F07b_noi_suy_seed1")


# ------------------------------------------------------------------------------------------------ F08–F10 GAN
def f_gan():
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.5), sharex=True)
    cols = {"baseline": "#222222", "no_bn": "#C0443F", "lr_d_1e-3": "#3F78B8", "label_smooth_0.9": "#3E8E5C"}
    for v in VARS:
        hs = [hist(f"E4-DCGAN-z32-{v}-s{s}") for s in SEEDS]
        xs = np.arange(1, 31)
        md = band(axes[0], xs, [[e["loss_d"] for e in h["history"]] for h in hs], cols[v], VNAME[v])
        mg = band(axes[1], xs, [[e["loss_g"] for e in h["history"]] for h in hs], cols[v], VNAME[v])
        SO[f"e4_{v}_loss_d_ep1"], SO[f"e4_{v}_loss_g_ep1"] = float(md[0]), float(mg[0])
        gl = gl if "gl" in dir() else {}
        gl[v] = mg
    top = np.array([gl[v] for v in VARS]).argmax(0)
    SO["e4_lrd_gmax_epochs"] = int((top == VARS.index("lr_d_1e-3")).sum())
    axes[0].axhline(2 * np.log(2), color="#888888", ls=":", lw=1); axes[0].text(30, 2 * np.log(2) + 0.03, "2 log 2 (cân bằng)", ha="right", fontsize=7, color="#666")
    axes[1].axhline(np.log(2), color="#888888", ls=":", lw=1); axes[1].text(30, np.log(2) + 0.05, "log 2", ha="right", fontsize=7, color="#666")
    axes[0].set_title("Loss của D theo epoch"); axes[1].set_title("Loss của G theo epoch")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.25)
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    save(fig, "F08_gan_loss_epoch")

    fig, axes = plt.subplots(1, 4, figsize=(6.3, 1.9))
    for ax, v in zip(axes, VARS):
        show(ax, grid(f"E4-DCGAN-z32-{v}-s0", 30, 5, 5), VNAME[v])
    fig.tight_layout(pad=0.3)
    save(fig, "F09_gan_bien_the_anh")

    eps = (1, 5, 10, 20, 30)
    fig, axes = plt.subplots(2, 5, figsize=(6.3, 2.8))
    for r, v in enumerate(("baseline", "no_bn")):
        for c, e in enumerate(eps):
            show(axes[r, c], grid(f"E4-DCGAN-z32-{v}-s0", e, 4, 4), f"epoch {e}" if r == 0 else None)
        axes[r, 0].set_ylabel(VNAME[v], fontsize=9)
    fig.tight_layout(pad=0.3)
    save(fig, "F10_gan_bn_theo_epoch")

    # thời gian huấn luyện mỗi lượt
    t = {}
    for m, runs in (("AE", [f"E1-AE-z32-s{s}" for s in SEEDS]), ("VAE", [f"E1-VAE-z32-s{s}" for s in SEEDS]),
                    ("DCGAN", [f"E4-DCGAN-z32-baseline-s{s}" for s in SEEDS])):
        t[m] = [hist(r)["train_time_s"] for r in runs]
        SO[f"thoi_gian_{m}"] = float(np.mean(t[m]))


# ------------------------------------------------------------------------------------------------ F11 Fashion, F12 CelebA, F13 có điều kiện
def f_mo_rong():
    import csv
    rd = lambda f: list(csv.DictReader(open(os.path.join(RES, "tong_hop", f))))  # noqa: E731
    e5 = {r["model"]: r for r in rd("E5_fashion.csv")}
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3))
    for ax, m in zip(axes, ("AE", "VAE", "DCGAN")):
        show(ax, grid(f"E5-{m}-z32-s0", 30, 5, 6), f"{m}: FID {vn(float(e5[m]['fid_mean']), 1)}")
    fig.tight_layout(pad=0.4)
    save(fig, "F11_fashion")
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    x = np.arange(3); w = 0.38
    f1 = [float(e5[m]["fid_mean"]) for m in ("AE", "VAE", "DCGAN")]; e1 = [float(e5[m]["fid_std"]) for m in ("AE", "VAE", "DCGAN")]
    f2 = [float(e5[m]["fid_clf_mean"]) for m in ("AE", "VAE", "DCGAN")]; e2 = [float(e5[m]["fid_clf_std"]) for m in ("AE", "VAE", "DCGAN")]
    ax.bar(x - w / 2, f1, w, yerr=e1, color="#5B9BD5", label="FID")
    ax.bar(x + w / 2, f2, w, yerr=e2, color="#E3B341", label="FD phân loại")
    ax.set_xticks(x); ax.set_xticklabels(["AE", "VAE", "GAN"]); ax.set_title("Fashion-MNIST, 3 seed (thấp hơn là tốt hơn)"); ax.legend(fontsize=7)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout(pad=0.4)
    save(fig, "F11b_fashion_fid_fd")

    e6 = {r["model"]: r for r in rd("E6_celeba.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.3))
    for ax, (run, m) in zip(axes, (("E6-VAE-z128-s0", "VAE"), ("E6-DCGAN-z100-s0", "DCGAN"))):
        hh = hist(run)
        last = len(hh["history"])
        show(ax, grid(run, last, 4, 6), f"{m} (epoch {last}): FID {vn(float(e6[m]['fid_mean']), 1)}")
        SO[f"e6_{m}_epoch"] = last
    fig.tight_layout(pad=0.4)
    save(fig, "F12_celeba_sinh")

    e8 = {r["model"]: r for r in rd("E8_dieu_kien.csv")}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.4))
    for ax, m in zip(axes, ("CVAE", "CGAN")):
        show(ax, grid(f"E8-{m}-z32-s0", 30),
             f"{m}: cond_acc {vn(100 * float(e8[m]['cond_acc_mean']), 2)}%, FID {vn(float(e8[m]['fid_mean']), 1)}")
    fig.tight_layout(pad=0.4)
    save(fig, "F13_co_dieu_kien")

    eps = (1, 5, 10, 30)
    fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.4))
    for r, m in enumerate(("CVAE", "CGAN")):
        for c, e in enumerate(eps):
            show(axes[r, c], grid(f"E8-{m}-z32-s0", e), f"epoch {e}" if r == 0 else None)
        axes[r, 0].set_ylabel(m, fontsize=9)
    fig.tight_layout(pad=0.3)
    save(fig, "F14_co_dieu_kien_theo_epoch")

    # E7: đường học của 10 mô hình bỏ một chữ số
    fig, ax = plt.subplots(figsize=(6.3, 2.4))
    au = {r["variant"]: float(r["auroc_mean"]) for r in rd("E7_bat_thuong.csv") if r["variant"].startswith("heldout")}
    cmap = plt.get_cmap("viridis")
    arr = np.array([[e["val_mse"] for e in hist(f"E7-AE-z32-heldout_{d}-s0")["history"]] for d in range(10)])
    worst = int(np.bincount(arr.argmax(0)).argmax())
    SO["e7_worst_digit"], SO["e7_worst_epochs"], SO["e7_n_epochs"] = worst, int((arr.argmax(0) == worst).sum()), arr.shape[1]
    for d in range(10):
        h = hist(f"E7-AE-z32-heldout_{d}-s0")
        ax.plot(range(1, 31), [e["val_mse"] for e in h["history"]], color=cmap(au[f"heldout_{d}"]), lw=1.2)
        ax.text(30.3, h["history"][-1]["val_mse"], f"{d}", fontsize=7, va="center", color=cmap(au[f"heldout_{d}"]))
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1)); sm.set_array([])
    fig.colorbar(sm, ax=ax, label="AUROC của chữ số bị bỏ", pad=0.08)
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("MSE kiểm định (9 chữ số)")
    ax.set_title("E7: mười AE, mỗi AE bỏ một chữ số khi huấn luyện"); ax.grid(alpha=0.25)
    fig.tight_layout()
    save(fig, "F15_e7_duong_hoc")


# ------------------------------------------------------------------------------------------------ F16 tóm tắt số: KL, chiều hoạt động, thời gian
def f_tom_tat():
    import csv
    e1 = list(csv.DictReader(open(os.path.join(RES, "tong_hop", "E1_tai_tao.csv"))))
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 2.3))
    v = [r for r in e1 if r["model"] == "VAE"]
    zs = [int(r["latent_dim"]) for r in v]
    axes[0].bar(range(4), [float(r["kl_mean"]) for r in v], yerr=[float(r["kl_std"]) for r in v], color="#9A7DCF")
    axes[0].set_xticks(range(4)); axes[0].set_xticklabels([str(z) for z in zs]); axes[0].set_xlabel("z"); axes[0].set_title("VAE: KL (nat/ảnh)")
    axes[1].bar(range(4), [float(r["active_units_mean"]) for r in v], color="#9A7DCF", label="hoạt động")
    axes[1].plot(range(4), zs, "k_", ms=18, mew=2, label="số chiều z")
    axes[1].set_xticks(range(4)); axes[1].set_xticklabels([str(z) for z in zs]); axes[1].set_xlabel("z")
    axes[1].set_title("VAE: số chiều hoạt động"); axes[1].legend(fontsize=7)
    ms = ("AE", "VAE", "DCGAN")
    axes[2].bar(range(3), [SO[f"thoi_gian_{m}"] for m in ms], color=[COL[m] for m in ms])
    axes[2].set_xticks(range(3)); axes[2].set_xticklabels(ms); axes[2].set_title("Thời gian 1 lượt (giây, T4)")
    for ax in axes:
        ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    save(fig, "F16_kl_chieu_thoi_gian")
    for r in v:
        SO[f"e1_VAE_z{r['latent_dim']}_active"] = float(r["active_units_mean"])


def write_numbers():
    json.dump(SO, open(os.path.join(OUT, "so_lieu.json"), "w"), indent=1, ensure_ascii=False)
    # (khóa trong SO, tên macro, số chữ số thập phân); tên macro LaTeX chỉ gồm chữ cái
    names = [("e1_AE_z32_giam_20_30_pct", "kqAEgiam", 1), ("e1_VAE_z32_giam_20_30_pct", "kqVAEgiam", 1),
             ("e1_VAE_z2_kl_ep30", "kqKLhai", 1), ("e1_VAE_z8_kl_ep30", "kqKLtam", 1), ("e1_VAE_z32_kl_ep30", "kqKLbahai", 1),
             ("e1_VAE_z128_kl_ep30", "kqKLmothaitam", 1), ("e1_VAE_z32_bce_ep30", "kqBCEbahai", 1), ("e1_VAE_z128_bce_ep30", "kqBCEmothaitam", 1),
             ("e1_VAE_z32_active", "kqActiveBahai", 1), ("e1_VAE_z128_active", "kqActive", 1),
             ("e2_AE_tin_cay_giua", "kqAEgiua", 3), ("e2_VAE_tin_cay_giua", "kqVAEgiua", 3),
             ("thoi_gian_AE", "kqTgAE", 0), ("thoi_gian_VAE", "kqTgVAE", 0), ("thoi_gian_DCGAN", "kqTgGAN", 0),
             ("e4_baseline_loss_d_ep1", "kqLossDmot", 2), ("e4_no_bn_loss_d_ep1", "kqLossDmotNoBN", 2),
             ("e4_lrd_gmax_epochs", "kqLrdGmax", 0), ("e7_worst_epochs", "kqEbayWorst", 0)]
    lines = ["% Sinh bởi hinh_ket_qua/ve_hinh.py, không sửa tay"]
    for k, macro, nd in names:
        if k in SO:
            lines.append(f"\\newcommand{{\\{macro}}}{{{vn(SO[k], nd)}}}")
    open(os.path.join(OUT, "so_lieu.tex"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    f_du_lieu(); f_hoc_e1(); f_anh_sinh(); f_e2(); f_gan(); f_mo_rong(); f_tom_tat(); write_numbers()
    print("số:", {k: round(v, 4) for k, v in SO.items() if not k.startswith("e1_AE_z") or "giam" in k})
