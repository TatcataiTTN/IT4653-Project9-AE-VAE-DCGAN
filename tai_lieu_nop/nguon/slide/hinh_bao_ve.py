# -*- coding: utf-8 -*-
"""Hình bổ sung cho slide bảo vệ (đầu vào, đầu ra, tối ưu, hàm mất mát, nhật ký chạy). Chạy một lần, kết quả ghi vào
assets/bao_ve/ (có trong repo), bộ dựng slide chỉ chép sang out_bv/img.

    BTL_DATA_DIR=.../11_Lam-viec/data python3 hinh_bao_ve.py

Nguồn: ảnh MNIST thật (tập test, BTL_DATA_DIR), lưới ảnh sinh ở results/*/samples_epoch30.png, lịch sử huấn luyện
results/*/history.json và nhật ký nhat_ky_thi_nghiem.csv. Mọi đường, cột đều là số đo thật của nhóm, không có ví dụ đồ chơi.
"""
import collections
import csv
import gzip
import os

import numpy as np
from PIL import Image

import chart_style as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "assets", "bao_ve")


def strip(tiles, scale=3, gap=6):
    """Ghép các ô 28x28 (mảng 0..255) thành một hàng, phóng nearest để giữ nét điểm ảnh."""
    t = [Image.fromarray(a.astype(np.uint8)).resize((a.shape[1] * scale, a.shape[0] * scale), Image.NEAREST) for a in tiles]
    w = sum(x.width for x in t) + gap * (len(t) - 1)
    out = Image.new("L", (w, t[0].height), 255)
    x = 0
    for im in t:
        out.paste(im, (x, 0))
        x += im.width + gap
    return out


def mnist_test(n=6):
    root = os.environ.get("BTL_DATA_DIR")
    if not root:
        print("  bỏ qua ảnh MNIST thật: chưa đặt BTL_DATA_DIR")
        return None
    with gzip.open(os.path.join(root, "mnist", "t10k-images-idx3-ubyte.gz")) as f:
        x = np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)
    return x[:n]


def tiles_from_grid(path, k=6):
    """Cắt k ô đầu của lưới ảnh sinh (ô đen, khe trắng, dòng tiêu đề phía trên)."""
    g = np.asarray(Image.open(path).convert("L")).astype(float)
    body = g[30:]
    col_white = (body > 230).mean(0) > .9

    def runs(mask):
        out, start = [], None
        for i, v in enumerate(list(mask) + [True]):
            if not v and start is None:
                start = i
            if v and start is not None:
                if i - start > 20:
                    out.append((start, i))
                start = None
        return out
    cs = runs(col_white)
    c0, c1 = cs[0]
    rs = runs(g[:, c0:c1].mean(1) > 120)          # hàng thuộc ô: nền đen (dòng tiêu đề chữ đen trên nền trắng thì sáng)
    r0, r1 = rs[0]
    r0, r1 = r0 + 1, r1 - 1
    return [np.asarray(Image.fromarray(g[r0:r1, c0:c1].astype(np.uint8)).resize((28, 28), Image.LANCZOS)) for c0, c1 in cs[:k]]


def _hist(run):
    import json
    return json.load(open(os.path.join(REPO, "results", run, "history.json"), encoding="utf-8"))["history"]


def _band(ax, runs, key, color, label, ls="-"):
    """Trung bình 3 seed theo epoch, dải mờ là min đến max giữa các seed."""
    ys = np.array([[e[key] for e in _hist(r)] for r in runs])
    ep = np.arange(1, ys.shape[1] + 1)
    ax.plot(ep, ys.mean(0), color=color, lw=2.4, ls=ls, label=label)
    ax.fill_between(ep, ys.min(0), ys.max(0), color=color, alpha=.18, lw=0)
    return ys


def loss_thuc_te():
    """Hàm mất mát thật theo epoch (tập huấn luyện, z = 32, 3 seed): AE, VAE tách BCE và KL, DCGAN tách loss D và G."""
    fig, axes = C.new_fig((10.8, 2.8), ncols=3)
    s3 = lambda m: [f"E1-{m}-z32-s{k}" for k in range(3)]
    a = _band(axes[0], s3("AE"), "train_bce", "#2b6cb0", "BCE")
    axes[0].set_title("AE: BCE (nat/ảnh)")
    _band(axes[1], s3("VAE"), "train_bce", "#7557b0", "BCE")
    kl = _band(axes[1], s3("VAE"), "train_kl", "#e08a00", "KL", "--")
    axes[1].set_title("VAE: BCE + KL (nat/ảnh)")
    axes[1].legend(loc="center right", frameon=False)
    g3 = [f"E4-DCGAN-z32-baseline-s{k}" for k in range(3)]
    d = _band(axes[2], g3, "loss_d", "#003366", "loss D")
    g = _band(axes[2], g3, "loss_g", "#c0443f", "loss G")
    axes[2].axhline(2 * np.log(2), color="#003366", ls=":", lw=1.4)
    axes[2].axhline(np.log(2), color="#c0443f", ls=":", lw=1.4)
    axes[2].set_title("DCGAN: loss D, loss G")
    axes[2].legend(loc="upper right", frameon=False)
    for ax in axes:
        ax.set_xlabel("epoch")
        ax.yaxis.set_major_formatter(C.vn_axis)
    C.save(fig, os.path.join(OUT, "loss_thuc_te.png"))
    return {"ae_bce_1": a.mean(0)[0], "ae_bce_30": a.mean(0)[-1], "vae_kl_30": kl.mean(0)[-1],
            "d_30": d.mean(0)[-1], "g_30": g.mean(0)[-1]}


def lr_thuc_te():
    """Tác động thật của learning rate của D (E4): baseline 2e-4 so với 1e-3, 3 seed; loss theo epoch và FID."""
    fig, axes = C.new_fig((10.8, 2.8), ncols=3)
    out = {}
    for v, lab, c in (("baseline", "lr D = 2·10⁻⁴", "#003366"), ("lr_d_1e-3", "lr D = 10⁻³", "#e08a00")):
        runs = [f"E4-DCGAN-z32-{v}-s{k}" for k in range(3)]
        d = _band(axes[0], runs, "loss_d", c, lab)
        g = _band(axes[1], runs, "loss_g", c, lab)
        out[v] = (d.mean(0)[-1], g.mean(0)[-1], int((g.mean(0) > 0).sum()))
    gb = np.array([[e["loss_g"] for e in _hist(f"E4-DCGAN-z32-baseline-s{k}")] for k in range(3)]).mean(0)
    gl = np.array([[e["loss_g"] for e in _hist(f"E4-DCGAN-z32-lr_d_1e-3-s{k}")] for k in range(3)]).mean(0)
    out["g_cao_hon"] = int((gl > gb).sum())
    axes[0].set_title("loss D")
    axes[1].set_title("loss G")
    axes[1].legend(loc="upper right", frameon=False)
    rows = list(csv.DictReader(open(os.path.join(REPO, "nhat_ky_thi_nghiem.csv"), encoding="utf-8")))
    fids = {}
    for v in ("baseline", "lr_d_1e-3"):
        fids[v] = [float(r["fid"]) for r in rows if r["run_id"].startswith(f"E4-DCGAN-z32-{v}-s") and r["run_id"].endswith("-eval") and r["fid"]]
    for i, (v, c) in enumerate((("baseline", "#003366"), ("lr_d_1e-3", "#e08a00"))):
        axes[2].bar(i, np.mean(fids[v]), color=c, alpha=.8, width=.6)
        axes[2].scatter([i] * len(fids[v]), fids[v], color="black", s=22, zorder=3)
        axes[2].text(i, max(fids[v]) + .8, f"{np.mean(fids[v]):.1f}".replace(".", ","), ha="center", fontsize=16)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["2·10⁻⁴", "10⁻³"])
    axes[2].set_xlabel("lr của D")
    axes[2].set_title("FID (thấp là tốt)")
    axes[2].set_ylim(0, max(max(f) for f in fids.values()) * 1.25)
    for ax in axes[:2]:
        ax.set_xlabel("epoch")
    for ax in axes:
        ax.yaxis.set_major_formatter(C.vn_axis)
    C.save(fig, os.path.join(OUT, "lr_thuc_te.png"))
    out["fid"] = {v: (np.mean(f), len(f)) for v, f in fids.items()}
    return out


def thoi_gian():
    """Thời gian một lượt huấn luyện (giây, GPU Tesla T4) theo thí nghiệm và mô hình, đọc từ nhật ký."""
    rows = [r for r in csv.DictReader(open(os.path.join(REPO, "nhat_ky_thi_nghiem.csv"), encoding="utf-8"))
            if r["train_time_s"] and not r["run_id"].endswith("-eval")]
    groups = collections.OrderedDict()
    for r in rows:
        ds = {"MNIST": "", "FashionMNIST": " Fashion", "CelebA64": " CelebA"}[r["dataset"]]
        groups.setdefault(f"{r['experiment']} {r['model']}{ds}", []).append(float(r["train_time_s"]))
    color = {"AE": "#2b6cb0", "VAE": "#7557b0", "DCGAN": "#c0443f", "CVAE": "#9a7dcf", "CGAN": "#e0736f"}
    fig, ax = C.new_fig((6.0, 3.8))
    order = {"AE": 0, "VAE": 1, "DCGAN": 2, "CVAE": 3, "CGAN": 4}
    labels = sorted(groups, key=lambda g: (g.split()[0], order[g.split()[1]]))
    for i, g in enumerate(labels):
        m = g.split()[1]
        v = groups[g]
        ax.scatter(v, [i] * len(v), s=70, color=color[m], alpha=.85, edgecolor="white", zorder=3)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=15)
    ax.invert_yaxis()
    ax.set_xlabel("giây mỗi lượt huấn luyện (GPU T4)")
    ax.xaxis.set_major_formatter(C.vn_axis)
    ax.grid(axis="y", alpha=0)
    C.save(fig, os.path.join(OUT, "thoi_gian.png"))
    return {g: (min(v), max(v), len(v)) for g, v in groups.items()}


def main():
    os.makedirs(OUT, exist_ok=True)
    real = mnist_test()
    if real is not None:
        strip(real).save(os.path.join(OUT, "io_that.png"))
    for m, run in (("ae", "E1-AE-z32-s0"), ("vae", "E1-VAE-z32-s0"), ("gan", "E4-DCGAN-z32-baseline-s0")):
        strip(tiles_from_grid(os.path.join(REPO, "results", run, "samples_epoch30.png"))).save(os.path.join(OUT, f"io_{m}.png"))
    print("loss:", {k: round(float(v), 3) for k, v in loss_thuc_te().items()})
    print("lr:", lr_thuc_te())
    for g, v in thoi_gian().items():
        print(f"  {g}: {v[0]:.0f} đến {v[1]:.0f} giây, {v[2]} lượt")


if __name__ == "__main__":
    main()
