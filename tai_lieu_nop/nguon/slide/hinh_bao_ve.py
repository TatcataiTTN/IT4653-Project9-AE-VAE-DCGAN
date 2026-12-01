# -*- coding: utf-8 -*-
"""Hình bổ sung cho slide bảo vệ (đầu vào, đầu ra, tối ưu, hàm mất mát, nhật ký chạy). Chạy một lần, kết quả ghi vào
assets/bao_ve/ (có trong repo), bộ dựng slide chỉ chép sang out_bv/img.

    BTL_DATA_DIR=.../11_Lam-viec/data python3 hinh_bao_ve.py

Nguồn: ảnh MNIST thật (tập test, BTL_DATA_DIR), lưới ảnh sinh ở results/*/samples_epoch30.png, nhật ký
nhat_ky_thi_nghiem.csv, và hình PDF của bộ slide tự học (tai_lieu_tu_hoc/nguon/*/hinh), đổi sang PNG đúng cỡ hiển thị x2.
"""
import collections
import csv
import gzip
import os
import subprocess

import numpy as np
from PIL import Image

import chart_style as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "assets", "bao_ve")
TU_HOC = os.path.join(REPO, "tai_lieu_tu_hoc", "nguon")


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


def pdf_png(src, name, width_px):
    """PDF vector của bộ tự học -> PNG rộng 2x cỡ hiển thị (nét khi chiếu)."""
    subprocess.run(["pdftoppm", "-png", "-singlefile", "-scale-to-x", str(2 * width_px), "-scale-to-y", "-1",
                    src, os.path.join(OUT, name)], check=True)
    print("đã đổi", name + ".png")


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
    pdf_png(os.path.join(TU_HOC, "nghia", "hinh", "quy_dao_bac_hai.pdf"), "quy_dao", 620)
    pdf_png(os.path.join(TU_HOC, "tan", "hinh", "adam_beta1.pdf"), "adam_beta1", 520)
    pdf_png(os.path.join(TU_HOC, "tan", "hinh", "loss_bao_hoa.pdf"), "loss_bao_hoa", 640)
    for g, v in thoi_gian().items():
        print(f"  {g}: {v[0]:.0f} đến {v[1]:.0f} giây, {v[2]} lượt")


if __name__ == "__main__":
    main()
