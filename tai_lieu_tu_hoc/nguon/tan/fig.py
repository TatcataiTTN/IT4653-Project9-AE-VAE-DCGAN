"""Hình và số liệu cho bộ slide tự học của Tân (DCGAN). Chạy: python3 fig.py

Mọi số đọc từ kho mã: nhat_ky_thi_nghiem.csv (dòng cuối của mỗi run_id) và results/<run_id>/losses.csv.
Kết quả: hinh/*.pdf và hinh/so.tex (macro \\so... dùng trong tan.tex, để số trong lời văn khớp dữ liệu).
"""
import csv
import json
import os
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "../../.."))
RES = os.path.join(REPO, "results")
OUT = os.path.join(HERE, "hinh")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
C = {"baseline": "#005a8c", "no_bn": "#ce1628", "lr_d_1e-3": "#d98200", "label_smooth_0.9": "#2e8b57",
     "AE": "#7f7f7f", "VAE": "#7b3fa0", "DCGAN": "#005a8c"}
TEN = {"baseline": "baseline", "no_bn": "bỏ BatchNorm", "lr_d_1e-3": "lr của D = $10^{-3}$", "label_smooth_0.9": "nhãn thật 0,9"}
VARS = list(TEN)
SEEDS = (0, 1, 2)
STEPS_PER_EPOCH = 429


def vn(x, nd=2):
    """Số thập phân kiểu Việt Nam (dấu phẩy)."""
    return f"{x:.{nd}f}".replace(".", ",")


def vn_sig(x, sig=3):
    s = f"{x:#.{sig}g}".rstrip(".")
    if "e" in s:
        s = f"{x:.0f}"
    return s.replace(".", ",")


def comma_axes(*axes):
    f = FuncFormatter(lambda v, p: f"{v:g}".replace(".", ",").replace("-", "−"))
    for ax in axes:
        ax.xaxis.set_major_formatter(f)
        ax.yaxis.set_major_formatter(f)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------ đọc nhật ký
def read_log():
    rows = {}
    with open(os.path.join(REPO, "nhat_ky_thi_nghiem.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows[r["run_id"]] = r                      # dòng cuối của mỗi run_id
    return rows


LOG = read_log()


def cfg(rid):
    return json.loads(LOG[rid]["config_json"])


def fid(rid, col="fid"):
    return float(LOG[rid][col])


M = {}  # macro LaTeX


def setm(name, val):
    M[name] = val


# ------------------------------------------------------------------ 1. D tối ưu trong một chiều
def gauss(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))


def fig_d_toi_uu():
    x = np.linspace(-4.5, 4.5, 900)
    pd = 0.5 * gauss(x, -2, 0.6) + 0.5 * gauss(x, 2, 0.6)
    pg = gauss(x, 0, 1.5)
    d = pd / (pd + pg)
    fig, ax = plt.subplots(figsize=(4.9, 1.25))
    ax.fill_between(x, pd, color="#005a8c", alpha=0.18)
    ax.plot(x, pd, color="#005a8c", lw=1.8, label=r"$p_{data}$: hai đỉnh ở $\pm 2$")
    ax.plot(x, pg, color="#ce1628", lw=1.8, label=r"$p_g = \mathcal{N}(0;\,1{,}5^2)$")
    ax.set_xlabel("x")
    ax.set_ylabel("mật độ")
    ax2 = ax.twinx()
    ax2.plot(x, d, color="black", lw=1.6, ls="--", label=r"$D^*(x)$ (trục phải)")
    ax2.axhline(0.5, color="black", lw=0.6, ls=":")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel(r"$D^*(x)$")
    ax2.spines["right"].set_visible(True)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", frameon=False, ncol=3, bbox_to_anchor=(0.5, 0.97), fontsize=9,
              handlelength=1.5, columnspacing=1.0)
    ax.set_ylim(0, 0.5)
    comma_axes(ax, ax2)
    save(fig, "d_toi_uu_1d.pdf")
    i0 = np.argmin(np.abs(x - 0))
    i2 = np.argmin(np.abs(x - 2))
    setm("soDstarZero", vn(d[i0], 2))
    setm("soDstarTwo", vn(d[i2], 2))


# ------------------------------------------------------------------ 2. C(G) = -log4 + 2 JSD theo độ lệch
def jsd(p, q, dx):
    m = 0.5 * (p + q)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log(p / m), 0.0)
        b = np.where(q > 0, q * np.log(q / m), 0.0)
    return 0.5 * (np.nansum(a) + np.nansum(b)) * dx


def fig_jsd():
    x = np.linspace(-12, 16, 40001)
    dx = x[1] - x[0]
    mus = np.linspace(0, 6, 121)
    fig, ax = plt.subplots(figsize=(5.0, 1.45))
    for s, col, lab in ((1.0, "#005a8c", r"$\sigma = 1$"), (0.1, "#ce1628", r"$\sigma = 0{,}1$ (gần như không giao nhau)")):
        cg = [-np.log(4) + 2 * jsd(gauss(x, 0, s), gauss(x, m, s), dx) for m in mus]
        ax.plot(mus, cg, color=col, lw=1.8, label=lab)
        if s == 1.0:
            setm("soCGone", "$-$" + vn(-cg[np.argmin(np.abs(mus - 1))], 2))
            setm("soCGthree", "$-$" + vn(-cg[np.argmin(np.abs(mus - 3))], 2))
    ax.axhline(-np.log(4), color="black", lw=0.7, ls=":")
    ax.axhline(0, color="black", lw=0.7, ls=":")
    ax.text(5.95, -np.log(4) + 0.05, r"$-\log 4$ (khi $p_g = p_{data}$)", ha="right", va="bottom", fontsize=9)
    ax.text(0.8, -0.06, r"$-\log 4 + 2\log 2 = 0$ (JSD bão hòa)", ha="left", va="top", fontsize=9)
    ax.set_xlabel(r"độ lệch $\mu$ giữa $p_g = \mathcal{N}(\mu;\sigma^2)$ và $p_{data} = \mathcal{N}(0;\sigma^2)$")
    ax.set_ylabel(r"$C(G)$ (nat)")
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1.0, 0.2))
    comma_axes(ax)
    save(fig, "jsd_theo_do_lech.pdf")


# ------------------------------------------------------------------ 3. loss bão hòa và không bão hòa
def fig_bao_hoa():
    d = np.linspace(0.001, 0.999, 999)
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.3, 1.75))
    a.plot(d, np.log(1 - d), color="#ce1628", lw=1.8, label=r"$\log(1 - D)$: bão hòa")
    a.plot(d, -np.log(d), color="#005a8c", lw=1.8, label=r"$-\log D$: không bão hòa")
    a.axvspan(0, 0.1, color="black", alpha=0.07)
    a.set_xlabel(r"$D(G(z))$")
    a.set_ylabel("giá G cực tiểu")
    a.set_ylim(-5, 7.5)
    a.legend(frameon=False, loc="upper right", fontsize=9, handlelength=1.2, borderaxespad=0.1)
    a.set_title("(a) hàm mất mát của G")
    b.plot(d, d, color="#ce1628", lw=1.8, label=r"$\log(1-D)$: $|\cdot| = D$")
    b.plot(d, 1 - d, color="#005a8c", lw=1.8, label=r"$-\log D$: $|\cdot| = 1 - D$")
    b.axvspan(0, 0.1, color="black", alpha=0.07)
    b.set_xlabel(r"$D(G(z)) = \sigma(s)$")
    b.set_ylabel(r"|gradient| theo logit $s$")
    b.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.02))
    b.set_ylim(0, 1.9)
    b.set_title("(b) gradient đi vào G")
    comma_axes(a, b)
    fig.tight_layout(w_pad=1.2)
    save(fig, "loss_bao_hoa.pdf")


# ------------------------------------------------------------------ 4. Adam: trọng số của động lượng
def fig_adam():
    k = np.arange(0, 21)
    fig, ax = plt.subplots(figsize=(4.6, 1.1))
    for b1, col, dx in ((0.5, "#005a8c", -0.2), (0.9, "#ce1628", 0.2)):
        ax.bar(k + dx, (1 - b1) * b1 ** k, width=0.4, color=col, label=rf"$\beta_1 = {str(b1).replace('.', '{,}')}$, nhớ khoảng {1 / (1 - b1):.0f} bước")
    ax.set_xlabel(r"gradient cách đây $k$ bước")
    ax.set_ylabel(r"trọng số $(1-\beta_1)\beta_1^k$")
    ax.legend(frameon=False)
    ax.set_xticks(range(0, 21, 2))
    comma_axes(ax)
    save(fig, "adam_beta1.pdf")


# ------------------------------------------------------------------ 5. FID của bốn biến thể và từng seed
def e4_ids(v, s):
    return f"E4-DCGAN-z32-{v}-s{s}"


def fig_fid_bien_the():
    fig, axes = plt.subplots(1, 2, figsize=(5.0, 1.65))
    stats = {}
    for ax, col, ten in ((axes[0], "fid", "FID"), (axes[1], "fid_clf", "FD-MNIST")):
        for i, v in enumerate(VARS):
            vals = [fid(e4_ids(v, s) + "-eval", col) for s in SEEDS]
            mu, sd = st.fmean(vals), st.stdev(vals)
            stats[(v, col)] = (mu, sd, vals)
            ax.bar(i, mu, color=C[v], alpha=0.35, width=0.65)
            ax.errorbar(i, mu, yerr=sd, color="black", capsize=3, lw=1)
            ax.scatter([i - 0.15, i, i + 0.15], vals, color=C[v], s=14, zorder=3, edgecolor="black", linewidth=0.4)
        ax.set_xticks(range(4))
        ax.set_xticklabels(["baseline", "bỏ BN", "lr D\n$10^{-3}$", "nhãn\n0,9"])
        ax.set_ylabel(ten)
        comma_axes(ax)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(["baseline", "bỏ BN", "lr D\n$10^{-3}$", "nhãn\n0,9"]))
    fig.tight_layout(w_pad=1.5)
    save(fig, "fid_bien_the.pdf")
    b = stats[("baseline", "fid")]
    for v, key in (("baseline", "Base"), ("no_bn", "Nobn"), ("lr_d_1e-3", "Lrd"), ("label_smooth_0.9", "Ls")):
        mu, sd, vals = stats[(v, "fid")]
        setm(f"soFid{key}", vn_sig(mu, 3))
        setm(f"soFidSd{key}", vn(sd, 1))
        setm(f"soFidMin{key}", vn(min(vals), 1))
        setm(f"soFidMax{key}", vn(max(vals), 1))
        setm(f"soRatio{key}", vn(mu / b[0], 2))
        mu2, sd2, _ = stats[(v, "fid_clf")]
        setm(f"soFd{key}", vn_sig(mu2, 3))
        setm(f"soFdSd{key}", vn(sd2, 1))
        setm(f"soFdRatio{key}", vn(mu2 / stats[("baseline", "fid_clf")][0], 2))
    return stats


# ------------------------------------------------------------------ 6. đường loss theo bước
def load_losses(v, s):
    p = os.path.join(RES, e4_ids(v, s), "losses.csv")
    a = np.loadtxt(p, delimiter=",", skiprows=1)
    return a[:, 1], a[:, 2]


def ma(y, w=200):
    return np.convolve(y, np.ones(w) / w, mode="valid")


def fig_loss():
    W = 200
    data = {v: [load_losses(v, s) for s in SEEDS] for v in VARS}
    n = len(data["baseline"][0][0])
    setm("soSteps", f"{n:,}".replace(",", " "))
    # (a) từng biến thể: D và G
    fig, axes = plt.subplots(1, 4, figsize=(5.3, 1.65), sharey=True)
    for ax, v in zip(axes, VARS):
        for idx, col, lab in ((0, "black", "D"), (1, C[v], "G")):
            curves = np.stack([ma(d[idx], W) for d in data[v]])
            ep = (np.arange(curves.shape[1]) + W) / STEPS_PER_EPOCH
            ax.fill_between(ep, curves.min(0), curves.max(0), color=col, alpha=0.2, lw=0)
            ax.plot(ep, curves.mean(0), color=col, lw=1.2, label=f"loss {lab}")
        ax.axhline(2 * np.log(2), color="black", lw=0.6, ls=":")
        ax.axhline(np.log(2), color=C[v], lw=0.6, ls=":")
        ax.set_title(TEN[v], fontsize=9, color=C[v])
        ax.set_xlabel("epoch")
        ax.set_xticks([0, 10, 20, 30])
        comma_axes(ax)
    axes[0].set_ylabel("loss")
    axes[0].set_ylim(0, 6.3)
    fig.tight_layout(w_pad=0.4)
    save(fig, "loss_tung_bien_the.pdf")
    # (b) so sánh các biến thể: loss G
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.3, 1.6))
    for v in VARS:
        for ax, idx in ((a, 0), (b, 1)):
            curves = np.stack([ma(d[idx], W) for d in data[v]])
            ep = (np.arange(curves.shape[1]) + W) / STEPS_PER_EPOCH
            ax.plot(ep, curves.mean(0), color=C[v], lw=1.2, label=TEN[v])
    a.axhline(2 * np.log(2), color="black", lw=0.6, ls=":")
    a.text(30, 2 * np.log(2) + 0.03, "2 log 2", ha="right", va="bottom", fontsize=9)
    b.axhline(np.log(2), color="black", lw=0.6, ls=":")
    b.text(30, np.log(2) - 0.05, "log 2", ha="right", va="top", fontsize=9)
    a.set_title("loss D")
    b.set_title("loss G")
    for ax in (a, b):
        ax.set_xlabel("epoch")
        ax.set_xticks([0, 10, 20, 30])
    a.set_ylim(0, 1.6)
    b.set_ylim(0, 10.5)
    b.legend(frameon=False, fontsize=9, loc="upper center", ncol=2, borderaxespad=0.0, handlelength=1.0, columnspacing=0.8)
    comma_axes(a, b)
    fig.tight_layout(w_pad=1.2)
    save(fig, "loss_so_sanh.pdf")
    # số: đỉnh loss G (trung bình trượt 200 bước) và loss trung bình 5 epoch cuối
    for v, key in (("baseline", "Base"), ("no_bn", "Nobn"), ("lr_d_1e-3", "Lrd"), ("label_smooth_0.9", "Ls")):
        peaks = [ma(d[1], W).max() for d in data[v]]
        pk_ep = [(np.argmax(ma(d[1], W)) + W) / STEPS_PER_EPOCH for d in data[v]]
        setm(f"soGpeak{key}", vn(st.fmean(peaks), 2))
        setm(f"soGpeakEp{key}", vn(st.fmean(pk_ep), 1))
        early = 3 * STEPS_PER_EPOCH
        setm(f"soDminEarly{key}", vn(st.fmean([ma(d[0], W)[:early].min() for d in data[v]]), 2))
        last = 5 * STEPS_PER_EPOCH
        setm(f"soDlast{key}", vn(st.fmean([d[0][-last:].mean() for d in data[v]]), 2))
        setm(f"soGlast{key}", vn(st.fmean([d[1][-last:].mean() for d in data[v]]), 2))
        setm(f"soDfirst{key}", vn(st.fmean([d[0][0] for d in data[v]]), 2))
        setm(f"soGfirst{key}", vn(st.fmean([d[1][0] for d in data[v]]), 2))


# ------------------------------------------------------------------ 7. phân bố nhãn
def fig_nhan():
    fig, ax = plt.subplots(figsize=(5.3, 1.45))
    w = 0.2
    for j, v in enumerate(VARS):
        hs = [cfg(e4_ids(v, s) + "-eval")["hist"] for s in SEEDS]
        tot = np.sum(hs, axis=0)
        sh = tot / tot.sum() * 100
        ax.bar(np.arange(10) + (j - 1.5) * w, sh, width=w, color=C[v], label=TEN[v])
        key = {"baseline": "Base", "no_bn": "Nobn", "lr_d_1e-3": "Lrd", "label_smooth_0.9": "Ls"}[v]
        setm(f"soShMin{key}", vn(sh.min(), 1))
        setm(f"soShMinC{key}", str(int(sh.argmin())))
        setm(f"soShMax{key}", vn(sh.max(), 1))
        setm(f"soShMaxC{key}", str(int(sh.argmax())))
        confs = [cfg(e4_ids(v, s) + "-eval")["mean_conf"] for s in SEEDS]
        setm(f"soConf{key}", vn(st.fmean(confs), 3))
        ents = [cfg(e4_ids(v, s) + "-eval")["entropy_bits"] for s in SEEDS]
        setm(f"soEnt{key}", vn(st.fmean(ents), 2))
    ax.axhline(10, color="black", lw=0.7, ls=":")
    ax.set_xticks(range(10))
    ax.set_xlabel("lớp do bộ phân loại gán (gộp 3 seed, mỗi seed 10 000 ảnh)")
    ax.set_ylabel("tỉ lệ (%)")
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.25), fontsize=9, columnspacing=1.0, handlelength=1.2)
    ax.set_ylim(0, 16.5)
    comma_axes(ax)
    save(fig, "phan_bo_nhan.pdf")
    setm("soClfAcc", vn(cfg("E4-DCGAN-z32-baseline-s0-eval")["classifier_test_acc"], 4))


# ------------------------------------------------------------------ 8. lưới ảnh: cắt k x k ô đầu của lưới
def tiles_bounds(prof):
    """Các đoạn liên tiếp KHÔNG phải khe trắng (prof: tỉ lệ điểm trắng theo cột/hàng)."""
    mask = prof < 0.9
    runs, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(mask)))
    return [r for r in runs if r[1] - r[0] > 20]


def crop_grid(path, k):
    img = mpimg.imread(path)[..., :3].mean(-1)
    body = img[25:]                                    # bỏ dòng tiêu đề
    white = body > 0.97
    cols = tiles_bounds(white.mean(0))
    rows = tiles_bounds(white.mean(1))
    r0, r1 = rows[0][0], rows[k - 1][1]
    c0, c1 = cols[0][0], cols[k - 1][1]
    return body[r0:r1, c0:c1]


def fig_luoi_epoch():
    eps = (1, 5, 10, 20, 30)
    fig, axes = plt.subplots(2, 5, figsize=(4.0, 1.8))
    for i, (v, ten) in enumerate((("baseline", "baseline"), ("no_bn", "bỏ BatchNorm"))):
        for j, e in enumerate(eps):
            ax = axes[i, j]
            ax.imshow(crop_grid(os.path.join(RES, e4_ids(v, 0), f"samples_epoch{e:02d}.png"), 4), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_visible(False)
            if i == 0:
                ax.set_title(f"epoch {e}")
            if j == 0:
                ax.set_ylabel(ten, color=C[v])
    fig.tight_layout(w_pad=0.3, h_pad=0.3)
    save(fig, "luoi_theo_epoch.pdf")


def fig_luoi_ba_ho():
    fig, axes = plt.subplots(1, 3, figsize=(4.9, 1.75))
    for ax, (rid, ten, key) in zip(axes, (("E1-AE-z32-s0", "AE", "AE"), ("E1-VAE-z32-s0", "VAE", "VAE"),
                                          ("E4-DCGAN-z32-baseline-s0", "DCGAN", "DCGAN"))):
        ax.imshow(crop_grid(os.path.join(RES, rid, "samples_epoch30.png"), 5), cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{ten}, epoch 30", color=C[key])
    fig.tight_layout(w_pad=0.5)
    save(fig, "luoi_ba_ho.pdf")


def fig_cgan():
    fig, ax = plt.subplots(figsize=(1.6, 1.6))
    ax.imshow(crop_grid(os.path.join(RES, "E8-CGAN-z32-s0", "samples_epoch30.png"), 10), cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    save(fig, "cgan_epoch30.pdf")


# ------------------------------------------------------------------ 9. ba họ ở z = 32
def fig_ba_ho():
    ids = {"AE": "E1-AE-z32-s{}-eval", "VAE": "E1-VAE-z32-s{}-eval", "DCGAN": "E4-DCGAN-z32-baseline-s{}-eval"}
    fig, axes = plt.subplots(1, 2, figsize=(4.6, 1.4))
    for ax, col, ten in ((axes[0], "fid", "FID"), (axes[1], "fid_clf", "FD-MNIST")):
        for i, (m, pat) in enumerate(ids.items()):
            vals = [fid(pat.format(s), col) for s in SEEDS]
            mu, sd = st.fmean(vals), st.stdev(vals)
            ax.bar(i, mu, color=C[m], alpha=0.35, width=0.6)
            ax.errorbar(i, mu, yerr=sd, color="black", capsize=3, lw=1)
            ax.scatter([i - 0.13, i, i + 0.13], vals, color=C[m], s=14, zorder=3, edgecolor="black", linewidth=0.4)
            ax.text(i, mu + sd + 3, vn_sig(mu, 3), ha="center", va="bottom", fontsize=9)
            if col == "fid":
                setm(f"soFidHo{m}", vn_sig(mu, 3))
                setm(f"soFidHoSd{m}", vn(sd, 1))
        ax.set_xticks(range(3))
        ax.set_xticklabels(list(ids))
        ax.set_ylabel(ten)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}".replace(".", ",")))
    fig.tight_layout(w_pad=1.5)
    save(fig, "fid_ba_ho.pdf")


# ------------------------------------------------------------------ 10. BCE cho ảnh trung bình (ví dụ 1 chiều)
def fig_bce_tb():
    a = np.zeros(9)
    a[2:4] = 1
    b = np.zeros(9)
    b[5:7] = 1
    m = (a + b) / 2
    fig, axes = plt.subplots(1, 3, figsize=(5.3, 0.85))
    for ax, arr, ten in zip(axes, (a, b, m), ("ảnh thật A (xác suất 1/2)", "ảnh thật B (xác suất 1/2)",
                                               "đầu ra tối ưu của BCE")):
        ax.imshow(arr[None, :], cmap="gray", vmin=0, vmax=1, aspect="equal")
        for i, val in enumerate(arr):
            ax.text(i, 0, vn(val, 1) if val not in (0, 1) else str(int(val)), ha="center", va="center", fontsize=9,
                    color="white" if val < 0.6 else "black")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(ten, fontsize=9)
    fig.tight_layout(w_pad=0.6)
    save(fig, "bce_trung_binh.pdf")


# ------------------------------------------------------------------ 11. số khác
def misc():
    # tham số: đọc từ nhật ký (mã tự đếm)
    c0 = cfg("E4-DCGAN-z32-baseline-s0")
    c1 = cfg("E4-DCGAN-z32-no_bn-s0")
    cc = cfg("E8-CGAN-z32-s0")
    fmt = lambda n: f"{n:,}".replace(",", "\\,")
    setm("soParG", fmt(c0["n_params_g"]))
    setm("soParD", fmt(c0["n_params_d"]))
    setm("soParGnobn", fmt(c1["n_params_g"]))
    setm("soParDnobn", fmt(c1["n_params_d"]))
    setm("soParGcgan", fmt(cc["n_params_g"]))
    setm("soParDcgan", fmt(cc["n_params_d"]))
    t = [float(LOG[e4_ids("baseline", s)]["train_time_s"]) for s in SEEDS]
    setm("soTimeBase", f"{st.fmean(t):.0f}")
    ce = cfg("E8-CGAN-z32-s0-eval")
    setm("soCondAcc", vn(ce["cond_acc"], 4))
    setm("soFidCgan", vn(fid("E8-CGAN-z32-s0-eval"), 2))
    setm("soFdCgan", vn(fid("E8-CGAN-z32-s0-eval", "fid_clf"), 2))
    setm("soFidCvae", vn(fid("E8-CVAE-z32-s0-eval"), 1))
    setm("soCondAccCvae", vn(cfg("E8-CVAE-z32-s0-eval")["cond_acc"], 4))
    h = ce["hist"]
    setm("soCganHistMin", str(min(h)))
    setm("soCganHistMax", str(max(h)))
    # loss cuối epoch (bảng tổng hợp dùng loss trung bình epoch cuối)
    for v, key in (("baseline", "Base"), ("no_bn", "Nobn"), ("lr_d_1e-3", "Lrd"), ("label_smooth_0.9", "Ls")):
        dl = [float(LOG[e4_ids(v, s)]["loss_d_last"]) for s in SEEDS]
        gl = [float(LOG[e4_ids(v, s)]["loss_g_last"]) for s in SEEDS]
        setm(f"soLossD{key}", vn(st.fmean(dl), 3))
        setm(f"soLossDsd{key}", vn(st.stdev(dl), 3))
        setm(f"soLossG{key}", vn_sig(st.fmean(gl), 3))
        setm(f"soLossGsd{key}", vn(st.stdev(gl), 2))
        ent = [cfg(e4_ids(v, s) + "-eval")["entropy_bits"] for s in SEEDS]
    # entropy nhị phân của nhãn 0,9 (cận dưới của BCE với nhãn mềm)
    setm("soHnineTenths", vn(-(0.9 * np.log(0.9) + 0.1 * np.log(0.1)), 3))


def code_excerpt():
    """Chép nguyên văn dòng 96 đến 111 của src/gan/train.py để chèn vào slide (listings không bỏ qua được chữ Việt ở dòng bị lọc)."""
    lines = open(os.path.join(REPO, "src", "gan", "train.py"), encoding="utf-8").read().split("\n")
    out = []
    for n in list(range(96, 101)) + list(range(104, 112)):          # bỏ dòng 101-103 (phạt R1, biến thể r1_gp)
        out.append(f"{n:3d}  {lines[n - 1][12:]}")
        if n == 100:
            out.append("     # ... dòng 101-103: phạt R1, chỉ chạy ở biến thể r1_gp")
    # listings + XeLaTeX đặt sai dấu tiếng Việt: phần chú thích có chữ Việt được bọc trong ký tự thoát @...@
    # để LaTeX tự sắp chữ (nội dung giữ nguyên, chỉ đổi cách in).
    def esc(line):
        i = line.find("#")
        if i < 0 or all(ord(c) < 128 for c in line[i:]):
            return line
        body = line[i:].replace("\\", "\\textbackslash{}").replace("#", "\\#").replace("_", "\\_")
        return line[:i] + "@\\textcolor{black!55}{\\itshape " + body + "}@"
    with open(os.path.join(OUT, "ma_train_96_111.py"), "w", encoding="utf-8") as f:
        f.write("\n".join(esc(l) for l in out) + "\n")


def write_macros():
    with open(os.path.join(OUT, "so.tex"), "w", encoding="utf-8") as f:
        f.write("% Sinh tự động bởi fig.py từ nhật ký và results/ của kho mã. Không sửa tay.\n")
        for k in sorted(M):
            f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")


if __name__ == "__main__":
    fig_d_toi_uu()
    fig_jsd()
    fig_bao_hoa()
    fig_adam()
    fig_fid_bien_the()
    fig_loss()
    fig_nhan()
    fig_luoi_epoch()
    fig_luoi_ba_ho()
    fig_cgan()
    fig_ba_ho()
    fig_bce_tb()
    misc()
    code_excerpt()
    write_macros()
    for k in sorted(M):
        print(k, M[k])
