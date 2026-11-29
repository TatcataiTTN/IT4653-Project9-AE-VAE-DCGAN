"""Hình và số liệu cho bộ slide tự học của anh Long (AE, VAE). Chạy: python3 fig.py (make.sh tự gọi).

Đọc số THẬT từ kho mã (results/E1-*/history.json, results/tong_hop/*.csv, results/E2/e2_stats.json),
vẽ vào hinh/*.pdf và ghi các số dùng trong lời văn vào hinh/so_lieu.tex (macro LaTeX).
Hai hình là minh họa tự tạo (không phải kết quả thí nghiệm): pca.pdf, sgd_adam.pdf, và mô phỏng chuan_gauss.pdf.
"""
import csv
import json
import math
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "../../.."))
RES = os.path.join(REPO, "results")
OUT = os.path.join(HERE, "hinh")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
C_AE, C_VAE = "#1f6fb4", "#d9661f"


def phay(x, nd=None):
    """Số kiểu Việt Nam: dấu phẩy thập phân."""
    s = (f"{x:.{nd}f}" if nd is not None else f"{x:g}")
    return s.replace(".", ",")


def fmt_axis(ax, which="both"):
    f = FuncFormatter(lambda v, _: phay(float(f"{v:.6g}")))
    if which in ("x", "both"):
        ax.xaxis.set_major_formatter(f)
    if which in ("y", "both"):
        ax.yaxis.set_major_formatter(f)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


macros = {}


def M(name, value):
    macros[name] = value


# ---------------------------------------------------------------- 1. AE tuyến tính và PCA (minh họa 2D)
rng = np.random.RandomState(0)
n = 60
t = rng.randn(n) * 1.6
x2d = np.c_[t, 0.45 * t + 0.35 * rng.randn(n)]
x2d -= x2d.mean(0)
_, _, vt = np.linalg.svd(x2d, full_matrices=False)
w = vt[0]
proj = (x2d @ w)[:, None] * w[None, :]
fig, ax = plt.subplots(figsize=(2.45, 2.25))
for a, b in zip(x2d[::3], proj[::3]):
    ax.plot([a[0], b[0]], [a[1], b[1]], color="0.6", lw=0.7)
ax.scatter(x2d[:, 0], x2d[:, 1], s=9, color=C_AE, label="ảnh x (2 chiều)")
ax.scatter(proj[:, 0], proj[:, 1], s=9, color=C_VAE, marker="x", label=r"tái tạo $\hat x = W W^\top x$")
L = 4.2
ax.plot([-L * w[0], L * w[0]], [-L * w[1], L * w[1]], color="k", lw=1.1, label="hướng PCA thứ nhất")
ax.set_aspect("equal")
ax.set_xlabel("$x_1$")
ax.set_ylabel("$x_2$")
ax.legend(loc="upper left", frameon=False, handletextpad=0.3, borderaxespad=0)
ax.set_ylim(-3.2, 4.2)
fmt_axis(ax)
save(fig, "pca.pdf")

# ---------------------------------------------------------------- 2. Hai Gaussian 1 chiều và KL
def kl1(mu, s):
    return -math.log(s) + (s * s + mu * mu) / 2 - 0.5


mu0, s0 = 1.0, 0.5
kl0 = kl1(mu0, s0)
M("KLvd", phay(kl0, 3))
M("KLvdA", phay(-math.log(s0), 3))          # -log sigma
M("KLvdB", phay((s0 * s0 + mu0 * mu0) / 2, 3))
xs = np.linspace(-3.5, 3.5, 600)
gauss = lambda x, m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / (s * math.sqrt(2 * math.pi))
fig, axs = plt.subplots(1, 2, figsize=(5.3, 1.8))
ax = axs[0]
ax.plot(xs, gauss(xs, 0, 1), color="k", label=r"$p(z)=\mathcal{N}(0,1)$")
ax.plot(xs, gauss(xs, mu0, s0), color=C_VAE, label=r"$q(z|x)=\mathcal{N}(1;\,0{,}5^2)$")
ax.fill_between(xs, gauss(xs, mu0, s0), color=C_VAE, alpha=0.15)
ax.set_xlabel("z")
ax.set_title(f"KL(q‖p) = {phay(kl0, 3)} nat")
ax.legend(frameon=False, loc="upper left", fontsize=8)
ax.set_ylim(0, 1.15)
fmt_axis(ax)
ax = axs[1]
ss = np.linspace(0.15, 2.0, 300)
for m, ls in ((0.0, "--"), (1.0, "-")):
    ax.plot(ss, [kl1(m, s) for s in ss], ls, color=C_VAE if m else "k", label=f"μ = {phay(m)}")
ax.plot([s0], [kl0], "o", color=C_VAE)
ax.annotate(phay(kl0, 3), (s0, kl0), xytext=(0.75, 1.6), arrowprops=dict(arrowstyle="->", lw=0.7))
ax.set_xlabel("σ")
ax.set_ylabel("KL (nat)")
ax.set_title("KL theo σ, bằng 0 khi μ = 0, σ = 1")
ax.legend(frameon=False)
ax.set_ylim(0, 2.6)
fmt_axis(ax)
fig.tight_layout(w_pad=1.2)
save(fig, "kl_gauss.pdf")

# ---------------------------------------------------------------- 3. Đường học E1 (history.json, 3 seed)
ZS, SEEDS = (2, 8, 32, 128), (0, 1, 2)
hist = {}
for kind in ("AE", "VAE"):
    for z in ZS:
        for s in SEEDS:
            h = json.load(open(os.path.join(RES, f"E1-{kind}-z{z}-s{s}", "history.json")))["history"]
            hist[(kind, z, s)] = h
fig, axs = plt.subplots(1, 4, figsize=(5.3, 1.8), sharex=True)
for ax, z in zip(axs, ZS):
    for kind, c in (("AE", C_AE), ("VAE", C_VAE)):
        arr = np.array([[e["val_mse"] for e in hist[(kind, z, s)]] for s in SEEDS])
        ep = np.arange(1, arr.shape[1] + 1)
        for row in arr:
            ax.plot(ep, row, color=c, lw=0.5, alpha=0.5)
        ax.plot(ep, arr.mean(0), color=c, lw=1.4, label=kind)
    ax.set_yscale("log")
    ax.set_title(f"z = {z}")
    ax.set_xticks([1, 10, 20, 30])
    ax.set_xlabel("epoch")
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: phay(float(f"{v:.2g}"))))
axs[0].set_ylabel("val_mse (log)")
axs[0].legend(frameon=False, loc="upper right")
fig.tight_layout(w_pad=0.4)
save(fig, "duong_hoc.pdf")

# z = 32 phóng to + số hội tụ epoch 20 -> 30
fig, ax = plt.subplots(figsize=(2.75, 2.2))
for kind, c in (("AE", C_AE), ("VAE", C_VAE)):
    arr = np.array([[e["val_mse"] for e in hist[(kind, 32, s)]] for s in SEEDS])
    ep = np.arange(1, arr.shape[1] + 1)
    for row in arr:
        ax.plot(ep, row, color=c, lw=0.5, alpha=0.5)
    m = arr.mean(0)
    ax.plot(ep, m, color=c, lw=1.5, label=kind)
    v20, v30 = m[19], m[29]
    M(f"conv{kind}a", phay(v20, 5))
    M(f"conv{kind}b", phay(v30, 5))
    M(f"conv{kind}pct", phay(100 * (v20 - v30) / v20, 1))
    M(f"first{kind}", phay(m[0], 4))
    ax.axvspan(20, 30, color="0.92", zorder=0)
ax.set_yscale("log")
ax.set_xlabel("epoch")
ax.set_ylabel("val_mse (log)")
ax.set_title("z = 32, tập kiểm định")
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: phay(float(f"{v:.2g}"))))
ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: phay(float(f"{v:.2g}")) if str(f"{v:.2g}")[0] in "246" else ""))
ax.text(25, 0.0092, "epoch 20–30", ha="center", fontsize=8, color="0.35")
ax.legend(frameon=False, loc="lower left")
save(fig, "duong_hoc_z32.pdf")

# KL kiểm định theo epoch của VAE
fig, ax = plt.subplots(figsize=(2.5, 2.1))
cols = {2: "0.6", 8: "#7a9a3a", 32: C_VAE, 128: "#7b3fa0"}
for z in ZS:
    arr = np.array([[e["val_kl"] for e in hist[("VAE", z, s)]] for s in SEEDS])
    ax.plot(np.arange(1, 31), arr.mean(0), color=cols[z], lw=1.4, ls="--" if z == 128 else "-", label=f"z = {z}")
    M("klep" + {2: "A", 8: "B", 32: "C", 128: "D"}[z], phay(arr.mean(0)[-1], 1))
ax.set_xlabel("epoch")
ax.set_ylabel("KL (nat/ảnh)")
ax.set_xticks([1, 10, 20, 30])
ax.set_ylim(0, 32)
ax.legend(frameon=False, ncol=2, loc="lower right")
save(fig, "kl_epoch.pdf")

# ---------------------------------------------------------------- 4. E1 theo z (tong_hop/E1_tai_tao.csv)
rows = list(csv.DictReader(open(os.path.join(RES, "tong_hop", "E1_tai_tao.csv"))))
e1 = {(r["model"], int(r["latent_dim"])): r for r in rows}
fig, axs = plt.subplots(1, 3, figsize=(5.3, 1.8))
for kind, c, mk in (("AE", C_AE, "o"), ("VAE", C_VAE, "s")):
    m = [float(e1[(kind, z)]["recon_mse_mean"]) for z in ZS]
    sd = [float(e1[(kind, z)]["recon_mse_std"]) for z in ZS]
    axs[0].errorbar(ZS, m, yerr=sd, color=c, marker=mk, ms=3.5, capsize=2, label=kind)
    au = [float(e1[(kind, z)]["active_units_mean"]) for z in ZS]
    axs[1].plot(ZS, au, color=c, marker=mk, ms=3.5, label=kind)
    if kind == "VAE":
        kl = [float(e1[(kind, z)]["kl_mean"]) for z in ZS]
        klsd = [float(e1[(kind, z)]["kl_std"]) for z in ZS]
        axs[2].errorbar(ZS, kl, yerr=klsd, color=c, marker=mk, ms=3.5, capsize=2, label="VAE")
axs[1].plot(ZS, ZS, ":", color="0.5", lw=0.9, label="= z")
for ax in axs:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ZS)
    ax.set_xticklabels([str(z) for z in ZS])
    ax.set_xlabel("chiều ẩn z")
axs[0].set_yscale("log")
axs[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: phay(float(f"{v:.2g}"))))
axs[0].set_title("recon_mse (test)")
axs[0].legend(frameon=False)
axs[1].set_yscale("log", base=2)
axs[1].set_yticks(ZS)
axs[1].set_yticklabels([str(z) for z in ZS])
axs[1].set_title("chiều hoạt động")
axs[1].legend(frameon=False, loc="upper left")
axs[2].set_title("KL/ảnh của VAE (nat)")
axs[2].set_ylim(0, 30)
fmt_axis(axs[2], "y")
fig.tight_layout(w_pad=0.6)
save(fig, "tai_tao_z.pdf")

# ---------------------------------------------------------------- 5. E2 (tong_hop/E2_noi_suy.csv, e2_stats.json)
e2 = {r["model"]: r for r in csv.DictReader(open(os.path.join(RES, "tong_hop", "E2_noi_suy.csv")))}
st = json.load(open(os.path.join(RES, "E2", "e2_stats.json")))["stats"]
fig, axs = plt.subplots(1, 3, figsize=(4.9, 1.75))
for ax, key, title in zip(axs, ("mean_conf", "min_conf", "step_cv"),
                          ("mean_conf (cao: tốt)", "min_conf (cao: tốt)", "step_cv (nhỏ: đều)")):
    for i, (kind, c) in enumerate((("AE", C_AE), ("VAE", C_VAE))):
        m, sd = float(e2[kind][f"{key}_mean"]), float(e2[kind][f"{key}_std"])
        ax.bar(i, m, yerr=sd, color=c, alpha=0.75, capsize=3, width=0.6)
        pts = [st[f"{kind}-z32-s{s}"][key] for s in SEEDS]
        ax.plot([i - 0.12, i, i + 0.12], pts, "k.", ms=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["AE", "VAE"])
    ax.set_title(title)
    if key == "mean_conf":
        ax.set_ylim(0.9, 0.97)
    elif key == "min_conf":
        ax.set_ylim(0.5, 0.85)
    else:
        ax.set_ylim(0, 0.37)
    fmt_axis(ax, "y")
fig.tight_layout(w_pad=0.8)
save(fig, "e2_so_do.pdf")

fig, ax = plt.subplots(figsize=(2.35, 1.9))
for kind, c in (("AE", C_AE), ("VAE", C_VAE)):
    arr = np.array([st[f"{kind}-z32-s{s}"]["conf_by_step"] for s in SEEDS])
    tt = np.linspace(0, 1, arr.shape[1])
    ax.plot(tt, arr.mean(0), marker="o", ms=3, color=c, label=kind)
ax.set_xlabel("vị trí t")
ax.set_ylabel("độ tin cậy")
ax.set_title("8 cặp × 3 seed")
ax.legend(frameon=False, loc="lower left")
fmt_axis(ax)
save(fig, "e2_buoc.pdf")

# ---------------------------------------------------------------- 6. Mô phỏng chuẩn của mã Gaussian và điểm giữa
def slerp(a, b, t):
    na, nb = np.linalg.norm(a, axis=1, keepdims=True), np.linalg.norm(b, axis=1, keepdims=True)
    cos = np.clip(np.sum(a * b, 1, keepdims=True) / (na * nb), -1, 1)
    om = np.arccos(cos)
    return (np.sin((1 - t) * om) * a + np.sin(t * om) * b) / np.sin(om)


g = np.random.default_rng(0)
N = 20000
d = 32
za, zb = g.standard_normal((N, d)), g.standard_normal((N, d))
nz = np.linalg.norm(za, axis=1)
nmid = np.linalg.norm((za + zb) / 2, axis=1)
nsl = np.linalg.norm(slerp(za, zb, 0.5), axis=1)
M("simd", str(d))
M("simN", f"{N:,}".replace(",", " "))
M("simz", phay(nz.mean(), 2))
M("simmid", phay(nmid.mean(), 2))
M("simsl", phay(nsl.mean(), 2))
M("sqrtd", phay(math.sqrt(d), 2))
M("sqrthd", phay(math.sqrt(d / 2), 2))
fig, axs = plt.subplots(1, 2, figsize=(5.3, 1.55), gridspec_kw={"width_ratios": [1.7, 1]})
ax = axs[0]
bins = np.linspace(0, 9, 70)
ax.set_xlim(0, 15)
ax.set_xticks([0, 4, 8])
ax.hist(nz, bins, color="k", alpha=0.35, label="mẫu z ~ N(0, I)")
ax.hist(nmid, bins, color=C_AE, alpha=0.55, label="điểm giữa, tuyến tính")
ax.hist(nsl, bins, histtype="step", color=C_VAE, lw=1.3, label="điểm giữa, slerp")
ax.axvline(math.sqrt(d), color="k", ls=":", lw=0.9)
ax.axvline(math.sqrt(d / 2), color=C_AE, ls=":", lw=0.9)
ax.set_xlabel("chuẩn L2 (d = 32)")
ax.set_yticks([])

ax.legend(frameon=False, loc="upper right", fontsize=8.5, handlelength=1.2, bbox_to_anchor=(1.04, 1.0))
fmt_axis(ax, "x")
ax = axs[1]
ds = np.array([2, 8, 32, 128, 512])
mz, mm = [], []
for dd in ds:
    a, b = g.standard_normal((4000, dd)), g.standard_normal((4000, dd))
    mz.append(np.linalg.norm(a, axis=1).mean())
    mm.append(np.linalg.norm((a + b) / 2, axis=1).mean())
dd = np.linspace(2, 512, 400)
ax.plot(dd, np.sqrt(dd), "k-", lw=0.9, label=r"$\sqrt{d}$")
ax.plot(dd, np.sqrt(dd / 2), "-", color=C_AE, lw=0.9, label=r"$\sqrt{d/2}$")
ax.plot(ds, mz, "ko", ms=3.5)
ax.plot(ds, mm, "s", color=C_AE, ms=3.5)
ax.set_xscale("log", base=2)
ax.set_yscale("log", base=2)
ax.set_xticks([2, 32, 512])
ax.set_xticklabels(["2", "32", "512"])
ax.set_yticks([1, 4, 16])
ax.set_yticklabels(["1", "4", "16"])
ax.set_xlabel("số chiều d")
ax.set_title("chấm: mô phỏng")
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
fig.tight_layout(w_pad=1.0)
save(fig, "chuan_gauss.pdf")

# ---------------------------------------------------------------- 7. SGD và Adam khi gradient bị nhân 784 (mô hình đồ chơi)
def run_sgd(c, lr, steps=60, mom=0.9):
    th, v, out = 1.0, 0.0, []
    for _ in range(steps):
        gr = c * th
        v = mom * v + gr                       # giống torch.optim.SGD (momentum, dampening 0)
        th -= lr * v
        out.append(abs(th))
    return np.array(out)


def run_adam(c, lr, steps=60, b1=0.9, b2=0.999, eps=1e-8, signed=False):
    th, m, v, out = 1.0, 0.0, 0.0, []
    for t_ in range(1, steps + 1):
        gr = c * th
        m = b1 * m + (1 - b1) * gr
        v = b2 * v + (1 - b2) * gr * gr
        mh, vh = m / (1 - b1 ** t_), v / (1 - b2 ** t_)
        th -= lr * mh / (math.sqrt(vh) + eps)
        out.append(th if signed else abs(th))
    return np.array(out)


fig, axs = plt.subplots(1, 2, figsize=(5.1, 1.8))
st_ = np.arange(1, 61)
with np.errstate(over="ignore", invalid="ignore"):
    s1, s784 = run_sgd(1, 1e-2), run_sgd(784, 1e-2)
a1, a784 = run_adam(1, 1e-2, steps=60, signed=True), run_adam(784, 1e-2, steps=60, signed=True)
axs[0].plot(st_, s1, color=C_AE, label="c = 1")
axs[0].plot(st_, np.minimum(s784, 1e12), color=C_VAE, label="c = 784")
axs[0].set_title("SGD momentum 0,9, lr = $10^{-2}$")
axs[1].plot(st_, a1, color=C_AE, lw=2.4, alpha=0.5, label="c = 1")
axs[1].plot(st_, a784, "--", color=C_VAE, label="c = 784")
axs[1].set_title("Adam, lr = $10^{-2}$")
for ax in axs:
    ax.set_xlabel("bước")
    ax.legend(frameon=False, loc="upper right")
axs[0].set_yscale("log")
axs[0].set_ylabel("|θ| (log)")
axs[0].set_ylim(1e-3, 1e12)
axs[1].set_ylabel("θ")
axs[1].set_ylim(0, 1.05)
fmt_axis(axs[1], "y")
fig.tight_layout(w_pad=1.0)
save(fig, "sgd_adam.pdf")
M("toyAdamDiff", f"{np.max(np.abs(a1 - a784)):.0e}")
M("toySgdEnd", f"{s784[-1]:.0e}")

# ---------------------------------------------------------------- 8. Số khác dùng trong lời văn
M("buocEpoch", str(55000 // 128))
with open(os.path.join(OUT, "so_lieu.tex"), "w") as f:
    f.write("% Sinh tự động bởi fig.py, không sửa tay\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\so{k}}}{{{v}}}\n")
for k, v in macros.items():
    print(f"{k:14s} {v}")

# ---------------------------------------------------------------- 9. Một chữ số thật cắt từ lưới ảnh VAE z=32 epoch 30 (minh họa ảnh 28x28)
img = plt.imread(os.path.join(RES, "E1-VAE-z32-s0", "samples_epoch30.png"))[..., :3].mean(2)
plt.imsave(os.path.join(OUT, "chu_so.png"), img[223:285, 3:65], cmap="gray", vmin=0, vmax=1)
