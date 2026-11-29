"""Hình và số liệu cho bộ slide tự học của Trương Tuấn Nghĩa (bộ chạy, nhật ký, tái lập, siêu tham số).

Chạy: python3 fig.py   (make.sh tự gọi). Đọc KHÔNG ghi kho mã:
  - ke_hoach_lan_chay.csv, nhat_ky_thi_nghiem.csv, results/E1-{AE,VAE}-z32-s{0,1,2}/history.json
Ghi vào hinh/: các hình PDF và các tệp .tex nhỏ (macro số liệu, bảng) để số trong slide đọc từ nhật ký, không gõ tay.
Các hình bộ tối ưu (quỹ đạo trên hàm bậc hai) là ví dụ đồ chơi tính bằng numpy, không phải kết quả thí nghiệm.
"""
import csv
import json
import math
import os
import statistics as st
from collections import Counter, OrderedDict

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.ticker import FuncFormatter        # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(HERE, "hinh")
os.makedirs(OUT, exist_ok=True)

NAVY, RED, GREEN, GRAY, ORANGE = "#1f3b73", "#c0392b", "#2e7d32", "#7f7f7f", "#e67e22"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def vn(x, dec):
    """Số có dấu phẩy thập phân, dạng dùng được cả trong chế độ toán ({,})."""
    return f"{x:.{dec}f}".replace(".", "{,}")


def comma_axis(ax, which="both"):
    f = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    if which in ("x", "both"):
        ax.xaxis.set_major_formatter(f)
    if which in ("y", "both"):
        ax.yaxis.set_major_formatter(f)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


macros = OrderedDict()


def mac(name, value):
    macros[name] = value


# ------------------------------------------------------------------ 1. kế hoạch
plan = list(csv.DictReader(open(os.path.join(REPO, "ke_hoach_lan_chay.csv"), encoding="utf-8")))
main_plan = [r for r in plan if r["loai"] != "khao_sat"]
e9 = [r for r in plan if r["experiment"] == "E9"]
mac("soKeHoach", str(len(main_plan)))
mac("soBatBuoc", str(sum(r["loai"] == "bat_buoc" for r in plan)))
mac("soNangCao", str(sum(r["loai"] == "nang_cao" for r in plan)))
mac("soEchin", str(len(e9)))
nguoi = Counter(r["ghi_chu"].split(";")[0].strip() for r in e9)
for k, key in (("Long", "Long"), ("Tân", "Tan"), ("Nghĩa", "Nghia"), ("Tươi", "Tuoi")):
    mac("eChin" + key, str(nguoi[k]))

rows = []
for exp in sorted({r["experiment"] for r in plan}):
    rs = [r for r in plan if r["experiment"] == exp]
    loai = {"bat_buoc": "bắt buộc", "nang_cao": "mở rộng", "khao_sat": "khảo sát"}[rs[0]["loai"]]
    models = ", ".join(sorted({r["model"] for r in rs}, key=["AE", "VAE", "CVAE", "DCGAN", "CGAN"].index))
    seeds = len({r["seed"] for r in rs})
    rows.append(f"{exp} & {loai} & {models} & {seeds} & {len(rs)} \\\\")
with open(os.path.join(OUT, "bang_ke_hoach.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(rows) + "\n")

# Phần của Nghĩa trong E9
mine = [r for r in e9 if r["ghi_chu"].split(";")[0].strip() == "Nghĩa"]
grp = OrderedDict()
for r in mine:
    grp.setdefault((r["model"], r["variant"], r["epochs"]), []).append(r["seed"])
lines = []
for (m, v, ep), seeds in grp.items():
    lines.append(f"{m} & \\texttt{{{v.replace('_', chr(92) + '_')}}} & {ep} & {', '.join(seeds)} \\\\")
with open(os.path.join(OUT, "bang_nghia_e9.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
mac("eChinNghiaNhom", str(len(grp)))

# ------------------------------------------------------------------ 2. nhật ký: tái lập
log = list(csv.DictReader(open(os.path.join(REPO, "nhat_ky_thi_nghiem.csv"), encoding="utf-8")))
mac("soDong", str(len(log)))
mac("soCot", str(len(log[0])))
cnt = Counter(r["run_id"] for r in log)
dups = [k for k, v in cnt.items() if v > 1]
METRICS = ["recon_mse", "bce", "kl", "active_units", "auroc", "fid", "fid_clf", "loss_g_last", "loss_d_last"]
by_exp = OrderedDict()
worst = (0.0, "", "")
n_exact = 0
for rid in dups:
    rs = [r for r in log if r["run_id"] == rid]
    a, b = rs[0], rs[-1]
    mx = 0.0
    for c in METRICS:
        if a[c] and b[c]:
            fa, fb = float(a[c]), float(b[c])
            d = 0.0 if fa == fb else abs(fa - fb) / max(abs(fa), abs(fb))
            if d > mx:
                mx = d
            if d > worst[0]:
                worst = (d, rid, c, a[c], b[c])
    n_exact += mx == 0.0
    e = by_exp.setdefault(a["experiment"], [0, 0, 0.0])
    e[0] += 1
    e[1] += mx == 0.0
    e[2] = max(e[2], mx)
mac("soChayLai", str(len(dups)))
mac("soTrungHet", str(n_exact))
mac("lechMaxSo", vn(worst[0] * 1e9, 1))
mac("lechMaxId", worst[1].replace("_", r"\_"))
mac("lechMaxA", worst[3][:14].replace(".", "{,}"))
mac("lechMaxB", worst[4][:14].replace(".", "{,}"))
kern = lambda r: json.loads(r["config_json"] or "{}").get("kaggle_kernel", "")     # noqa: E731
mac("soKernel", str(len({kern(r) for r in log})))
mac("soTaiKhoan", str(len({kern(r).split("/")[0] for r in log})))
mac("thietBi", ", ".join(sorted({r["device"] for r in log})))
mac("phienBanTorch", ", ".join(sorted({r["torch_version"] for r in log})).replace("+", r"+"))
mac("soOk", str(sum(r["status"] == "ok" for r in log)))
lines = []
for exp, (n, ex, mx) in by_exp.items():
    m = "0" if mx == 0 else (r"$" + vn(mx * 1e9, 1) + r"\cdot 10^{-9}$" if mx >= 1e-9 else r"$" + vn(mx * 1e10, 1) + r"\cdot 10^{-10}$")
    lines.append(f"{exp} & {n} & {ex} & {m} \\\\")
with open(os.path.join(OUT, "bang_tai_lap.tex"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")

# ------------------------------------------------------------------ 3. tính tay độ lệch chuẩn (FID 3 seed, GAN baseline)
last = OrderedDict()
for r in log:
    last[r["run_id"]] = r
fids = [float(last[f"E4-DCGAN-z32-baseline-s{s}-eval"]["fid"]) for s in range(3)]
m = st.fmean(fids)
dev = [x - m for x in fids]
ss = sum(d * d for d in dev)
for i, (x, d) in enumerate(zip(fids, dev)):
    mac(f"fid{'abc'[i]}", vn(x, 3))
    mac(f"dev{'abc'[i]}", vn(d, 3))
    mac(f"sq{'abc'[i]}", vn(d * d, 3))
mac("fidMean", vn(m, 3))
mac("fidSS", vn(ss, 3))
mac("fidVar", vn(ss / 2, 3))
mac("fidStd", vn(math.sqrt(ss / 2), 3))
mac("fidStdN", vn(math.sqrt(ss / 3), 3))
lrd = [float(last[f"E4-DCGAN-z32-lr_d_1e-3-s{s}-eval"]["fid"]) for s in range(3)]
mac("lrdMean", vn(st.fmean(lrd), 3))
mac("lrdStd", vn(st.stdev(lrd), 3))
mac("lrdDiff", vn(st.fmean(lrd) - m, 3))
se = math.sqrt(st.variance(lrd) / 3 + st.variance(fids) / 3)
mac("lrdSE", vn(se, 2))
mac("lrdT", vn((st.fmean(lrd) - m) / se, 2))
nobn = [float(last[f"E4-DCGAN-z32-no_bn-s{s}-eval"]["fid"]) for s in range(3)]
mac("nobnMean", vn(st.fmean(nobn), 1))
mac("nobnStd", vn(st.stdev(nobn), 1))
mac("nobnDiff", vn(st.fmean(nobn) - m, 1))

# ------------------------------------------------------------------ 4. 30 epoch đã đủ chưa (val_mse theo epoch)
fig, axes = plt.subplots(1, 2, figsize=(6.2, 1.95))
for ax, model, col in zip(axes, ("AE", "VAE"), (NAVY, RED)):
    curves = []
    for s in range(3):
        h = json.load(open(os.path.join(REPO, "results", f"E1-{model}-z32-s{s}", "history.json")))["history"]
        v = [e["val_mse"] for e in h]
        curves.append(v)
        ax.plot(range(1, len(v) + 1), v, color=col, alpha=0.35 + 0.2 * s, lw=1.2, label=f"seed {s}")
    mean = np.mean(np.array(curves), axis=0)
    e20, e30 = mean[19], mean[29]
    drop = (e20 - e30) / e20 * 100
    mac(f"hoiTu{model}Hai", vn(e20 * 1000, 2))
    mac(f"hoiTu{model}Ba", vn(e30 * 1000, 2))
    mac(f"hoiTu{model}Giam", vn(drop, 1))
    ax.plot([20, 30], [e20, e30], "o", color="black", ms=4, zorder=5)
    ax.axvspan(20, 30, color=GRAY, alpha=0.12)
    ax.set_title(f"{model}, z = 32: giảm {drop:.1f}% từ epoch 20 đến 30".replace(".", ","))
    ax.set_xlabel("epoch")
    ax.set_ylabel("val_mse (MSE/pixel)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.4f}".replace(".", ",")))
    ax.set_ylim(e30 * 0.9, max(max(c) for c in curves) * 1.02)
    if model == "AE":
        ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
save(fig, "hoi_tu_30_epoch.pdf")

# ------------------------------------------------------------------ 5. bộ tối ưu: ví dụ đồ chơi
def run_opt(grad, x0, name, lr, steps, mom=0.9, b1=0.9, b2=0.999, eps=1e-8):
    x = np.array(x0, float)
    path = [x.copy()]
    buf = np.zeros_like(x)
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    for t in range(1, steps + 1):
        g = grad(x)
        if name == "gd":
            x = x - lr * g
        elif name == "mom":                    # dạng của torch.optim.SGD: b <- mu b + g; x <- x - lr b
            buf = mom * buf + g
            x = x - lr * buf
        elif name == "adam":
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
            x = x - lr * mh / (np.sqrt(vh) + eps)
        path.append(x.copy())
        if not np.all(np.isfinite(x)) or np.abs(x).max() > 1e6:
            break
    return np.array(path)


# 5a. Một chiều: f(x) = x^2, x_{t+1} = (1 - 2 eta) x_t
fig, ax = plt.subplots(figsize=(3.2, 1.95))
for eta, col in ((0.1, NAVY), (0.45, GREEN), (0.9, ORANGE), (1.05, RED)):
    xs = [1.0]
    for _ in range(12):
        xs.append((1 - 2 * eta) * xs[-1])
    ax.plot(range(len(xs)), xs, "o-", ms=3, lw=1.1, color=col, label=f"η = {eta:g}".replace(".", ","))
ax.axhline(0, color="black", lw=0.6)
ax.set_ylim(-2.2, 2.2)
ax.set_xlabel("bước t")
ax.set_ylabel("$x_t$")
comma_axis(ax)
ax.set_xticks(range(0, 13, 2))
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=8.5)
fig.tight_layout()
save(fig, "gd_1d.pdf")

# 5b. Quỹ đạo trên f = x^2 + 10 y^2
A = np.array([1.0, 10.0])
f2 = lambda p: (A * p ** 2).sum()                     # noqa: E731
g2 = lambda p: 2 * A * p                              # noqa: E731
x0 = [-4.0, 1.6]
STEPS = 80
cfgs = [("GD, η = 0,02", "gd", 0.02, NAVY), ("momentum 0,9, η = 0,02", "mom", 0.02, GREEN), ("Adam, α = 0,1", "adam", 0.1, RED)]
paths = {lbl: run_opt(g2, x0, nm, lr, STEPS) for lbl, nm, lr, _ in cfgs}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 2.05), gridspec_kw={"width_ratios": [1.45, 1]})
X, Y = np.meshgrid(np.linspace(-4.5, 4.5, 300), np.linspace(-2, 2, 200))
a1.contour(X, Y, X ** 2 + 10 * Y ** 2, levels=[0.25, 1, 2.5, 5, 9, 14, 20, 28], colors=GRAY, linewidths=0.5)
for lbl, nm, lr, col in cfgs:
    p = paths[lbl]
    a1.plot(p[:, 0], p[:, 1], "o-", ms=2, lw=0.9, color=col, label=lbl)
a1.plot(*x0, "ks", ms=4)
a1.plot(0, 0, "k*", ms=7)
a1.set_xlabel("x")
a1.set_ylabel("y")
a1.set_aspect("equal")
comma_axis(a1)
for lbl, nm, lr, col in cfgs:
    p = paths[lbl]
    a2.semilogy([f2(q) for q in p], color=col, lw=1.3, label=lbl)
a2.set_xlabel("bước t")
a2.set_ylabel("f(x, y)")
a1.legend(frameon=True, framealpha=0.9, fontsize=7.5, loc="lower right")
fig.tight_layout()
save(fig, "quy_dao_bac_hai.pdf")
for lbl, nm, lr, col in cfgs:
    mant, ex = f"{f2(paths[lbl][-1]):.1e}".split("e")
    mac("fCuoi" + {"gd": "Gd", "mom": "Mom", "adam": "Adam"}[nm], mant.replace(".", "{,}") + r"\cdot10^{" + str(int(ex)) + "}")

# 5c. Cùng hàm nhân c: f_c = c (x^2 + 10 y^2), c = 1 và 100; cùng tốc độ học
fig, (a1, a2) = plt.subplots(1, 2, figsize=(6.3, 1.8), sharey=True)
for ax, nm, lr, title in ((a1, "gd", 0.04, "GD, η = 0,04"), (a2, "adam", 0.1, "Adam, α = 0,1")):
    for c, col, ls in ((1, NAVY, "-"), (100, RED, "--")):
        p = run_opt(lambda q, c=c: c * g2(q), x0, nm, lr, 40)
        vals = [f2(q) for q in p]                    # f/c: cùng thang để so
        ax.semilogy(vals, ls, color=col, lw=1.5, label=f"c = {c}")
        if nm == "gd" and c == 100:
            mac("noBuoc", str(len(p) - 1))
    ax.set_title(title)
    ax.set_xlabel("bước t")
    ax.set_ylim(1e-3, 1e7)
    ax.legend(frameon=False, loc="upper right" if nm == "gd" else "lower left")
a1.set_ylabel("f(x, y) / c")
fig.tight_layout()
save(fig, "bat_bien_thang.pdf")

# 5d. Lịch cosine theo epoch (đúng công thức của src/hparams.py::set_epoch_lr)
E = 30
ep = np.arange(1, E + 1)
lr_cos = 0.5 * (1 + np.cos(np.pi * (ep - 1) / E))
fig, ax = plt.subplots(figsize=(3.2, 2.0))
ax.step(ep, np.ones(E), where="post", color=GRAY, lw=1.2, label="không lịch (gốc)")
ax.plot(ep, lr_cos, "o-", ms=2.5, color=NAVY, lw=1.2, label="cosine")
for e_ in (1, 16, 30):
    ax.annotate(f"{lr_cos[e_ - 1]:.3f}".replace(".", ","), (e_, lr_cos[e_ - 1]), textcoords="offset points",
                xytext=(4, 6), fontsize=8.5)
ax.set_xlabel("epoch e")
ax.set_ylabel("lr / lr gốc")
ax.set_ylim(-0.05, 1.18)
comma_axis(ax)
ax.legend(frameon=False, loc="lower left", fontsize=8.5, bbox_to_anchor=(0.0, 0.05))
fig.tight_layout()
save(fig, "cosine.pdf")
mac("cosCuoi", vn(lr_cos[-1], 5))
mac("cosTb", vn(lr_cos.mean(), 3))
mac("cosVaeCuoi", vn(lr_cos[-1] * 1e3, 2))                 # đơn vị 10^-6 khi lr gốc 10^-3

# 5e. Số bước mỗi epoch
N_TRAIN = 55000
for bs, key in ((64, "Sau"), (128, "Mot"), (256, "Hai")):
    mac("buoc" + key, str(N_TRAIN // bs))
    mac("bo" + key, str(N_TRAIN - (N_TRAIN // bs) * bs))
mac("buocBaMuoi", f"{(N_TRAIN // 128) * 30:,}".replace(",", r"\,"))
mac("buocBaMuoiSo", str((N_TRAIN // 128) * 30))
shrink = math.exp(-(N_TRAIN // 128) * 30 * 1e-3 * 1e-2)
mac("adamwCo", vn(shrink, 3))
mac("bceDau", vn(784 * math.log(2), 1))

with open(os.path.join(OUT, "so_lieu.tex"), "w", encoding="utf-8") as f:
    f.write("% Sinh bởi fig.py từ nhật ký và kế hoạch; không sửa tay.\n")
    for k, v in macros.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(f"fig.py: {len(macros)} macro, hình trong {OUT}")
for k, v in macros.items():
    print(f"  {k} = {v}")
