"""Hình cho bộ slide tự học của Tươi (đo chất lượng ảnh sinh và phần mở rộng).

Chạy: python3 fig.py   (make.sh tự gọi). Ghi PDF vào hinh/ và số tính được vào hinh/so.tex.
Số thật đọc từ nhat_ky_thi_nghiem.csv của kho mã (dòng cuối của mỗi run_id là kết quả mới nhất).
Hình minh họa (1 chiều, 2 chiều, precision/recall, thiên lệch theo N) dùng dữ liệu đồ chơi, ghi rõ trên slide.
"""
import json
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
# numpy 2 + Accelerate trên macOS báo cảnh báo giả "divide by zero in matmul"; kết quả vẫn đúng (kiểm: FD trường hợp A = 2² + 1² = 5)
warnings.filterwarnings("ignore", message=".*encountered in matmul")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from matplotlib.ticker import FuncFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "../../.."))
OUT = os.path.join(HERE, "hinh")
os.makedirs(OUT, exist_ok=True)
sys.dont_write_bytecode = True          # không ghi __pycache__ vào kho mã
sys.path.insert(0, REPO)
from src.eval.fid import frechet_distance  # noqa: E402  (đúng hàm của nhóm)

plt.rcParams.update({"font.family": "Arial", "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
C = {"AE": "#4C72B0", "VAE": "#DD8452", "DCGAN": "#55A868", "real": "#333333", "gen": "#C44E52"}


def vn(x, nd=2):
    """Số kiểu Việt Nam: dấu phẩy thập phân."""
    return f"{x:.{nd}f}".replace(".", ",")


comma = FuncFormatter(lambda v, _: (f"{v:g}").replace(".", ","))
SO = []                                       # macro LaTeX: số do mã tính


def so(name, val):
    SO.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ------------------------------------------------------------------ nhật ký
log = pd.read_csv(os.path.join(REPO, "nhat_ky_thi_nghiem.csv"))
log = log.drop_duplicates("run_id", keep="last")
cfg = {r.run_id: json.loads(r.config_json) for r in log.itertuples()}


def rows(prefix_list):
    return log[log.run_id.isin(prefix_list)]


# ================================================================== 1. Fréchet 1 chiều
m1, s1, m2, s2 = 0.0, 1.0, 2.0, 0.5
fd1 = frechet_distance(np.array([m1]), np.array([[s1 ** 2]]), np.array([m2]), np.array([[s2 ** 2]]))
so("fdMotChieu", vn(fd1))
x = np.linspace(-4, 5, 400)
g = lambda x, m, s: np.exp(-(x - m) ** 2 / (2 * s * s)) / (s * np.sqrt(2 * np.pi))  # noqa: E731
fig, ax = plt.subplots(figsize=(2.5, 1.95))
ax.plot(x, g(x, m1, s1), color=C["real"], lw=2, label="ảnh thật: N(0; 1²)")
ax.plot(x, g(x, m2, s2), color=C["gen"], lw=2, label="ảnh sinh: N(2; 0,5²)")
ax.annotate("", xy=(m2, 0.93), xytext=(m1, 0.93), arrowprops=dict(arrowstyle="<->", color="k"))
ax.text(1, 0.97, r"$\mu_2-\mu_1=2$", ha="center", fontsize=9)
ax.set_ylim(0, 1.08); ax.set_xlabel("đặc trưng (1 chiều)"); ax.set_ylabel("mật độ")
ax.yaxis.set_major_formatter(comma); ax.text(-1.2, 0.36, "thật", color=C["real"], ha="right", fontsize=9)
ax.text(2.45, 0.6, "sinh", color=C["gen"], fontsize=9)
save(fig, "fd_1d.pdf")


# ================================================================== 2. Fréchet 2 chiều: ba trường hợp
def ellipse(ax, m, S, color, ls="-"):
    w, v = np.linalg.eigh(S)
    ang = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
    for k in (1, 2):
        ax.add_patch(Ellipse(m, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, fill=False, color=color, lw=1.5, ls=ls))


rng = np.random.default_rng(0)
cases = [("lệch tâm", np.zeros(2), np.eye(2), np.array([2.0, 1.0]), np.eye(2)),
         ("lệch hình", np.zeros(2), np.eye(2), np.zeros(2), np.array([[2.5, 1.2], [1.2, 0.8]])),
         ("lệch cả hai", np.zeros(2), np.eye(2), np.array([1.5, -1.0]), np.array([[0.3, 0.0], [0.0, 0.3]]))]
fig, axs = plt.subplots(1, 3, figsize=(4.9, 1.9))
for k, (title, ma, Sa, mb, Sb) in enumerate(cases):
    ax = axs[k]
    A = rng.multivariate_normal(ma, Sa, 300); B = rng.multivariate_normal(mb, Sb, 300)
    ax.scatter(A[:, 0], A[:, 1], s=3, color=C["real"], alpha=0.35)
    ax.scatter(B[:, 0], B[:, 1], s=3, color=C["gen"], alpha=0.35)
    ellipse(ax, ma, Sa, C["real"]); ellipse(ax, mb, Sb, C["gen"], "--")
    d = mb - ma
    fd = frechet_distance(ma, Sa, mb, Sb)
    tr = fd - d @ d
    ax.set_title(f"{title}\nFD = {vn(d @ d)} + {vn(tr)}\n= {vn(fd)}", fontsize=9)
    ax.set_xlim(-4.5, 5); ax.set_ylim(-4.5, 4.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    so("fdHai" + "ABC"[k], vn(fd))
save(fig, "fd_2d.pdf")

# ================================================================== 3. căn ma trận: đối xứng hóa so với scipy.linalg.sqrtm
import scipy.linalg  # noqa: E402

rng = np.random.default_rng(1)
d, n = 256, 200                                     # n < d: hiệp phương sai suy biến, như FID với ít ảnh
X = rng.standard_normal((n, d)) @ rng.standard_normal((d, d)) / np.sqrt(d)
Y = rng.standard_normal((n, d)) @ rng.standard_normal((d, d)) / np.sqrt(d) + 0.1
mx, Sx, my, Sy = X.mean(0), np.cov(X, rowvar=False), Y.mean(0), np.cov(Y, rowvar=False)
t = time.perf_counter(); fd_e = frechet_distance(mx, Sx, my, Sy); t_e = time.perf_counter() - t
t = time.perf_counter(); cm = scipy.linalg.sqrtm(Sx @ Sy); t_s = time.perf_counter() - t
imag = float(np.max(np.abs(np.imag(cm)))) if np.iscomplexobj(cm) else 0.0
fd_s = float((mx - my) @ (mx - my) + np.trace(Sx) + np.trace(Sy) - 2 * np.trace(cm).real)
rank = int(np.linalg.matrix_rank(Sx))
so("sqD", str(d)); so("sqN", str(n)); so("sqRank", str(rank))
so("sqFdEig", vn(fd_e, 4)); so("sqFdScipy", vn(fd_s, 4))
so("sqImag", f"{imag:.1e}".replace(".", ",").replace("e-0", "e-").replace("e+0", "e+"))
so("sqComplex", "có" if np.iscomplexobj(cm) else "không")
so("sqTimeEig", vn(t_e * 1000, 0)); so("sqTimeScipy", vn(t_s * 1000, 0))

# ================================================================== 4. thiên lệch theo N (đồ chơi): hai tập CÙNG phân bố
rng = np.random.default_rng(2)
d = 64
L = rng.standard_normal((d, d)) / np.sqrt(d)
S_true = L @ L.T + 0.05 * np.eye(d)
m_true = np.zeros(d)
Ns = [250, 500, 1000, 2000, 5000, 10000, 20000]
vals = []
for N in Ns:
    reps = [frechet_distance(*((lambda Z: (Z.mean(0), np.cov(Z, rowvar=False)))(rng.multivariate_normal(m_true, S_true, N))), m_true, S_true)
            for _ in range(5)]
    vals.append((np.mean(reps), np.std(reps)))
vals = np.array(vals)
fig, axs = plt.subplots(1, 2, figsize=(4.6, 1.3))
axs[0].errorbar(Ns, vals[:, 0], yerr=vals[:, 1], marker="o", color=C["gen"], ms=4, capsize=2)
axs[0].set_xscale("log"); axs[0].set_xlabel("số mẫu N (thang log)"); axs[0].set_ylabel("FD ước lượng")
axs[0].set_title("cùng phân bố: FD thật = 0", fontsize=9)
axs[1].plot(1 / np.array(Ns), vals[:, 0], "o", color=C["gen"], ms=4)
k = np.polyfit(1 / np.array(Ns), vals[:, 0], 1)
xx = np.linspace(0, 1 / Ns[0], 50); axs[1].plot(xx, np.polyval(k, xx), "--", color="k", lw=1)
axs[1].set_xlabel("1/N"); axs[1].set_title(f"đường thẳng, chặn ≈ {vn(k[1], 3)}", fontsize=9)
for ax in axs:
    ax.yaxis.set_major_formatter(comma)
axs[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.4f}".rstrip("0").rstrip(".").replace(".", ",")))
axs[1].tick_params(axis="x", labelsize=9)
save(fig, "fid_bias.pdf")
so("biasTenK", vn(vals[Ns.index(10000), 0], 4)); so("biasOneK", vn(vals[Ns.index(1000), 0], 3)); so("biasD", str(d))


# ================================================================== 5. precision và recall (k-NN, Kynkäänniemi 2019), đồ chơi 2D
def knn_radius(P, k=3):
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    return np.sort(D, axis=1)[:, k]                       # cột 0 là chính nó


def inside(Q, P, r):
    D = np.linalg.norm(Q[:, None] - P[None], axis=2)
    return (D <= r[None]).any(1)


def pr(real, gen, k=3):
    return inside(gen, real, knn_radius(real, k)).mean(), inside(real, gen, knn_radius(gen, k)).mean()


rng = np.random.default_rng(3)
real = rng.standard_normal((400, 2))
genA = rng.standard_normal((400, 2)) * 0.35 + np.array([0.6, 0.3])       # gọn, nằm trong vùng thật
genB = rng.standard_normal((400, 2)) * 2.0                                # tỏa rộng, phủ hết nhưng nhiều điểm ngoài
fig, axs = plt.subplots(1, 2, figsize=(4.6, 1.95))
for ax, gen, name in ((axs[0], genA, "A"), (axs[1], genB, "B")):
    p, r = pr(real, gen)
    ax.scatter(real[:, 0], real[:, 1], s=3, color=C["real"], alpha=0.45, label="thật")
    ax.scatter(gen[:, 0], gen[:, 1], s=3, color=C["gen"], alpha=0.45, label="sinh")
    ax.set_title(f"mô hình {name}\nprecision {vn(p)}, recall {vn(r)}", fontsize=9)
    ax.set_xlim(-6, 6); ax.set_ylim(-4.5, 4.5); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    so("pr" + name + "P", vn(p)); so("pr" + name + "R", vn(r))
save(fig, "pr_toy.pdf")

# ================================================================== 6. E3: FID và FD-MNIST, ba họ ở z = 32
E3 = {"AE": [f"E1-AE-z32-s{s}-eval" for s in range(3)], "VAE": [f"E1-VAE-z32-s{s}-eval" for s in range(3)],
      "DCGAN": [f"E4-DCGAN-z32-baseline-s{s}-eval" for s in range(3)]}
fig, axs = plt.subplots(1, 2, figsize=(4.4, 1.3))
for ax, col, lab in ((axs[0], "fid", "FID (Inception)"), (axs[1], "fid_clf", "FD-MNIST (bộ phân loại)")):
    for i, (m, ids) in enumerate(E3.items()):
        v = rows(ids)[col].astype(float).values
        ax.bar(i, v.mean(), yerr=v.std(ddof=1), color=C[m], capsize=3, width=0.6)
        ax.scatter([i] * len(v), v, s=8, color="k", zorder=3)
        ax.text(i, v.mean() + v.std(ddof=1) + (4 if col == "fid" else 9), vn(v.mean(), 1), ha="center", fontsize=9)
    ax.set_xticks(range(3)); ax.set_xticklabels(list(E3)); ax.set_title(lab, fontsize=9)
    ax.set_ylim(0, 85 if col == "fid" else 215)
save(fig, "e3_bars.pdf")

# histogram nhãn E3 (seed 0)
fig, axs = plt.subplots(1, 3, figsize=(5.0, 1.5), sharey=True)
for ax, (m, ids) in zip(axs, E3.items()):
    c = cfg[ids[0]]
    h = np.array(c["hist"]) / sum(c["hist"]) * 100
    ax.bar(range(10), h, color=C[m])
    ax.axhline(10, color="k", ls="--", lw=0.8); ax.axhline(1, color="r", ls=":", lw=1)
    ax.set_xticks(range(10)); ax.set_title(f"{m}: H = {vn(c['entropy_bits'])} bit", fontsize=9)
    ax.tick_params(axis="x", labelsize=9)
fig.supxlabel("nhãn do bộ phân loại gán (seed 0; vạch đứt 10%, vạch đỏ 1%)", fontsize=9, y=-0.13)
axs[0].set_ylabel("% ảnh sinh"); axs[0].yaxis.set_major_formatter(comma)
save(fig, "e3_hist.pdf")
ae_h = cfg[E3["AE"][0]]["hist"]
so("aeHistMin", vn(min(ae_h) / 100, 2)); so("aeHistMax", vn(max(ae_h) / 100, 2))
so("aeHistMinCls", str(int(np.argmin(ae_h)))); so("aeHistMaxCls", str(int(np.argmax(ae_h))))
for m, ids in E3.items():
    so("conf" + m.replace("DC", "Dc"), vn(np.mean([cfg[i]["mean_conf"] for i in ids]), 3))

# ================================================================== 7. E5: hai thước đo xếp AE và VAE ngược nhau
E5 = {m: [f"E5-{m}-z32-s{s}-eval" for s in range(3)] for m in ("AE", "VAE", "DCGAN")}
fig, ax = plt.subplots(figsize=(2.4, 2.0))
for m, ids in E5.items():
    r = rows(ids)
    ax.scatter(r.fid.astype(float), r.fid_clf.astype(float), color=C[m], s=16, label=m)
ax.set_xlabel("FID"); ax.set_ylabel("FD-phân loại"); ax.set_title("Fashion-MNIST, từng seed", fontsize=9)
ax.set_xlim(0, 100); ax.set_ylim(0, 140)
ax.legend(frameon=False, fontsize=9, loc="center left", bbox_to_anchor=(0, 0.62))
ax.annotate("AE: FID kém hơn,\nFD tốt hơn", xy=(86, 70), xytext=(45, 25), fontsize=9,
            arrowprops=dict(arrowstyle="->", lw=0.8))
save(fig, "e5_scatter.pdf")

FASH = ["Áo phông", "Quần", "Áo len", "Váy", "Áo khoác", "Dép quai", "Sơ mi", "Giày TT", "Túi", "Bốt"]
fig, ax = plt.subplots(figsize=(5.0, 1.6))
w = 0.27
for j, m in enumerate(("AE", "VAE", "DCGAN")):
    h = np.mean([np.array(cfg[i]["hist"]) for i in E5[m]], axis=0) / 100
    ax.bar(np.arange(10) + (j - 1) * w, h, w, color=C[m], label=m)
ax.axhline(10, color="k", ls="--", lw=0.8)
ax.set_xticks(range(10)); ax.set_xticklabels(FASH, fontsize=9, rotation=25, ha="right"); ax.set_ylabel("% ảnh sinh (tb 3 seed)")
ax.set_ylim(0, 22)
ax.legend(frameon=False, ncol=3, fontsize=9, loc="upper center")
save(fig, "e5_hist.pdf")
vae5 = np.mean([np.array(cfg[i]["hist"]) for i in E5["VAE"]], axis=0) / 100
ae5 = np.mean([np.array(cfg[i]["hist"]) for i in E5["AE"]], axis=0) / 100
so("vaeSandal", vn(vae5[5], 1)); so("vaeShirt", vn(vae5[6], 1)); so("aeSandal", vn(ae5[5], 1)); so("aeShirt", vn(ae5[6], 1))
so("fashAcc", vn(cfg[E5["AE"][0]]["classifier_test_acc"], 4))

# ================================================================== 8. AUROC: ví dụ tính tay và kết quả E7
norm_s, anom_s = np.array([1.0, 3.0, 4.0]), np.array([2.0, 5.0])
from src.eval.anomaly import auroc  # noqa: E402
so("aurocTay", vn(auroc(anom_s, norm_s), 3))
ths = np.r_[np.inf, np.sort(np.r_[norm_s, anom_s])[::-1], -np.inf]
fpr = [(norm_s >= t).mean() for t in ths]; tpr = [(anom_s >= t).mean() for t in ths]
fig, ax = plt.subplots(figsize=(1.95, 1.85))
ax.fill_between(fpr, tpr, step=None, color=C["gen"], alpha=0.15)
ax.plot(fpr, tpr, "-o", color=C["gen"], ms=4)
ax.plot([0, 1], [0, 1], ":", color="gray")
ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)
ax.text(0.55, 0.15, f"diện tích = {vn(auroc(anom_s, norm_s), 3)}", fontsize=9)
save(fig, "roc_tay.pdf")

E7 = [f"E7-AE-z32-heldout_{d}-s0" for d in range(10)]
au = np.array([float(log.set_index("run_id").loc[i, "auroc"]) for i in E7])
au_b = np.array([cfg[i]["auroc_bce"] for i in E7])
fig, ax = plt.subplots(figsize=(5.0, 1.7))
ax.bar(np.arange(10) - 0.18, au, 0.36, color=C["AE"], label="điểm = MSE (cột chính)")
ax.bar(np.arange(10) + 0.18, au_b, 0.36, color="#8DA0CB", label="điểm = BCE")
ax.axhline(0.5, color="k", ls="--", lw=0.8); ax.text(1, 0.53, "đoán mò", fontsize=9, ha="center")
for d_, v in enumerate(au):
    ax.text(d_ - 0.18, v + 0.02, vn(v, 2), ha="center", fontsize=9)
ax.set_xticks(range(10)); ax.set_xlabel("chữ số bị loại khỏi tập huấn luyện"); ax.set_ylabel("AUROC")
ax.set_ylim(0, 1.22); ax.set_yticks([0, 0.25, 0.5, 0.75, 1]); ax.yaxis.set_major_formatter(comma)
ax.legend(frameon=False, fontsize=9, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.04))
save(fig, "e7_auroc.pdf")
so("aurocMean", vn(au.mean(), 3)); so("aurocStd", vn(au.std(ddof=1), 3)); so("aurocBceOne", vn(au_b[1], 3))

mn = np.array([cfg[i]["mse_normal"] for i in E7]) * 1000
ma_ = np.array([cfg[i]["mse_anomaly"] for i in E7]) * 1000
fig, ax = plt.subplots(figsize=(5.0, 1.55))
ax.plot(range(10), mn, "o-", color=C["real"], label="ảnh bình thường (9 chữ số đã học)")
ax.plot(range(10), ma_, "s-", color=C["gen"], label="ảnh bất thường (chữ số bị loại)")
ax.annotate("chữ số 1: bất thường tái tạo TỐT hơn", xy=(1, ma_[1]), xytext=(2.0, 0.6), fontsize=9,
            arrowprops=dict(arrowstyle="->", lw=0.8))
ax.set_xticks(range(10)); ax.set_xlabel("chữ số bị loại"); ax.set_ylabel(r"MSE/pixel ($\times 10^{-3}$)")
ax.yaxis.set_major_formatter(comma); ax.legend(frameon=False, fontsize=9, loc="upper left")
ax.set_ylim(0, 12)
save(fig, "e7_mse.pdf")
so("mseNormOne", vn(mn[1], 2)); so("mseAnomOne", vn(ma_[1], 2))
so("nAnomOne", str(cfg[E7[1]]["n_anomaly"])); so("nNormOne", str(cfg[E7[1]]["n_normal"]))

# ================================================================== 9. entropy: ví dụ
def H(p):
    p = np.asarray(p, float); p = p[p > 0] / p.sum(); return float(-(p * np.log2(p)).sum())


so("entDeu", vn(H([1] * 10))); so("entHai", vn(H([1, 1]))); so("entAeSeed", vn(H(ae_h), 2))
so("entLech", vn(H([0.5] + [0.5 / 9] * 9), 2))

with open(os.path.join(OUT, "so.tex"), "w") as f:
    f.write("% Sinh tự động bởi fig.py, đừng sửa tay\n" + "\n".join(SO) + "\n")
print("fig.py: xong", len(SO), "số;", sorted(os.listdir(OUT)))
