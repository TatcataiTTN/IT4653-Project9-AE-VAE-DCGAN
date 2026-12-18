"""Hình và bảng của đợt 2 (E10 đến E15), sinh từ nhật ký và results/, không gõ số tay.

    python3 tools/ve_hinh_dot2.py                 # ghi results/dot2/*.png, results/dot2/so_lieu_dot2.json, results/dot2/bang_dot2.md

Mọi khoảng tin cậy là bootstrap 95% theo SEED (src/stats.py). Ngưỡng "hỏng" của GAN đặt trước khi chạy (De_xuat mục 7.5):
loss không hữu hạn; FD-MNIST nhẹ cuối > 1,5 lần mức tốt nhất của chính lượt; entropy nhãn cuối < 2,5 bit; số lớp có mặt cuối < 8.
"""
import csv
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.stats import mean_ci, permutation_p, welch  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

RES = os.environ.get("DOT2_RES", os.path.join(ROOT, "results"))          # biến môi trường chỉ để chạy thử trên dữ liệu khác
OUT = os.environ.get("DOT2_OUT", os.path.join(RES, "dot2"))
LOG_PATH = os.environ.get("DOT2_LOG", os.path.join(ROOT, "nhat_ky_thi_nghiem.csv"))
plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11, "figure.dpi": 100,
                     "axes.spines.top": False, "axes.spines.right": False})
C = {"AE": "#2b6cb0", "VAE": "#7557b0", "DCGAN": "#c0443f"}
NUM = {}


def vn(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def load_log():
    rows = {}
    for r in csv.DictReader(open(LOG_PATH, encoding="utf-8")):
        r["cfg"] = json.loads(r["config_json"] or "{}")
        rows[r["run_id"]] = r
    return rows


LOG = load_log()
PLAN = [r for r in csv.DictReader(open(os.path.join(ROOT, "ke_hoach_lan_chay.csv"), encoding="utf-8")) if r["loai"] == "dot2"]


def plan(exp, **kw):
    return [r for r in PLAN if r["experiment"] == exp and all(r[k] == str(v) for k, v in kw.items())]


def f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def ev(rid, suf=""):
    return LOG.get(f"{rid}{suf}-eval")


def ci_str(xs, nd=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "—"
    m, lo, hi = mean_ci(xs)
    return f"{vn(m, nd)} [{vn(lo, nd)}; {vn(hi, nd)}] (n={len(xs)})" if len(xs) > 1 else f"{vn(m, nd)} (n=1)"


def hist_json(rid):
    p = os.path.join(RES, rid, "history.json")
    return json.load(open(p)) if os.path.exists(p) else None


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ax in fig.axes:
        plain_log(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=150)
    plt.close(fig)
    print("  hình", name)


def band(ax, xs_list, ys_list, color, label, logy=False):
    """Trung bình theo seed và dải min đến max; các seed có thể dài khác nhau (cắt theo độ dài ngắn nhất)."""
    n = min(len(y) for y in ys_list)
    if n == 0:
        return
    Y = np.array([y[:n] for y in ys_list], float)
    X = np.array(xs_list[0][:n], float)
    ax.plot(X, Y.mean(0), color=color, lw=2, label=label)
    ax.fill_between(X, Y.min(0), Y.max(0), color=color, alpha=0.18, lw=0)
    if logy:
        ax.set_yscale("log")


def grid_strip(paths, titles, name, crop_title=30, scale=1.0):
    """Ghép các lưới ảnh có sẵn (samples_epochXX.png) thành một hàng, kèm tiêu đề."""
    ims = [Image.open(p).convert("RGB") for p in paths if os.path.exists(p)]
    if not ims:
        return
    ims = [im.crop((0, crop_title, im.width, im.height)) for im in ims]
    fig, axes = plt.subplots(1, len(ims), figsize=(2.6 * len(ims) * scale, 2.9 * scale))
    axes = np.atleast_1d(axes)
    for ax, im, t in zip(axes, ims, titles):
        ax.imshow(im)
        ax.set_title(t, fontsize=12)
        ax.axis("off")
    save(fig, name)


# ====================================================================================== E10
def e10():
    res = {}
    for z in (32, 128):
        for r in plan("E10", latent_dim=z):
            row = LOG.get(r["run_id"])
            if not row or row["status"] != "ok":
                continue
            e = ev(r["run_id"]) or {}
            key = (z, r["variant"])
            d = res.setdefault(key, defaultdict(list))
            d["rate"].append(f(row["kl"]))
            d["dist"].append(f(row["bce"]))
            d["mse"].append(f(row["recon_mse"]))
            d["au"].append(f(row["active_units"]))
            d["fid"].append(f(e.get("fid")))
            d["fd"].append(f(e.get("fid_clf")))
            d["lap"].append(f(e.get("cfg", {}).get("lap_var")))
            d["prec"].append(f(e.get("cfg", {}).get("precision")))
            d["rec"].append(f(e.get("cfg", {}).get("recall")))
    if not res:
        print("E10: chưa có số liệu")
        return
    betas = ["0.1", "0.25", "0.5", "1", "2", "4"]
    # F10.1 rate-distortion
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for z, mk in ((32, "o"), (128, "s")):
        pts = [(float(b), res[(z, f"beta_{b}")]) for b in betas if (z, f"beta_{b}") in res]
        if not pts:
            continue
        R = [np.mean([x for x in d["rate"] if x is not None]) for _, d in pts]
        D = [np.mean([x for x in d["dist"] if x is not None]) for _, d in pts]
        ax.plot(R, D, marker=mk, lw=1.6, label=f"β-VAE, z = {z}", color=C["VAE"] if z == 32 else "#b08bd6")
        if z == 32:
            for (b, _), x, y in zip(pts, R, D):
                ax.annotate(f"β = {b:g}".replace(".", ","), (x, y), textcoords="offset points", xytext=(6, 4), fontsize=10)
        for v, col, lab in (("anneal_10", "#1f8a70", "annealing"), ("fb_0.5", "#e08a00", "free bits 0,5")):
            if (z, v) in res:
                d = res[(z, v)]
                ax.scatter([np.mean([x for x in d["rate"] if x is not None])], [np.mean([x for x in d["dist"] if x is not None])],
                           color=col, marker=mk, s=80, zorder=3, label=f"{lab}, z = {z}")
    ae = [f(LOG[k]["bce"]) for k in LOG if k.startswith("E1-AE-z32-s") and not k.endswith("-eval") and LOG[k]["status"] == "ok"]
    ae = [x for x in ae if x is not None]
    if ae:
        ax.axhline(np.mean(ae), color=C["AE"], ls="--", lw=1.4, label="AE z = 32 (E1)")
    ax.set_xlabel("rate: KL (nat/ảnh)")
    ax.set_ylabel("distortion: BCE tái tạo (nat/ảnh)")
    ax.set_title("E10. Đường rate–distortion của VAE")
    ax.legend(frameon=False, fontsize=10)
    save(fig, "E10_rate_distortion.png")
    # F10.2 active units, F10.3 FID & độ nét
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for z, mk in ((32, "o"), (128, "s")):
        bs = [b for b in betas if (z, f"beta_{b}") in res]
        if not bs:
            continue
        x = [float(b) for b in bs]
        for ax, key, lab in ((axes[0], "au", "số chiều hoạt động"), (axes[1], "fid", "FID"), (axes[2], "lap", "độ nét (phương sai Laplacian)")):
            m = [np.nanmean([v for v in res[(z, f'beta_{b}')][key] if v is not None] or [np.nan]) for b in bs]
            ax.plot(x, m, marker=mk, label=f"z = {z}")
            ax.set_xscale("log")
            ax.set_xlabel("β (thang log)")
            ax.set_title(lab)
    axes[0].legend(frameon=False)
    save(fig, "E10_chieu_hoat_dong_fid_do_net.png")
    # F10.4 lưới ảnh theo beta (seed 0, z = 32)
    grid_strip([os.path.join(RES, f"E10-VAE-z32-beta{b}-s0", "samples_epoch30.png") for b in betas],
               [f"β = {b}".replace(".", ",") for b in betas], "E10_luoi_anh_theo_beta.png")
    # F10.5 KL theo epoch
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for v, col, lab in (("beta_1", C["VAE"], "β = 1"), ("anneal_10", "#1f8a70", "annealing 10 epoch"), ("fb_0.5", "#e08a00", "free bits 0,5")):
        H = [hist_json(r["run_id"]) for r in plan("E10", latent_dim=32, variant=v)]
        H = [h["history"] for h in H if h]
        if H:
            band(ax, [[e["epoch"] for e in h] for h in H], [[e["train_kl"] for e in h] for h in H], col, lab)
    ax.set_xlabel("epoch")
    ax.set_ylabel("KL trên tập train (nat/ảnh)")
    ax.set_title("E10. KL theo epoch")
    ax.legend(frameon=False)
    save(fig, "E10_kl_theo_epoch.png")
    tab = ["| z | Biến thể | Rate (KL) | Distortion (BCE) | Số chiều hoạt động | FID | Độ nét | Precision | Recall |", "|" + "---|" * 9]
    for (z, v), d in sorted(res.items(), key=lambda t: (t[0][0], t[0][1])):
        tab.append(f"| {z} | {v} | {ci_str(d['rate'], 1)} | {ci_str(d['dist'], 1)} | {ci_str(d['au'], 1)} | {ci_str(d['fid'], 1)} | "
                   f"{ci_str(d['lap'], 3)} | {ci_str(d['prec'], 3)} | {ci_str(d['rec'], 3)} |")
    NUM["E10"] = {f"z{z}-{v}": {k: [x for x in vals if x is not None] for k, vals in d.items()} for (z, v), d in res.items()}
    return "\n".join(tab)


# ====================================================================================== GAN: hỏng hay không
def gan_flags(row):
    """Cờ hỏng theo ngưỡng đặt trước. Trả về (hỏng?, lý do)."""
    if row is None:
        return None, "chưa chạy"
    if row["status"] != "ok":
        return True, "loss không hữu hạn"
    c = row["cfg"]
    last = c.get("mon_last") or {}
    why = []
    if last and c.get("mon_best_fd") and last.get("fd_light", 0) > 1.5 * c["mon_best_fd"]:
        why.append("FD cuối > 1,5 lần mức tốt nhất")
    if last and last.get("entropy_bits", 9) < 2.5:
        why.append("entropy < 2,5 bit")
    if last and last.get("n_classes", 10) < 8:
        why.append("< 8 lớp")
    return bool(why), "; ".join(why) or "ổn"


def plain_log(ax):
    """Trục log ghi số thường (25, 50, 100) thay vì 2×10¹."""
    from matplotlib.ticker import FuncFormatter, NullFormatter
    def lab(v, _):
        if v <= 0:
            return ""
        if v < 0.01 or v >= 1e4:
            return f"$10^{{{int(round(math.log10(v)))}}}$"
        return f"{v:g}".replace(".", ",")
    fmt = FuncFormatter(lab)
    from matplotlib.ticker import LogLocator
    for a, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
        if a.get_scale() == "log":
            lo, hi = sorted(lim)
            if lo > 0 and math.log10(hi / lo) < 2:          # trục hẹp: thêm mốc 2, 3, 5 để vẫn đọc được số
                a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 3.0, 5.0)))
            a.set_major_formatter(fmt); a.set_minor_formatter(NullFormatter())


def monitor_of(rid):
    p = os.path.join(RES, rid, "monitor.json")
    return json.load(open(p)) if os.path.exists(p) else []


def diag_of(rid):
    p = os.path.join(RES, rid, "losses_diag.csv")
    if not os.path.exists(p):
        return None
    return {k: np.array([float(r[k]) for r in csv.DictReader(open(p))]) for k in ("step", "loss_d", "loss_g", "gnorm_g", "gnorm_d", "d_real", "d_fake")}


E11_NAMES = {"baseline": "baseline", "gloss_sat": "loss bão hòa", "gloss_sat+lrd_1e-3": "bão hòa + lr D 10⁻³", "dsteps_5": "D 5 bước / G",
             "bn_0+lr_1e-3+b1_0.9": "bỏ mẹo DCGAN", "z_2": "z = 2", "bn_0+lr_1e-3+b1_0.9+r1_10": "bỏ mẹo DCGAN + R1"}


def e11():
    vs = list(E11_NAMES)
    if not any(LOG.get(r["run_id"]) for r in plan("E11")):
        print("E11: chưa có số liệu")
        return
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    # F11.1 chuẩn gradient G
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for i, v in enumerate(("baseline", "gloss_sat", "gloss_sat+lrd_1e-3", "dsteps_5")):
        D = [diag_of(r["run_id"]) for r in plan("E11", variant=v)]
        D = [d for d in D if d is not None]
        if D:
            band(ax, [d["step"] for d in D], [d["gnorm_g"] for d in D], cols[i], E11_NAMES[v], logy=True)
    ax.set_xlabel("bước")
    ax.set_ylabel("chuẩn gradient của G (thang log)")
    ax.set_title("E11. Gradient của G theo bước")
    ax.legend(frameon=False)
    save(fig, "E11_gradient_G.png")
    # F11.2 entropy và FD nhẹ theo epoch
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for i, v in enumerate(vs):
        M = [[m for m in monitor_of(r["run_id"]) if m["at"] == "epoch"] for r in plan("E11", variant=v)]
        M = [m for m in M if m]
        if not M:
            continue
        band(axes[0], [[m["epoch"] for m in mm] for mm in M], [[m["entropy_bits"] for m in mm] for mm in M], cols[i], E11_NAMES[v])
        band(axes[1], [[m["epoch"] for m in mm] for mm in M], [[m["fd_light"] for m in mm] for mm in M], cols[i], E11_NAMES[v], logy=True)
    axes[0].axhline(math.log2(10), color="gray", ls=":", lw=1)
    axes[0].axhline(2.5, color="red", ls="--", lw=1)
    axes[0].set_ylabel("entropy nhãn (bit)")
    axes[1].set_ylabel("FD-MNIST nhẹ, 2 000 ảnh (log)")
    for ax in axes:
        ax.set_xlabel("epoch")
    axes[0].legend(frameon=False, fontsize=9)
    axes[0].set_title("E11. Độ đa dạng theo epoch")
    axes[1].set_title("E11. Chất lượng theo epoch")
    save(fig, "E11_entropy_fd_theo_epoch.png")
    # F11.3 loss, D(x), D(G(z)) của biến thể bất ổn so với baseline (seed 0)
    fig, axes = plt.subplots(2, 2, figsize=(14, 7), sharex=True)
    for ax_row, v in zip(axes, ("baseline", "bn_0+lr_1e-3+b1_0.9")):
        d = diag_of(plan("E11", variant=v, seed=0)[0]["run_id"]) if plan("E11", variant=v, seed=0) else None
        if d is None:
            continue
        ax_row[0].plot(d["step"], d["loss_d"], lw=0.8, label="loss D")
        ax_row[0].plot(d["step"], d["loss_g"], lw=0.8, label="loss G")
        ax_row[0].set_title(f"{E11_NAMES[v]}: loss")
        ax_row[1].plot(d["step"], d["d_real"], lw=0.8, label="D(x)")
        ax_row[1].plot(d["step"], d["d_fake"], lw=0.8, label="D(G(z))")
        ax_row[1].set_title(f"{E11_NAMES[v]}: đầu ra của D")
        ax_row[0].legend(frameon=False)
        ax_row[1].legend(frameon=False)
    for ax in axes[-1]:
        ax.set_xlabel("bước")
    save(fig, "E11_loss_va_D.png")
    # F11.4 lưới theo epoch cho từng biến thể (seed 0)
    for v in vs:
        p = plan("E11", variant=v, seed=0)
        if p:
            ep = (1, 3, 10, 30)
            grid_strip([os.path.join(RES, p[0]["run_id"], f"samples_epoch{e:02d}.png") for e in ep], [f"epoch {e}" for e in ep],
                       f"E11_luoi_{v.replace('+', '_')}.png", scale=0.9)
    # F11.5 epoch 30, bốn biến thể đặt cạnh nhau (seed 0): ổn, hỏng vì loss bão hòa, sụp khi bỏ mẹo DCGAN, R1 cứu lại
    pick = [v for v in ("baseline", "gloss_sat+lrd_1e-3", "bn_0+lr_1e-3+b1_0.9", "bn_0+lr_1e-3+b1_0.9+r1_10") if plan("E11", variant=v, seed=0)]
    if pick:
        grid_strip([os.path.join(RES, plan("E11", variant=v, seed=0)[0]["run_id"], "samples_epoch30.png") for v in pick],
                   [E11_NAMES[v] for v in pick], "E11_so_sanh_epoch30.png", scale=0.9)
    # F11.5 bảng
    tab = ["| Biến thể | Hỏng / số lượt | Lý do | FID | FD-MNIST | Entropy cuối | Lớp ít nhất (cuối) | Chuẩn grad G (trung vị) |", "|" + "---|" * 8]
    NUM["E11"] = {}
    for v in vs:
        rows = [LOG.get(r["run_id"]) for r in plan("E11", variant=v)]
        flags = [gan_flags(r) for r in rows]
        nbad = sum(1 for fl, _ in flags if fl)
        why = "; ".join(sorted({w for fl, w in flags if fl})) or "ổn"
        fid = [f((ev(r["run_id"]) or {}).get("fid")) for r in plan("E11", variant=v)]
        fd = [f((ev(r["run_id"]) or {}).get("fid_clf")) for r in plan("E11", variant=v)]
        ent = [((r or {}).get("cfg", {}).get("mon_last") or {}).get("entropy_bits") for r in rows]
        mincls = [((r or {}).get("cfg", {}).get("mon_last") or {}).get("n_classes") for r in rows]
        D = [diag_of(r["run_id"]) for r in plan("E11", variant=v)]
        gn = [float(np.median(d["gnorm_g"])) for d in D if d is not None]
        tab.append(f"| {E11_NAMES[v]} | {nbad}/{len([r for r in rows if r])} | {why} | {ci_str(fid, 1)} | {ci_str(fd, 1)} | "
                   f"{ci_str([e for e in ent if e is not None], 2)} | {min([m for m in mincls if m is not None] or [0])} | {ci_str(gn, 2)} |")
        NUM["E11"][v] = {"n_bad": nbad, "fid": fid, "fd": fd, "entropy": ent, "gnorm_g_median": gn}
    return "\n".join(tab)


# ====================================================================================== E12
def e12():
    eps = (1, 5, 10, 20, 30)
    data = defaultdict(lambda: defaultdict(list))
    for m in ("AE", "VAE", "DCGAN"):
        for r in plan("E12", model=m):
            for e in eps:
                x = ev(r["run_id"], f"-ep{e:02d}")
                if x:
                    data[(m, e)]["fid"].append(f(x["fid"]))
                    data[(m, e)]["fd"].append(f(x["fid_clf"]))
                    for k in ("precision", "recall", "density", "coverage", "is_clf", "is_inc"):
                        data[(m, e)][k].append(f(x["cfg"].get(k)))
    if not data:
        print("E12: chưa có số liệu")
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    for m in ("AE", "VAE", "DCGAN"):
        for ax, key, lab in ((axes[0], "fid", "FID"), (axes[1], "fd", "FD-MNIST")):
            xs, ms, lo, hi = [], [], [], []
            for e in eps:
                v = [x for x in data[(m, e)][key] if x is not None]
                if v:
                    mm, l, h = mean_ci(v)
                    xs.append(e); ms.append(mm); lo.append(l if v[1:] else mm); hi.append(h if v[1:] else mm)
            if xs:
                ax.plot(xs, ms, marker="o", color=C[m], label=m)
                ax.fill_between(xs, lo, hi, color=C[m], alpha=0.2, lw=0)
                ax.set_yscale("log")
                ax.set_xlabel("epoch")
                ax.set_title(f"E12. {lab} theo epoch (5 seed, khoảng tin cậy 95%)")
    axes[0].legend(frameon=False)
    save(fig, "E12_fid_theo_epoch.png")
    # lưới 3 mô hình x 5 mốc từ checkpoint đã vẽ sẵn? Lưới epoch đã có trong samples_epochXX.png của seed 0
    rows = []
    for m in ("AE", "VAE", "DCGAN"):
        p = plan("E12", model=m, seed=0)
        if p:
            rows.append([os.path.join(RES, p[0]["run_id"], f"samples_epoch{e:02d}.png") for e in eps])
    if rows and all(os.path.exists(x) for r in rows for x in r):
        fig, axes = plt.subplots(len(rows), len(eps), figsize=(2.4 * len(eps), 2.5 * len(rows)))
        for i, (m, rr) in enumerate(zip(("AE", "VAE", "DCGAN"), rows)):
            for j, (e, pth) in enumerate(zip(eps, rr)):
                im = Image.open(pth).convert("RGB")
                axes[i, j].imshow(im.crop((0, 30, im.width, im.height)))
                axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
                if i == 0:
                    axes[i, j].set_title(f"epoch {e}")
                if j == 0:
                    axes[i, j].set_ylabel(m, fontsize=14)
        save(fig, "E12_luoi_cung_epoch.png")
    # precision / recall
    fig, ax = plt.subplots(figsize=(6.4, 5))
    for m in ("AE", "VAE", "DCGAN"):
        P, R = data[(m, 30)]["precision"], data[(m, 30)]["recall"]
        ax.scatter(R, P, color=C[m], s=50, label=m)
    ax.set_xlabel("recall (độ phủ)")
    ax.set_ylabel("precision (độ nét, giống thật)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title("E12. Precision và recall ở epoch 30")
    ax.legend(frameon=False)
    save(fig, "E12_precision_recall.png")
    # FID theo số ảnh n
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    for m in ("AE", "VAE", "DCGAN"):
        byn = defaultdict(list)
        for r in plan("E12", model=m):
            x = ev(r["run_id"], "-ep30")
            for k, d in ((x or {}).get("cfg", {}).get("by_n") or {}).items():
                if d.get("fid") is not None:
                    byn[int(k)].append(d["fid"])
        if byn:
            ns = sorted(byn)
            ax.plot(ns, [np.mean(byn[n]) for n in ns], marker="o", color=C[m], label=m)
    ax.set_xscale("log")
    ax.set_xlabel("số ảnh sinh n")
    ax.set_ylabel("FID")
    ax.set_title("E12. FID lệch theo số ảnh")
    ax.legend(frameon=False)
    save(fig, "E12_fid_theo_n.png")
    tab = ["| Mô hình | FID (ep 30) | FD-MNIST | MNIST IS | Precision | Recall | Density | Coverage |", "|" + "---|" * 8]
    for m in ("AE", "VAE", "DCGAN"):
        d = data[(m, 30)]
        tab.append(f"| {m} | {ci_str(d['fid'], 1)} | {ci_str(d['fd'], 1)} | {ci_str(d['is_clf'], 2)} | {ci_str(d['precision'], 3)} | "
                   f"{ci_str(d['recall'], 3)} | {ci_str(d['density'], 3)} | {ci_str(d['coverage'], 3)} |")
    tab += ["", "| Cặp | Chênh FID trung bình | Welch p | Hoán vị p |", "|---|---|---|---|"]
    for a, b in (("DCGAN", "VAE"), ("VAE", "AE"), ("DCGAN", "AE")):
        xa = [x for x in data[(a, 30)]["fid"] if x is not None]
        xb = [x for x in data[(b, 30)]["fid"] if x is not None]
        if len(xa) > 1 and len(xb) > 1:
            t, df, p = welch(xa, xb)
            tab.append(f"| {a} so với {b} | {vn(np.mean(xa) - np.mean(xb), 1)} | {p:.2g} | {permutation_p(xa, xb):.2g} |")
    NUM["E12"] = {f"{m}-ep{e}": dict(v) for (m, e), v in data.items()}
    return "\n".join(tab)


# ====================================================================================== E13
E13_NAMES = {"mon_100": "baseline", "mon_100+z_2": "z = 2", "mon_100+bn_0+lr_1e-3+b1_0.9": "bỏ mẹo DCGAN",
             "mon_100+gloss_sat+lrd_1e-3": "bão hòa + lr D 10⁻³"}


def e13():
    if not any(LOG.get(r["run_id"]) for r in plan("E13")):
        print("E13: chưa có số liệu")
        return
    vs = list(E13_NAMES)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    cols = plt.cm.tab10(np.linspace(0, 1, 10))
    WARM = 429    # bỏ epoch đầu (55 000 ảnh / batch 128 = 429 bước): ảnh còn mờ nên entropy thấp không phải là sụp; theo dõi mỗi 100 bước nên kết quả như dùng 469
    tab = ["| Cấu hình | Lượt có sụp sau epoch 1 (entropy < 2,5) | Tỉ lệ thời gian sụp | Bước sụp đầu tiên (trung vị) | Đủ lớp ở cuối (entropy ≥ 2,5) | FD nhẹ cuối từng seed | FID cuối |", "|" + "---|" * 7]
    NUM["E13"] = {}
    for i, v in enumerate(vs):
        M = [[m for m in monitor_of(r["run_id"]) if m["at"] == "step"] for r in plan("E13", variant=v)]
        M = [m for m in M if m]
        if not M:
            continue
        band(ax, [[m["step"] for m in mm] for mm in M], [[m["entropy_bits"] for m in mm] for mm in M], cols[i], E13_NAMES[v])
        starts, frac, full, fdl, emin = [], [], [], [], []
        for mm in M:
            post = [m for m in mm if m["step"] >= WARM]
            e = [m["entropy_bits"] for m in post]
            emin.append(min(e))
            frac.append(sum(x < 2.5 for x in e) / len(e))
            first = next((m["step"] for m in post if m["entropy_bits"] < 2.5), None)
            if first is not None:
                starts.append(first)
            full.append(e[-1] >= 2.5)
            fdl.append(post[-1].get("fd_light"))
        fid = [f((ev(r["run_id"]) or {}).get("fid")) for r in plan("E13", variant=v)]
        tab.append(f"| {E13_NAMES[v]} | {len(starts)}/{len(M)} | {vn(100 * np.mean(frac), 0)} % | {int(np.median(starts)) if starts else '—'} | "
                   f"{sum(full)}/{len(full)} | {'; '.join(vn(x, 0) for x in fdl)} | {ci_str(fid, 1)} |")
        NUM["E13"][v] = {"collapse_starts": starts, "collapsed_frac": frac, "full_classes_end": full, "fd_light_end": fdl,
                         "entropy_min_after_warmup": emin, "fid": fid}
        # heatmap chữ số x bước (seed 0)
        mm = M[0]
        Hm = np.array([np.array(m["hist"]) / max(1, sum(m["hist"])) for m in mm]).T
        fig2, ax2 = plt.subplots(figsize=(10, 3.2))
        im = ax2.imshow(Hm, aspect="auto", cmap="magma", vmin=0, vmax=0.4, extent=[mm[0]["step"], mm[-1]["step"], 9.5, -0.5])
        ax2.set_yticks(range(10))
        ax2.set_xlabel("bước")
        ax2.set_ylabel("chữ số")
        ax2.set_title(f"E13. Tỉ lệ ảnh theo chữ số, {E13_NAMES[v]} (seed 0)")
        fig2.colorbar(im, ax=ax2, fraction=0.03)
        save(fig2, f"E13_heatmap_{v.replace('+', '_')}.png")
        frames = sorted(glob.glob(os.path.join(RES, plan("E13", variant=v, seed=0)[0]["run_id"], "frames", "step*.png")))
        if frames:
            ims = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in frames[::2]]
            ims[0].save(os.path.join(OUT, f"E13_tien_trinh_{v.replace('+', '_')}.gif"), save_all=True, append_images=ims[1:], duration=150, loop=0)
            print("  GIF", f"E13_tien_trinh_{v.replace('+', '_')}.gif")
    ax.axhline(2.5, color="red", ls="--", lw=1)
    ax.axhline(math.log2(10), color="gray", ls=":", lw=1)
    ax.set_xlabel("bước")
    ax.set_ylabel("entropy nhãn (bit)")
    ax.set_title("E13. Entropy nhãn theo bước (3 seed, 60 epoch)")
    ax.legend(frameon=False)
    save(fig, "E13_entropy_theo_buoc.png")
    return "\n".join(tab)


# ====================================================================================== E14
def e14():
    marks = (25, 50, 100, 200)
    data = defaultdict(list)
    for m in ("AE", "VAE", "DCGAN"):
        for r in plan("E14", model=m):
            for b in marks:
                x = ev(r["run_id"], f"-b{b:03d}")
                if x:
                    data[(m, b, "fid")].append(f(x["fid"]))
                    data[(m, b, "fd")].append(f(x["fid_clf"]))
    if not data:
        print("E14: chưa có số liệu")
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
    for m in ("AE", "VAE", "DCGAN"):
        for ax, key, lab in ((axes[0], "fid", "FID"), (axes[1], "fd", "FD-MNIST")):
            xs, ms, lo, hi = [], [], [], []
            for b in marks:
                v = [x for x in data[(m, b, key)] if x is not None]
                if v:
                    mm, l, h = mean_ci(v)
                    xs.append(b); ms.append(mm); lo.append(l if v[1:] else mm); hi.append(h if v[1:] else mm)
            if xs:
                ax.plot(xs, ms, marker="o", color=C[m], label=m)
                ax.fill_between(xs, lo, hi, color=C[m], alpha=0.2, lw=0)
                ax.set_xscale("log"); ax.set_yscale("log")
                plain_log(ax)
                ax.set_xticks(list(marks))
                ax.set_xlabel("giây GPU cho các bước cập nhật")
                ax.set_title(f"E14. {lab} theo ngân sách tính toán")
    axes[0].legend(frameon=False)
    save(fig, "E14_fid_theo_giay_gpu.png")
    tab = ["| Mô hình | " + " | ".join(f"FID ở {b} s" for b in marks) + " |", "|" + "---|" * (len(marks) + 1)]
    for m in ("AE", "VAE", "DCGAN"):
        tab.append(f"| {m} | " + " | ".join(ci_str(data[(m, b, 'fid')], 1) for b in marks) + " |")
    ep = defaultdict(list)
    for m in ("AE", "VAE", "DCGAN"):
        for r in plan("E14", model=m):
            row = LOG.get(r["run_id"])
            for bl in (row or {}).get("cfg", {}).get("budget_log", []) if row else []:
                ep[(m, int(bl["mark_s"]))].append(bl["epoch"])
    tab += ["", "Số epoch đạt được ở mỗi mốc (trung bình các seed): " + "; ".join(
        f"{m} {b} s: {vn(np.mean(ep[(m, b)]), 1)}" for m in ("AE", "VAE", "DCGAN") for b in marks if ep[(m, b)])]
    NUM["E14"] = {f"{m}-{b}-{k}": v for (m, b, k), v in data.items()}
    return "\n".join(tab)


# ====================================================================================== E15
def e15():
    lrs = ("5e-5", "2e-4", "5e-4", "1e-3")
    M = np.full((4, 4), np.nan); S = np.full((4, 4), np.nan); BAD = np.zeros((4, 4), int); N = np.zeros((4, 4), int)
    for i, g in enumerate(lrs):
        for j, d in enumerate(lrs):
            rows = plan("E15", variant=f"lrg_{g}+lrd_{d}")
            fid = [f((ev(r["run_id"]) or {}).get("fid")) for r in rows]
            fid = [x for x in fid if x is not None]
            BAD[i, j] = sum(1 for r in rows if gan_flags(LOG.get(r["run_id"]))[0])
            N[i, j] = sum(1 for r in rows if LOG.get(r["run_id"]))
            if fid:
                M[i, j] = np.mean(fid)
                S[i, j] = np.std(fid, ddof=1) if len(fid) > 1 else np.nan
    if not N.any():
        print("E15: chưa có số liệu")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for ax, A, lab, cmap in ((axes[0], M, "FID trung bình (3 seed)", "viridis_r"), (axes[1], S, "độ lệch chuẩn FID giữa seed", "magma_r")):
        from matplotlib.colors import LogNorm
        norm = LogNorm(vmin=np.nanmin(A), vmax=np.nanmax(A)) if lab.startswith("FID") else None
        im = ax.imshow(A, cmap=cmap, norm=norm)
        for i in range(4):
            for j in range(4):
                txt = "—" if np.isnan(A[i, j]) else vn(A[i, j], 1)
                if BAD[i, j]:
                    txt += f"\n× {BAD[i, j]}/{N[i, j]}"
                rgb = im.cmap(im.norm(A[i, j]))[:3] if not np.isnan(A[i, j]) else (1, 1, 1)
                lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
                ax.text(j, i, txt, ha="center", va="center", color="black" if lum > 0.55 else "white", fontsize=12)
        ax.set_xticks(range(4), [x.replace("e-", "·10⁻").replace("5·", "5·").replace("1·", "1·") for x in lrs])
        ax.set_yticks(range(4), [x.replace("e-", "·10⁻") for x in lrs])
        ax.set_xlabel("lr của D")
        ax.set_ylabel("lr của G")
        ax.set_title(f"E15. {lab}")
        cb = fig.colorbar(im, ax=ax, fraction=0.04)
        if norm is not None:
            from matplotlib.ticker import FuncFormatter, NullFormatter
            cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
            cb.ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v in (12, 15, 20) else ""))
    save(fig, "E15_ban_do_lr.png")
    tab = ["| lr G \\ lr D | " + " | ".join(lrs) + " |", "|" + "---|" * 5]
    for i, g in enumerate(lrs):
        tab.append(f"| {g} | " + " | ".join(("—" if np.isnan(M[i, j]) else f"{vn(M[i, j], 1)} ± {vn(S[i, j], 1) if not np.isnan(S[i, j]) else '—'}")
                                           + (f" (hỏng {BAD[i, j]}/{N[i, j]})" if BAD[i, j] else "") for j in range(4)) + " |")
    NUM["E15"] = {"lrs": lrs, "mean": M.tolist(), "sd": S.tolist(), "bad": BAD.tolist(), "n": N.tolist()}
    return "\n".join(tab)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    parts = []
    for name, fn in (("E10 rate–distortion", e10), ("E11 sự cố GAN", e11), ("E12 độ tin cậy so sánh chính", e12),
                     ("E13 tiến trình sụp đổ", e13), ("E14 cùng ngân sách giây GPU", e14), ("E15 bản đồ lr", e15)):
        t = fn()
        if t:
            parts.append(f"## {name}\n\n{t}\n")
    open(os.path.join(OUT, "bang_dot2.md"), "w", encoding="utf-8").write(
        "# Bảng đợt 2 (sinh tự động từ nhật ký)\n\nKhoảng tin cậy: bootstrap 95% theo seed. n là số seed.\n\n" + "\n".join(parts))
    json.dump(NUM, open(os.path.join(OUT, "so_lieu_dot2.json"), "w"), ensure_ascii=False, default=float)
    print("xong:", os.path.join(OUT, "bang_dot2.md"))
