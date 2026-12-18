# -*- coding: utf-8 -*-
"""Hình cho các slide đợt 2 (E10–E15), vẽ đúng kích thước hiển thị trên slide (chart_style: dpi 100, chữ khoảng 22 px).
Nguồn: results/dot2/so_lieu_dot2.json (tools/ve_hinh_dot2.py sinh từ nhật ký), results/<run_id>/losses_diag.csv, monitor.json,
samples_epoch30.png và ke_hoach_lan_chay.csv. Ghi vào assets/bao_ve/d2_*.png (bộ dựng slide chép sang out_bv/img).

    python3 hinh_dot2.py
"""
import csv
import json
import math
import os

import numpy as np
from PIL import Image

import chart_style as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(REPO, "results")
OUT = os.path.join(HERE, "assets", "bao_ve")
D = json.load(open(os.path.join(RES, "dot2", "so_lieu_dot2.json"), encoding="utf-8"))
PLAN = [r for r in csv.DictReader(open(os.path.join(REPO, "ke_hoach_lan_chay.csv"), encoding="utf-8")) if r["loai"] == "dot2"]
MC = {"AE": "#2b6cb0", "VAE": "#7557b0", "DCGAN": C.RED}
mean = lambda xs: float(np.mean([x for x in xs if x is not None]))


def rid(exp, variant, seed=0):
    return next(r["run_id"] for r in PLAN if r["experiment"] == exp and r["variant"] == variant and r["seed"] == str(seed))


def grid(run_id, epoch=30):
    """Lưới ảnh sinh 8 × 8 của một lượt, bỏ dòng tiêu đề phía trên."""
    g = Image.open(os.path.join(RES, run_id, f"samples_epoch{epoch:02d}.png")).convert("L")
    return np.asarray(g)[30:]


def vn(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------- E10
def e10():
    fig, (a, b) = C.new_fig((10.8, 3.0), ncols=2)
    betas = ["0.1", "0.25", "0.5", "1", "2", "4"]
    for z, mk, col in ((32, "o", MC["VAE"]), (128, "s", "#b08bd6")):
        ks = [(float(bb), f"z{z}-beta_{bb}") for bb in betas if f"z{z}-beta_{bb}" in D["E10"]]
        R = [mean(D["E10"][k]["rate"]) for _, k in ks]
        Dd = [mean(D["E10"][k]["dist"]) for _, k in ks]
        a.plot(R, Dd, marker=mk, color=col, lw=2, label=f"z = {z}")
        if z == 32:
            for (bb, _), x, y in zip(ks, R, Dd):
                if bb in (0.1, 1.0, 4.0):
                    a.annotate(f"β = {bb:g}".replace(".", ","), (x, y), textcoords="offset points", xytext=(8, 6), fontsize=16)
        b.plot([bb for bb, _ in ks], [mean(D["E10"][k]["fid"]) for _, k in ks], marker=mk, color=col, lw=2, label=f"z = {z}")
    a.set_xlabel("rate: KL (nat/ảnh)"); a.set_ylabel("distortion: BCE"); a.legend(frameon=False)
    b.set_xscale("log"); b.set_xticks([0.1, 0.25, 0.5, 1, 2, 4]); b.xaxis.set_major_formatter(C.vn_axis); b.minorticks_off()
    b.set_xlabel("β (thang log)"); b.set_ylabel("FID"); b.legend(frameon=False)
    C.save(fig, os.path.join(OUT, "d2_e10.png"))


def e10_luoi():
    fig, axes = C.new_fig((10.4, 3.4), ncols=3)
    for ax, bb in zip(axes, ("0.1", "1", "4")):
        ax.imshow(grid(rid("E10", f"beta_{bb}"))[:262], cmap="gray")      # 4 hàng đầu của lưới
        ax.set_title(f"β = {float(bb):g}".replace(".", ","))
        ax.axis("off")
    C.save(fig, os.path.join(OUT, "d2_e10_luoi.png"))


# ---------------------------------------------------------------- E11
E11N = {"baseline": "baseline", "gloss_sat": "loss bão hòa", "gloss_sat+lrd_1e-3": "bão hòa + lr D 10⁻³", "dsteps_5": "D cập nhật 5 lần mỗi bước G"}


def e11_grad():
    fig, ax = C.new_fig((6.2, 3.9))
    cols = {"baseline": "#2b6cb0", "gloss_sat": C.ORANGE, "gloss_sat+lrd_1e-3": C.GREEN, "dsteps_5": C.RED}
    for v, col in cols.items():
        series = []
        for s in range(3):
            p = os.path.join(RES, rid("E11", v, s), "losses_diag.csv")
            if os.path.exists(p):
                rows = list(csv.DictReader(open(p)))
                series.append(([int(r["step"]) for r in rows], [float(r["gnorm_g"]) for r in rows]))
        n = min(len(x) for x, _ in series)
        st = series[0][0][:n]
        g = np.exp(np.mean([np.log(np.maximum(np.array(y[:n]), 1e-12)) for _, y in series], axis=0))   # trung bình nhân 3 seed
        k = 5
        g = np.convolve(g, np.ones(k) / k, mode="valid")
        ax.plot(st[k - 1:], g, color=col, lw=2, label=E11N[v])
    ax.set_yscale("log"); ax.set_xlabel("nghìn bước"); ax.set_ylabel("chuẩn gradient của G")
    ax.set_xticks([0, 4000, 8000, 12000], ["0", "4", "8", "12"])
    ax.yaxis.set_major_formatter(C.FuncFormatter(lambda v, _: f"$10^{{{int(round(math.log10(v)))}}}$"))
    ax.legend(frameon=False, fontsize=14, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1.0, handlelength=1.4)
    C.save(fig, os.path.join(OUT, "d2_e11_grad.png"))


def e11_luoi():
    pick = [("baseline", "baseline"), ("gloss_sat+lrd_1e-3", "bão hòa + lr D 10⁻³"),
            ("bn_0+lr_1e-3+b1_0.9", "bỏ mẹo DCGAN"), ("bn_0+lr_1e-3+b1_0.9+r1_10", "bỏ mẹo + R1")]
    fig, axes = C.new_fig((10.6, 2.5), ncols=4)
    for ax, (v, t) in zip(axes, pick):
        ax.imshow(grid(rid("E11", v))[:196], cmap="gray", vmin=0, vmax=255)
        ax.set_title(t); ax.axis("off")
    C.save(fig, os.path.join(OUT, "d2_e11_luoi.png"))


# ---------------------------------------------------------------- E12
def e12():
    fig, (a, b) = C.new_fig((10.8, 2.65), ncols=2, gridspec_kw={"width_ratios": [1.35, 1]})
    eps = (1, 5, 10, 20, 30)
    for m in ("AE", "VAE", "DCGAN"):
        a.plot(eps, [mean(D["E12"][f"{m}-ep{e}"]["fid"]) for e in eps], marker="o", lw=2, color=MC[m], label="GAN" if m == "DCGAN" else m)
        d = D["E12"][f"{m}-ep30"]
        b.scatter(d["recall"], d["precision"], s=60, color=MC[m], label="GAN" if m == "DCGAN" else m)
    a.set_yscale("log"); a.set_yticks([10, 20, 50, 100]); a.yaxis.set_major_formatter(C.vn_axis); a.minorticks_off()
    a.set_xlabel("epoch"); a.set_ylabel("FID (5 seed)")
    b.set_xlim(0.6, 1); b.set_ylim(0.6, 0.9); b.set_xlabel("recall (độ phủ)"); b.set_ylabel("precision")
    b.xaxis.set_major_formatter(C.vn_axis); b.yaxis.set_major_formatter(C.vn_axis); b.legend(frameon=False, loc="upper right")
    C.save(fig, os.path.join(OUT, "d2_e12.png"))


# ---------------------------------------------------------------- E13
def e13():
    fig, (a, b) = C.new_fig((10.8, 2.6), ncols=2, gridspec_kw={"width_ratios": [1, 1.15]})
    cfg = [("mon_100", "baseline", "#2b6cb0"), ("mon_100+z_2", "z = 2", C.ORANGE),
           ("mon_100+bn_0+lr_1e-3+b1_0.9", "bỏ mẹo", C.GREEN), ("mon_100+gloss_sat+lrd_1e-3", "bão hòa", C.RED)]
    for v, lab, col in cfg:
        S = []
        for s in range(3):
            p = os.path.join(RES, rid("E13", v, s), "monitor.json")
            if os.path.exists(p):
                m = [x for x in json.load(open(p)) if x["at"] == "step"]
                S.append(([x["step"] for x in m], [x["entropy_bits"] for x in m]))
        n = min(len(x) for x, _ in S)
        e = np.mean([y[:n] for _, y in S], axis=0)
        x = np.array(S[0][0][:n]) / 1000
        a.plot(x[1:-1], np.convolve(e, np.ones(3) / 3, mode="valid"), color=col, lw=2, label=lab)
    a.axhline(2.5, color="k", ls="--", lw=1)
    a.set_xlabel("nghìn bước"); a.set_ylabel("entropy nhãn (bit)"); a.legend(frameon=False, fontsize=15, loc="center right", bbox_to_anchor=(1.02, 0.30), ncol=2, columnspacing=0.8, handlelength=1.2)
    m = [x for x in json.load(open(os.path.join(RES, rid("E13", "mon_100+gloss_sat+lrd_1e-3", 0), "monitor.json"))) if x["at"] == "step"]
    H = np.array([np.array(x["hist"]) / max(1, sum(x["hist"])) for x in m]).T
    im = b.imshow(H, aspect="auto", cmap="magma", vmin=0, vmax=0.4, extent=[m[0]["step"] / 1000, m[-1]["step"] / 1000, 9.5, -0.5])
    b.set_yticks([0, 3, 6, 9]); b.set_xlabel("nghìn bước"); b.set_ylabel("chữ số"); b.grid(False)
    b.set_title("bão hòa + lr D, seed 0", fontsize=16)
    cb = fig.colorbar(im, ax=b, fraction=0.05, pad=0.02)
    cb.ax.yaxis.set_major_formatter(C.vn_axis); cb.set_label("tỉ lệ ảnh", fontsize=14)
    C.save(fig, os.path.join(OUT, "d2_e13.png"))


# ---------------------------------------------------------------- E14
def e14():
    fig, ax = C.new_fig((6.4, 3.9))
    marks = (25, 50, 100, 200)
    for m in ("AE", "VAE", "DCGAN"):
        ax.plot(marks, [mean(D["E14"][f"{m}-{b}-fid"]) for b in marks], marker="o", lw=2, color=MC[m], label="GAN" if m == "DCGAN" else m)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(marks); ax.set_yticks([10, 20, 30, 50, 70])
    ax.xaxis.set_major_formatter(C.vn_axis); ax.yaxis.set_major_formatter(C.vn_axis); ax.minorticks_off()
    ax.set_xlabel("giây GPU cho các bước cập nhật"); ax.set_ylabel("FID (5 seed)"); ax.legend(frameon=False)
    C.save(fig, os.path.join(OUT, "d2_e14.png"))


# ---------------------------------------------------------------- E15
def e15():
    from matplotlib.colors import LogNorm
    lrs = D["E15"]["lrs"]
    M = np.array(D["E15"]["mean"])
    lab = {"5e-5": "5·10⁻⁵", "2e-4": "2·10⁻⁴", "5e-4": "5·10⁻⁴", "1e-3": "10⁻³"}
    fig, ax = C.new_fig((6.6, 4.6))
    im = ax.imshow(M, cmap="viridis_r", norm=LogNorm(vmin=M.min(), vmax=M.max()))
    for i in range(4):
        for j in range(4):
            rgb = im.cmap(im.norm(M[i, j]))[:3]
            dark = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] < 0.55
            ax.text(j, i, vn(M[i, j]), ha="center", va="center", fontsize=17, color="white" if dark else "black",
                    fontweight="bold" if (lrs[i], lrs[j]) == ("2e-4", "2e-4") else "normal")
    ax.set_xticks(range(4), [lab[x] for x in lrs]); ax.set_yticks(range(4), [lab[x] for x in lrs])
    ax.set_xlabel("lr của D"); ax.set_ylabel("lr của G"); ax.grid(False)
    C.save(fig, os.path.join(OUT, "d2_e15.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for fn in (e10, e11_grad, e11_luoi, e12, e13, e14, e15):
        fn()
