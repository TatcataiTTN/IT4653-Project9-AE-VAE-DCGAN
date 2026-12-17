# -*- coding: utf-8 -*-
"""Hình cho các slide mục 3.4 (E16, E17, E18, E9), vẽ đúng kích thước hiển thị trên slide (chart_style: dpi 100, chữ khoảng 22 px).
Nguồn: results/dot3/so_lieu_dot3.json (tools/ve_hinh_dot3.py sinh từ nhật ký), results/E16/e16_stats.json và grid_*.npy,
results/E18-VAE-z32-*-s0/recon16.png, results/<run_id>/samples_epoch30.png. Ghi vào assets/bao_ve/d3_*.png.

    python3 hinh_dot3.py
"""
import json
import os

import numpy as np
from PIL import Image

import chart_style as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RES = os.path.join(REPO, "results")
OUT = os.path.join(HERE, "assets", "bao_ve")
D = json.load(open(os.path.join(RES, "dot3", "so_lieu_dot3.json"), encoding="utf-8"))
MC = {"AE": "#2b6cb0", "VAE": "#7557b0", "BVAE4": C.GREEN, "DCGAN": C.RED}
mean = lambda xs: float(np.mean([x for x in xs if x is not None]))       # noqa: E731


def vn(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


# ---------------------------------------------------------------- E16
def e16():
    st = json.load(open(os.path.join(RES, "E16", "e16_stats.json")))
    t = np.linspace(0, 1, 11)
    fig, (a, b) = C.new_fig((10.8, 2.85), ncols=2)
    for name, lab in (("AE", "AE"), ("VAE", "VAE")):
        for m, ls in (("lerp", "-"), ("slerp", "--")):
            ks = [k for k in st if k.startswith(f"E16-interp-{name}-z32-{m}-")]
            a.plot(t, np.mean([st[k]["conf_by_step"] for k in ks], 0), ls, color=MC[name], lw=2.4, label=f"{lab}, {m}")
            b.plot(t, np.mean([st[k]["unorm_by_step"] for k in ks], 0), ls, color=MC[name], lw=2.4)
    a.set_xlabel("vị trí t trên đường"); a.set_ylabel("độ tin cậy")
    fig.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=15, loc="upper center", ncol=4, columnspacing=1.2, handlelength=1.8)
    b.set_xlabel("vị trí t trên đường"); b.set_ylabel("chuẩn ‖u‖")
    for ax in (a, b):
        ax.xaxis.set_major_formatter(C.vn_axis); ax.yaxis.set_major_formatter(C.vn_axis)
    fig.tight_layout(pad=.5, rect=(0, 0, 1, 0.86))
    fig.savefig(os.path.join(OUT, "d3_e16.png"))
    C.plt.close(fig)


def e16_luoi():
    """Cặp khác chữ số (seed 0): VAE lerp và VAE slerp."""
    rows = []
    for name, m, lab in (("VAE", "lerp", "VAE, lerp"), ("VAE", "slerp", "VAE, slerp")):
        g = np.load(os.path.join(RES, "E16", f"grid_{name}_{m}_s0.npy")).astype(np.float32)
        rows.append((lab, np.concatenate(list(g[1, :, 0]), axis=1)))
    fig, axes = C.new_fig((10.6, 2.3), nrows=2)
    for ax, (lab, strip) in zip(axes, rows):
        ax.imshow(strip, cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=16)
    C.save(fig, os.path.join(OUT, "d3_e16_luoi.png"))


# ---------------------------------------------------------------- E17
N17 = {"baseline": "gốc", "dw_0.5": "D hẹp", "dw_2": "D rộng", "lrg_1e-4+lrd_4e-4": "TTUR", "b1_0": "β₁ = 0",
       "b1_0.9": "β₁ = 0,9", "sn_1": "chuẩn hóa phổ"}


def e17():
    fig, (a, b) = C.new_fig((10.8, 2.9), ncols=2, gridspec_kw={"width_ratios": [1.25, 1]})
    for i, v in enumerate(N17):
        xs = [x for x in D["E17"][v]["fid"] if x is not None]
        a.bar(i, np.mean(xs), color=C.GRAY if v == "baseline" else C.RED, alpha=0.75)
        a.scatter([i] * len(xs), xs, color="black", s=16, zorder=3)
    a.set_xticks(range(len(N17)), [x.replace("chuẩn hóa phổ", "chuẩn\nhóa phổ").replace("β₁ = 0,9", "β₁ =\n0,9").replace("β₁ = 0", "β₁ =\n0")
                                   if x != "β₁ = 0,9" else "β₁ =\n0,9" for x in N17.values()], fontsize=14)
    a.set_ylabel("FID (thấp là tốt)"); a.grid(axis="x", visible=False)
    for v, col in (("baseline", C.GRAY), ("sn_1", C.RED), ("lrg_1e-4+lrd_4e-4", C.ORANGE), ("b1_0.9", "#7557b0")):
        d = D["E17"][v]
        b.scatter(d["std"], d["fid"], s=60, color=col)
        x, y = max(d["std"]), max(d["fid"])                      # nhãn ghi ngay cạnh cụm điểm, không dùng khung chú giải
        b.annotate(N17[v], (x, y), textcoords="offset points", xytext=(6, -30) if v == "sn_1" else (8, 2), fontsize=15, color=col, fontweight="bold")
    b.set_xlabel("dao động loss D cuối"); b.set_ylabel("FID")
    b.set_xlim(0, 0.62); b.set_ylim(10, 25)
    b.xaxis.set_major_formatter(C.vn_axis)
    C.save(fig, os.path.join(OUT, "d3_e17.png"))


# ---------------------------------------------------------------- E18
RECON = {"bce": "BCE", "mse": "MSE", "l1": "L1", "gauss": "Gauss σ học"}


def e18():
    fig, (a, b) = C.new_fig((10.8, 2.9), ncols=2)
    xs = np.arange(len(RECON))
    for k, (mdl, off) in enumerate((("AE", -0.2), ("VAE", 0.2))):
        a.bar(xs + off, [mean(D["E18"][f"{mdl}-{r}"]["lap"]) for r in RECON], 0.38, color=MC[mdl], alpha=0.8, label=mdl)
        b.bar(xs + off, [mean(D["E18"][f"{mdl}-{r}"]["fid"]) for r in RECON], 0.38, color=MC[mdl], alpha=0.8, label=mdl)
    a.axhline(D["E18"]["real_lap"], color="black", ls="--", lw=1.6, label="độ nét ảnh thật ≈ DCGAN")
    a.set_ylim(0, D["E18"]["real_lap"] * 1.12)
    a.set_ylabel("độ nét ảnh sinh"); a.yaxis.set_major_formatter(C.vn_axis)
    b.set_ylabel("FID (thấp là tốt)"); b.axhline(mean(D["E17"]["baseline"]["fid"]), color=C.RED, ls=":", lw=2.4, label="FID của DCGAN")
    for ax in (a, b):
        ax.set_xticks(xs, list(RECON.values()), fontsize=15); ax.grid(axis="x", visible=False)
    H = dict(zip(*a.get_legend_handles_labels()[::-1]))
    H.update(dict(zip(*b.get_legend_handles_labels()[::-1])))
    keys = ["AE", "VAE", "độ nét ảnh thật ≈ DCGAN", "FID của DCGAN"]
    fig.legend([H[k] for k in keys], keys, frameon=False, fontsize=15, loc="upper center", ncol=4, columnspacing=1.2)
    fig.tight_layout(pad=.5, rect=(0, 0, 1, 0.86))
    fig.savefig(os.path.join(OUT, "d3_e18.png"))
    C.plt.close(fig)


def e18_tt():
    """Ảnh thật và ảnh tái tạo của VAE (seed 0) cho 10 ảnh test đầu, theo bốn hàm tái tạo."""
    def rows(r):
        im = np.asarray(Image.open(os.path.join(RES, f"E18-VAE-z32-{r}-s0", "recon16.png")).convert("L"))[30:]
        h = im.shape[0] // 2
        return im[:h, : im.shape[1] * 10 // 16], im[h:, : im.shape[1] * 10 // 16]
    real, _ = rows("bce")
    strips = [("ảnh thật", real)] + [(RECON[r].replace(" học", ""), rows(r)[1]) for r in RECON]
    fig, axes = C.new_fig((6.4, 3.7), nrows=len(strips))
    for ax, (lab, s) in zip(axes, strips):
        h, w = s.shape
        pad = int(w * 0.24)                                  # chỗ trắng bên trái cho nhãn, nằm trong khung trục nên không bị cắt
        ax.imshow(s, cmap="gray", vmin=0, vmax=255, extent=(0, w, h, 0))
        ax.set_xlim(-pad, w); ax.set_ylim(h, 0)
        ax.text(-8, h / 2, lab, ha="right", va="center", fontsize=15)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    C.save(fig, os.path.join(OUT, "d3_e18_tt.png"))


# ---------------------------------------------------------------- E9
NV = {"ep_60": "60 epoch", "bs_64": "batch 64", "lr_3e-3": "lr 3·10⁻³", "opt_rmsprop": "RMSprop", "opt_adamw": "AdamW",
      "bs_256": "batch 256", "sched_cos": "cosine", "lr_3e-4": "lr 3·10⁻⁴", "opt_sgd+lr_1e-3": "SGD 10⁻³", "beta_4": "β = 4"}
NG = {"ep_60": "60 epoch", "bs_64": "batch 64", "lr_4e-4": "lr 4·10⁻⁴", "opt_rmsprop": "RMSprop", "b1_0.0": "β₁ = 0",
      "sched_cos": "cosine", "z_100": "z = 100", "lrg_1e-4+lrd_4e-4": "TTUR", "bs_256": "batch 256", "b1_0.9": "β₁ = 0,9"}


def e9():
    fig, axes = C.new_fig((10.8, 3.05), ncols=2)
    for ax, model, names, col in ((axes[0], "VAE", NV, MC["VAE"]), (axes[1], "DCGAN", NG, MC["DCGAN"])):
        order = sorted(names, key=lambda v: mean(D["E9"][model][v]["fid"]))
        for i, v in enumerate(order):
            ax.barh(i, mean(D["E9"][model][v]["fid"]), color=col, alpha=0.65)
        base = mean(D["E9"]["base"][model]["fid"])
        ax.axvline(base, color="black", ls="--", lw=1.6)
        ax.text(base, -0.9, f" gốc {vn(base)}", fontsize=14, va="bottom")
        ax.set_yticks(range(len(order)), [names[v] for v in order], fontsize=13)
        ax.set_ylim(len(order) - 0.5, -1.2)
        ax.set_xlabel(f"FID test của {'VAE' if model == 'VAE' else 'GAN'}"); ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(C.vn_axis)
    C.save(fig, os.path.join(OUT, "d3_e9.png"))


def e9_au():
    fig, ax = C.new_fig((6.2, 3.9))
    for z, mk, col in (("8", "o", "#2b6cb0"), ("32", "s", C.ORANGE), ("128", "^", C.GREEN)):
        au = D["E9"]["auroc"][z]
        ax.plot(range(10), [au[str(k)] for k in range(10)], marker=mk, lw=2, color=col, label=f"z = {z}")
    ax.axhline(0.5, color="gray", ls=":", lw=1.6)
    ax.set_xticks(range(10)); ax.set_xlabel("chữ số bị loại"); ax.set_ylabel("AUROC"); ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(C.vn_axis)
    ax.legend(frameon=False, fontsize=15, loc="lower right", ncol=1)
    C.save(fig, os.path.join(OUT, "d3_e9_au.png"))


# ---------------------------------------------------------------- phụ lục
def pl_e16():
    """Đủ 3 mô hình × 2 cách nội suy, cặp cùng chữ số và cặp khác chữ số (seed 0)."""
    names = {"AE": "AE", "VAE": "VAE", "BVAE4": "β-VAE"}
    fig, axes = C.new_fig((10.4, 4.6), nrows=6, ncols=2)
    for i, (name, m) in enumerate((nm, mm) for nm in names for mm in ("lerp", "slerp")):
        g = np.load(os.path.join(RES, "E16", f"grid_{name}_{m}_s0.npy")).astype(np.float32)
        for j in range(2):
            ax = axes[i, j]
            ax.imshow(np.concatenate(list(g[j, :, 0]), axis=1), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            if j == 0:
                ax.set_ylabel(f"{names[name]}, {m}", rotation=0, ha="right", va="center", fontsize=15)
            if i == 0:
                ax.set_title(("cặp cùng chữ số", "cặp khác chữ số")[j], fontsize=16)
    C.save(fig, os.path.join(OUT, "d3_e16_luoi_day_du.png"))


def pl_e17():
    pick = (("gốc (E12)", "E12-DCGAN-z32-ckpt1-s0"), ("D hẹp", "E17-DCGAN-z32-dw0.5-s0"), ("D rộng", "E17-DCGAN-z32-dw2-s0"),
            ("TTUR", "E17-DCGAN-z32-ttur-s0"), ("chuẩn hóa phổ", "E17-DCGAN-z32-sn-s0"))
    fig, axes = C.new_fig((11.2, 2.75 * 8 / 5), ncols=5)
    for ax, (t, rid) in zip(axes, pick):
        g = np.asarray(Image.open(os.path.join(RES, rid, "samples_epoch30.png")).convert("L"))[30:]
        ax.imshow(g, cmap="gray", vmin=0, vmax=255)                             # đủ lưới 8 × 8
        ax.set_title(t, fontsize=16); ax.axis("off")
    C.save(fig, os.path.join(OUT, "d3_e17_luoi.png"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for fn in (e16, e16_luoi, e17, e18, e18_tt, e9, e9_au, pl_e16, pl_e17):
        fn()
