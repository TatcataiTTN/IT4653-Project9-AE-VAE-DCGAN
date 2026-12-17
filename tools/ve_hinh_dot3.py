"""Hình và bảng của E16, E17, E18 (phần thí nghiệm bổ sung của anh Long, anh Tân, chị Tươi), sinh từ nhật ký và results/.

    python3 tools/ve_hinh_dot3.py      # ghi results/dot3/*.png, results/dot3/so_lieu_dot3.json, results/dot3/bang_dot3.md

Dùng chung hàm của tools/ve_hinh_dot2.py (khoảng tin cậy bootstrap 95% theo seed, cờ hỏng GAN theo ngưỡng đặt trước).
Mốc so sánh lấy từ lượt đã có, cùng mã và cùng seed: DCGAN baseline = E12-DCGAN seed 0..2 ở epoch 30 (E12 tái lập E4 tới 1,9e-6).
"""
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("DOT2_OUT", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "dot3"))
import ve_hinh_dot2 as V  # noqa: E402
from ve_hinh_dot2 import LOG, RES, ci_str, ev, f, gan_flags, plan, plt, save, vn  # noqa: E402
from src.stats import mean_ci  # noqa: E402

OUT = V.OUT
NUM = {}
NAMES16 = {"AE": "AE", "VAE": "VAE", "BVAE4": "β-VAE (β = 4)"}
C16 = {"AE": "#2b6cb0", "VAE": "#7557b0", "BVAE4": "#3e8e5c"}


def cfg(rid):
    r = LOG.get(rid)
    return r["cfg"] if r else None


# ====================================================================================== E16
def e16():
    stats_p = os.path.join(RES, "E16", "e16_stats.json")
    curves = json.load(open(stats_p)) if os.path.exists(stats_p) else {}
    keys = ("mean_conf", "min_conf", "third_class_rate", "third_class_rate_diff", "third_class_rate_same", "path_len", "step_cv",
            "unorm_dip", "logp_drop", "min_conf_same", "min_conf_diff")
    res = {}
    for name in NAMES16:
        for m in ("lerp", "slerp"):
            rows = [cfg(f"E16-interp-{name}-z32-{m}-s{s}") for s in range(5)]
            rows = [r for r in rows if r]
            res[(name, m)] = {k: [r[k] for r in rows if r.get(k) is not None] for k in keys}
    if not any(v["mean_conf"] for v in res.values()):
        print("E16: chưa có số liệu")
        return None
    # hình 1: độ tin cậy và chuẩn của u theo bước
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    t = np.linspace(0, 1, 11)
    for name in NAMES16:
        for m, ls in (("lerp", "-"), ("slerp", "--")):
            cs = [curves[k]["conf_by_step"] for k in curves if k.startswith(f"E16-interp-{name}-z32-{m}-")]
            us = [curves[k]["unorm_by_step"] for k in curves if k.startswith(f"E16-interp-{name}-z32-{m}-")]
            if cs:
                axes[0].plot(t, np.mean(cs, 0), ls, color=C16[name], lw=2, label=f"{NAMES16[name]}, {m}")
                axes[1].plot(t, np.mean(us, 0), ls, color=C16[name], lw=2, label=f"{NAMES16[name]}, {m}")
    axes[0].set(xlabel="vị trí t trên đường nội suy", ylabel="độ tin cậy của bộ phân loại", title="E16. Độ tin cậy dọc đường (100 cặp × 5 seed)")
    axes[1].set(xlabel="vị trí t trên đường nội suy", ylabel="‖u‖ (tọa độ chuẩn hóa theo tiên nghiệm)", title="E16. Chuẩn của mã ẩn dọc đường")
    axes[0].legend(fontsize=10, ncol=1)
    save(fig, "E16_duong_noi_suy.png")
    # hình 2: lưới ảnh (seed 0): 3 mô hình × 2 kiểu, hai cặp ảnh
    grids = []
    for name in NAMES16:
        for m in ("lerp", "slerp"):
            p = os.path.join(RES, "E16", f"grid_{name}_{m}_s0.npy")
            if os.path.exists(p):
                grids.append((f"{NAMES16[name]}, {m}", np.load(p).astype(np.float32)))
    if grids:
        fig, axes = plt.subplots(len(grids), 2, figsize=(12, 1.25 * len(grids) + 0.6))
        for i, (lab, g) in enumerate(grids):
            for j, cap in enumerate(("cặp cùng chữ số", "cặp khác chữ số")):
                strip = np.concatenate(list(g[j, :, 0]), axis=1)
                ax = axes[i, j]
                ax.imshow(strip, cmap="gray", vmin=0, vmax=1)
                ax.set_xticks([]); ax.set_yticks([])
                if j == 0:
                    ax.set_ylabel(lab, rotation=0, ha="right", va="center", fontsize=11)
                if i == 0:
                    ax.set_title(cap)
        save(fig, "E16_luoi_noi_suy.png")
    tab = ["| Mô hình | Kiểu | Tin cậy TB | Tin cậy nhỏ nhất | Tỉ lệ \"chữ số thứ ba\" (cặp khác số) | Độ dài đường | step_cv | ‖u‖ giảm ở giữa |",
           "|---|---|---|---|---|---|---|---|"]
    for (name, m), d in res.items():
        tab.append(f"| {NAMES16[name]} | {m} | {ci_str(d['mean_conf'], 3)} | {ci_str(d['min_conf'], 3)} | {ci_str(d['third_class_rate_diff'], 3)} | "
                   f"{ci_str(d['path_len'], 2)} | {ci_str(d['step_cv'], 3)} | {ci_str(d['unorm_dip'], 3)} |")
    # chênh lệch có ghép cặp theo seed: slerp - lerp, VAE - AE
    diffs = {}
    for name in NAMES16:
        a, b = res[(name, "slerp")]["min_conf"], res[(name, "lerp")]["min_conf"]
        if len(a) == len(b) and a:
            diffs[f"slerp-lerp {name} min_conf"] = [x - y for x, y in zip(a, b)]
    for m in ("lerp", "slerp"):
        a, b = res[("VAE", m)]["min_conf"], res[("AE", m)]["min_conf"]
        if len(a) == len(b) and a:
            diffs[f"VAE-AE {m} min_conf"] = [x - y for x, y in zip(a, b)]
    tab += ["", "Chênh lệch ghép cặp theo seed (khoảng tin cậy 95% bootstrap):", "", "| So sánh | Chênh |", "|---|---|"]
    tab += [f"| {k} | {ci_str(v, 4)} |" for k, v in diffs.items()]
    NUM["E16"] = {f"{n}-{m}": d for (n, m), d in res.items()}
    NUM["E16"]["diffs"] = diffs
    return "\n".join(tab)


# ====================================================================================== E17
E17_NAMES = {"baseline": "baseline (E12)", "dw_0.5": "D hẹp 0,5×", "dw_2": "D rộng 2×", "lrg_1e-4+lrd_4e-4": "TTUR",
             "b1_0": "β₁ = 0", "b1_0.9": "β₁ = 0,9", "sn_1": "chuẩn hóa phổ ở D"}


def loss_tail(rid):
    p = os.path.join(RES, rid, "losses.csv")
    if not os.path.exists(p):
        return None
    ld = np.array([float(r["loss_d"]) for r in csv.DictReader(open(p))])
    k = max(2, len(ld) // 10)
    return float(ld[-k:].std(ddof=1))


def e17():
    rows_by = {"baseline": [(f"E12-DCGAN-z32-ckpt1-s{s}", "-ep30") for s in range(3)]}
    for v in list(E17_NAMES)[1:]:
        rows_by[v] = [(r["run_id"], "") for r in plan("E17", variant=v)]
    res = {}
    for v, lst in rows_by.items():
        d = {k: [] for k in ("fid", "fd", "ent", "cls", "prec", "rec", "std", "gn", "bad", "lap")}
        for rid, suf in lst:
            e = ev(rid, suf)
            tr = LOG.get(rid)
            if not e or not tr:
                continue
            c = e["cfg"]
            d["fid"].append(f(e["fid"])); d["fd"].append(f(e["fid_clf"])); d["ent"].append(c.get("entropy_bits"))
            d["cls"].append(c.get("n_classes")); d["prec"].append(c.get("precision")); d["rec"].append(c.get("recall"))
            d["lap"].append(c.get("lap_var"))
            d["std"].append(tr["cfg"].get("loss_d_std_last10") or loss_tail(rid))
            dg = V.diag_of(rid)
            d["gn"].append(float(np.median(dg["gnorm_g"])) if dg is not None else None)
            d["bad"].append(bool(gan_flags(tr)[0]) if v != "baseline" else False)
        res[v] = d
    if not any(res[v]["fid"] for v in res if v != "baseline"):
        print("E17: chưa có số liệu")
        return None
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    ax = axes[0]
    for i, v in enumerate(res):
        xs = [x for x in res[v]["fid"] if x is not None]
        if xs:
            ax.bar(i, np.mean(xs), color="#c0443f" if v != "baseline" else "#6b7785", alpha=0.75)
            ax.scatter([i] * len(xs), xs, color="black", s=18, zorder=3)
    ax.set_xticks(range(len(res)), [E17_NAMES[v] for v in res], rotation=30, ha="right")
    ax.set_ylabel("FID ở epoch 30 (thấp là tốt)")
    ax.set_title("E17. FID theo biến thể (cột: trung bình, chấm: từng seed)")
    ax = axes[1]
    for v in res:
        pts = [(s, x) for s, x in zip(res[v]["std"], res[v]["fid"]) if s is not None and x is not None]
        if pts:
            ax.scatter(*zip(*pts), s=40, label=E17_NAMES[v])
    ax.set_xlabel("độ lệch chuẩn loss D trong 10% số bước cuối")
    ax.set_ylabel("FID")
    ax.set_title("E17. Dao động của loss so với chất lượng")
    ax.legend(fontsize=9)
    save(fig, "E17_can_bang.png")
    paths, titles = [], []
    for v, rid in (("baseline", "E12-DCGAN-z32-ckpt1-s0"), ("dw_0.5", "E17-DCGAN-z32-dw0.5-s0"), ("dw_2", "E17-DCGAN-z32-dw2-s0"),
                   ("lrg_1e-4+lrd_4e-4", "E17-DCGAN-z32-ttur-s0"), ("sn_1", "E17-DCGAN-z32-sn-s0")):
        paths.append(os.path.join(RES, rid, "samples_epoch30.png"))
        titles.append(E17_NAMES[v])
    V.grid_strip(paths, titles, "E17_luoi_epoch30.png")
    tab = ["| Biến thể | FID | FD-MNIST | Entropy nhãn (bit) | Precision | Recall | Độ lệch chuẩn loss D cuối | Chuẩn grad G (trung vị) | Hỏng |",
           "|---|---|---|---|---|---|---|---|---|"]
    for v, d in res.items():
        tab.append(f"| {E17_NAMES[v]} | {ci_str(d['fid'], 1)} | {ci_str(d['fd'], 1)} | {ci_str(d['ent'], 3)} | {ci_str(d['prec'], 3)} | "
                   f"{ci_str(d['rec'], 3)} | {ci_str(d['std'], 3)} | {ci_str(d['gn'], 2)} | {sum(d['bad'])}/{len(d['bad'])} |")
    NUM["E17"] = res
    return "\n".join(tab)


# ====================================================================================== E18
RECON = {"bce": "BCE (Bernoulli)", "mse": "MSE (Gauss σ² = ½)", "l1": "L1 (Laplace)", "gauss": "Gauss, σ học được"}


def e18():
    res = {}
    for mdl in ("AE", "VAE"):
        for r_ in RECON:
            d = {k: [] for k in ("fid", "fd", "prec", "rec", "lap", "rlap", "mse", "kl", "au", "sigma", "real")}
            for row in plan("E18", model=mdl, variant=f"recon_{r_}"):
                tr, e = LOG.get(row["run_id"]), ev(row["run_id"])
                if not tr or not e:
                    continue
                c = e["cfg"]
                d["fid"].append(f(e["fid"])); d["fd"].append(f(e["fid_clf"])); d["prec"].append(c.get("precision"))
                d["rec"].append(c.get("recall")); d["lap"].append(c.get("lap_var")); d["rlap"].append(c.get("rec_lap_var"))
                d["real"].append(c.get("real_lap_var")); d["mse"].append(f(tr["recon_mse"])); d["kl"].append(f(tr["kl"]))
                d["au"].append(f(tr["active_units"])); d["sigma"].append(tr["cfg"].get("sigma"))
            res[(mdl, r_)] = {k: [x for x in v if x is not None] for k, v in d.items()}
    if not any(d["fid"] for d in res.values()):
        print("E18: chưa có số liệu")
        return None
    real = next((x for d in res.values() for x in d["real"] if x is not None), None)
    gan = [(ev(f"E12-DCGAN-z32-ckpt1-s{s}", "-ep30") or {}).get("cfg", {}).get("lap_var") for s in range(3)]
    gan = [x for x in gan if x is not None]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    ax = axes[0]
    xs = np.arange(len(RECON))
    for k, (mdl, key, lab, off, hatch) in enumerate((("AE", "rlap", "AE, ảnh tái tạo", -0.3, ""), ("AE", "lap", "AE, ảnh sinh", -0.1, "//"),
                                                     ("VAE", "rlap", "VAE, ảnh tái tạo", 0.1, ""), ("VAE", "lap", "VAE, ảnh sinh", 0.3, "//"))):
        ys = [np.mean(res[(mdl, r_)][key]) if res[(mdl, r_)][key] else np.nan for r_ in RECON]
        ax.bar(xs + off, ys, 0.2, color=V.C[mdl], alpha=0.85 if key == "rlap" else 0.45, hatch=hatch, label=lab)
    if real:
        ax.axhline(real, color="black", ls="--", lw=1.5, label="ảnh thật (test)")
    if gan:
        ax.axhline(np.mean(gan), color=V.C["DCGAN"], ls=":", lw=2, label="DCGAN (E12, epoch 30)")
    ax.set_xticks(xs, list(RECON.values()), rotation=15)
    ax.set_ylabel("phương sai Laplacian (cao là nét)")
    ax.set_title("E18. Độ nét theo hàm tái tạo")
    ax.set_ylim(0, (real or 0.16) * 1.08)
    ax.legend(fontsize=10, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax = axes[1]
    for (mdl, r_), d in res.items():
        if d["fid"] and d["lap"]:
            ax.scatter(np.mean(d["lap"]), np.mean(d["fid"]), s=70, color=V.C[mdl], marker="os^D"[list(RECON).index(r_)],
                       label=f"{mdl}, {r_}")
    ax.set_xlabel("độ nét ảnh sinh (phương sai Laplacian)")
    ax.set_ylabel("FID (thấp là tốt)")
    ax.set_ylim(0, None)
    ax.set_title("E18. Độ nét ảnh sinh và FID")
    ax.legend(fontsize=10, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
    save(fig, "E18_do_net.png")
    from PIL import Image
    ims = [(RECON[r_], os.path.join(RES, f"E18-VAE-z32-{r_}-s0", "recon16.png")) for r_ in RECON]
    ims = [(t, Image.open(p).convert("RGB")) for t, p in ims if os.path.exists(p)]
    if ims:
        fig, axes = plt.subplots(len(ims), 1, figsize=(12, 1.75 * len(ims)))
        for ax, (t, im) in zip(np.atleast_1d(axes), ims):
            ax.imshow(im.crop((0, 30, im.width, im.height)))
            ax.set_title(f"VAE, {t}: hàng trên ảnh thật, hàng dưới tái tạo", fontsize=12)
            ax.axis("off")
        save(fig, "E18_tai_tao_VAE.png")
    tab = ["| Mô hình | Hàm tái tạo | FID | FD-MNIST | Precision | Recall | Độ nét ảnh sinh | Độ nét ảnh tái tạo | MSE tái tạo | KL | Chiều hoạt động | σ học được |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (mdl, r_), d in res.items():
        tab.append(f"| {mdl} | {RECON[r_]} | {ci_str(d['fid'], 1)} | {ci_str(d['fd'], 1)} | {ci_str(d['prec'], 3)} | {ci_str(d['rec'], 3)} | "
                   f"{ci_str(d['lap'], 4)} | {ci_str(d['rlap'], 4)} | {ci_str(d['mse'], 4)} | {ci_str(d['kl'], 1)} | {ci_str(d['au'], 1)} | "
                   f"{ci_str(d['sigma'], 4)} |")
    tab.append(f"\nMốc: ảnh thật {vn(real, 4) if real else '—'}; DCGAN (E12, 3 seed) {vn(np.mean(gan), 4) if gan else '—'}.")
    NUM["E18"] = {f"{m}-{r_}": d for (m, r_), d in res.items()}
    NUM["E18"]["real_lap"] = real
    NUM["E18"]["gan_lap"] = gan
    return "\n".join(tab)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    parts = []
    for name, fn in (("E16 nội suy lerp và slerp (anh Long)", e16), ("E17 cân bằng G và D (anh Tân)", e17),
                     ("E18 nguồn gốc độ mờ (chị Tươi)", e18)):
        t = fn()
        if t:
            parts.append(f"## {name}\n\n{t}\n")
    open(os.path.join(OUT, "bang_dot3.md"), "w", encoding="utf-8").write(
        "# Bảng E16 đến E18 (sinh tự động từ nhật ký)\n\nKhoảng tin cậy: bootstrap 95% theo seed. n là số seed.\n\n" + "\n".join(parts))
    json.dump(NUM, open(os.path.join(OUT, "so_lieu_dot3.json"), "w"), ensure_ascii=False, default=float)
    print("xong:", os.path.join(OUT, "bang_dot3.md"))
