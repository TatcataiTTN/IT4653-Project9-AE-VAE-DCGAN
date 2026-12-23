# -*- coding: utf-8 -*-
"""Sinh MỌI số, bảng và hình của báo cáo từ nhật ký thí nghiệm (không gõ số tay vào .tex).

    python3 gen_assets.py [nhat_ky.csv] [--results <thư mục results/>]     (mặc định đọc nhật ký và results/ ở gốc kho mã)

Đầu ra:
  generated/so_lieu.tex      macro \\num{khóa}: số dùng trong lời văn, ví dụ \\num{fid.DCGAN} -> "13,0 ± 0,9"; khóa thiếu thì LaTeX báo lỗi (không im lặng)
  generated/bang_*.tex       bảng (đọc bằng \\input), số kiểu Việt qua vn_tables.py
  figures/demo/*.pdf         đồ thị đúng khổ in qua mpl_style.py (6,3 inch, chữ 8 đến 9 pt)
  figures/demo/*.png         lưới ảnh sinh và hình E2 chép từ results/ (do mã huấn luyện sinh)
Mục tiêu đo được (M1 đến M5) được ĐÁNH GIÁ BẰNG MÃ ở generated/bang_muc_tieu.tex: ô "đạt hay không" không do người gõ.
Quy ước thống kê giống tools/make_tables.py: dòng cuối của mỗi run_id; chỉ lượt ok vào trung bình; độ lệch chuẩn mẫu (chia n-1).
"""
import argparse
import csv
import os
import shutil
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Nguồn báo cáo nằm ở tai_lieu_nop/nguon/bao_cao/; nhật ký, kế hoạch, results/ và tools/ lấy từ gốc kho mã (lên ba cấp).
ROOT = os.environ.get("BTL_REPO") or os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import mpl_style as S                                            # noqa: E402
import vn_tables as V                                            # noqa: E402
from tools.make_tables import MODEL_ORDER, VARIANT_ORDER, build_records, fmt, mean_std   # noqa: E402
from tools.merge_logs import coverage, read_csv_strict, read_plan    # noqa: E402

GEN = os.path.join(HERE, "generated")
FIGDIR = os.path.join(HERE, "figures", "demo")
VKEY = {"baseline": "base", "no_bn": "nobn", "lr_d_1e-3": "lrd", "label_smooth_0.9": "ls"}
VNAME = {"baseline": "baseline", "no_bn": "bỏ BatchNorm", "lr_d_1e-3": r"lr của D = $10^{-3}$", "label_smooth_0.9": "nhãn thật 0,9"}
MNAME = {"AE": "AE", "VAE": "VAE", "DCGAN": "GAN (DCGAN)", "CVAE": "CVAE", "CGAN": "CGAN"}


def vnum(x, sig=3):
    """Số kiểu Việt (dấu phẩy thập phân) với `sig` chữ số có nghĩa."""
    return fmt({"n": 2, "mean": x, "std": 0.0}, sig).split(" ± ")[0].replace(".", ",")


def ms_str(vals, sig=3):
    ms = mean_std(vals)
    return fmt(ms, sig).replace(".", ",") if ms else "không có"


def _cfg(row):
    import json
    try:
        c = json.loads(row.get("config_json") or "{}")
        return c if isinstance(c, dict) else {}
    except ValueError:
        return {}


def pick(recs, **kw):
    return [r for r in recs if r["status"] == "ok" and all(r[k] == v for k, v in kw.items())]


def col(rs, key):
    return [r[key] for r in rs if r[key] is not None]


class Macros:
    def __init__(self):
        self.d = {}
        self.flags = {}

    def flag(self, name, value):
        self.flags[name] = bool(value)

    def set(self, key, val):
        self.d[key.replace("_", "-")] = val

    def write(self, path):
        lines = ["% Sinh tự động bởi gen_assets.py từ nhật ký thí nghiệm. KHÔNG sửa tay.",
                 r"\newcommand{\num}[1]{\csname num@#1\endcsname}"]
        for name, val in sorted(self.flags.items()):
            lines.append(r"\newif\ifhas" + name + r"\has" + name + ("true" if val else "false"))
        for k, v in sorted(self.d.items()):
            lines.append(r"\expandafter\def\csname num@" + k + r"\endcsname{" + v + "}")
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ số liệu và mục tiêu
def collect(recs, e2, M: Macros, plan_cov, rows):
    Z = sorted({r["latent_dim"] for r in recs if r["experiment"] == "E1"})
    for m in ("AE", "VAE"):
        for z in Z:
            rs = pick(recs, experiment="E1", model=m, latent_dim=z)
            for key, name in (("recon_mse", "recon"), ("kl", "kl"), ("active_units", "au"), ("bce", "bce")):
                v = col(rs, key)
                if v:
                    M.set(f"{name}.{m}.{z}", ms_str(v))
                    M.set(f"{name}.{m}.{z}.m", vnum(statistics.fmean(v)))
    for m in ("AE", "VAE"):
        rs = [x for x in e2 if x["model"] == m]
        for key, name in (("mean_conf", "conf"), ("min_conf", "minconf"), ("step_cv", "stepcv")):
            v = [x[key] for x in rs if x[key] is not None]
            if v:
                M.set(f"{name}.{m}", ms_str(v))
                M.set(f"{name}.{m}.m", vnum(statistics.fmean(v)))
    e3 = {m: pick(recs, experiment="E1", model=m, latent_dim=32) for m in ("AE", "VAE")}
    e3["DCGAN"] = pick(recs, experiment="E4", model="DCGAN", variant="baseline")
    for m, rs in e3.items():
        for key, name in (("fid", "fid"), ("fid_clf", "fdm"), ("entropy_bits", "ent")):
            v = col(rs, key)
            if v:
                M.set(f"{name}.{m}", ms_str(v))
                M.set(f"{name}.{m}.m", vnum(statistics.fmean(v)))
        v = col(rs, "n_classes")
        if v:
            M.set(f"modes.{m}", str(int(min(v))))
    for v_, k in VKEY.items():
        rs_all = [r for r in recs if r["experiment"] == "E4" and r["variant"] == v_]
        rs = pick(recs, experiment="E4", variant=v_)
        M.set(f"ok4.{k}", f"{len(rs)}/{len(rs_all)}")
        for key, name in (("fid", "fid4"), ("fid_clf", "fdm4"), ("loss_d_last", "ld4"), ("loss_g_last", "lg4")):
            v = col(rs, key)
            if v:
                M.set(f"{name}.{k}", ms_str(v))
                M.set(f"{name}.{k}.m", vnum(statistics.fmean(v)))
        v = col(rs, "n_classes")
        if v:
            M.set(f"modes4.{k}", str(int(min(v))))
    fb = col(pick(recs, experiment="E4", variant="baseline"), "fid")
    for v_, k in VKEY.items():
        fv = col(pick(recs, experiment="E4", variant=v_), "fid")
        if fb and fv and v_ != "baseline":
            M.set(f"ratio.{k}", vnum(statistics.fmean(fv) / statistics.fmean(fb)))
    # mở rộng
    for m in ("AE", "VAE", "DCGAN"):
        rs = pick(recs, experiment="E5", model=m)
        for key, name in (("fid", "e5.fid"), ("fid_clf", "e5.fdc")):
            v = col(rs, key)
            if v:
                M.set(f"{name}.{m}", ms_str(v))
    for m in ("DCGAN", "VAE"):
        v = col(pick(recs, experiment="E6", model=m), "fid")
        if v:
            M.set(f"e6.fid.{m}", ms_str(v))
    au = {int(r["variant"].split("_")[-1]): r["auroc"] for r in pick(recs, experiment="E7") if r["auroc"] is not None}
    if au:
        for d, a in au.items():
            M.set(f"e7.{d}", vnum(a))
        M.set("e7.mean", ms_str(list(au.values())))
        M.set("e7.min", vnum(min(au.values())))
        M.set("e7.max", vnum(max(au.values())))
        M.set("e7.dmin", str(min(au, key=au.get)))
        M.set("e7.dmax", str(max(au, key=au.get)))
        M.set("e7.nbelow", str(sum(1 for a in au.values() if a < 0.5)))
    for m in ("CVAE", "CGAN"):
        rs = pick(recs, experiment="E8", model=m)
        for key, name in (("fid", "e8.fid"), ("cond_acc", "e8.acc"), ("fid_clf", "e8.fdm")):
            v = col(rs, key)
            if v:
                M.set(f"{name}.{m}", ms_str(v, 4 if key == "cond_acc" else 3))
    # chung
    M.set("n.log", str(len(rows)))
    M.set("n.done", str(sum(d["done"] for d in plan_cov.values())))
    M.set("n.plan", str(sum(d["total"] for d in plan_cov.values())))
    for e, d in plan_cov.items():
        M.set(f"n.{e}", f"{d['done']}/{d['total']}")
    commits = sorted({r["git_commit"] for r in rows if r["git_commit"]})
    M.set("commit", ", ".join(commits) if commits else "không ghi")
    gpus = sorted({r["device"] for r in rows if r["device"] and r["device"] != "cpu"})
    torchs = sorted({r["torch_version"] for r in rows if r["torch_version"]})
    M.set("gpu", ", ".join(gpus) if gpus else "không ghi")
    M.set("torch", ", ".join(torchs).replace("+", "+") if torchs else "không ghi")
    hrs = sum(r["train_time_s"] for r in recs if r["train_time_s"] is not None) / 3600
    M.set("hours", vnum(hrs, 2))
    cfgs = {}
    for r in rows:
        c = _cfg(r)
        cfgs.setdefault((r["experiment"], r["model"], r["latent_dim"], c.get("variant", "")), c)
        if "classifier_test_acc" in c and c["classifier_test_acc"] and r["dataset"] == "MNIST" and not M.d.get("clf.acc"):
            M.set("clf.acc", vnum(float(c["classifier_test_acc"]), 4))
    thou = lambda n: f"{int(n):,}".replace(",", r"\,")                                   # noqa: E731
    for m in ("AE", "VAE"):
        c = cfgs.get(("E1", m, "32", ""))
        if c and "n_params" in c:
            M.set(f"par.{m}", thou(c["n_params"]))
    c = cfgs.get(("E4", "DCGAN", "32", "baseline"))
    if c and "n_params_g" in c:
        M.set("par.G", thou(c["n_params_g"]))
        M.set("par.D", thou(c["n_params_d"]))
    for m in ("AE", "VAE"):
        v = col(pick(recs, experiment="E1", model=m), "train_time_s")
        if v:
            M.set(f"time.{m}", vnum(statistics.fmean(v), 3))
    v = col(pick(recs, experiment="E4", model="DCGAN"), "train_time_s")
    if v:
        M.set("time.DCGAN", vnum(statistics.fmean(v), 3))


def extra_macros(recs, results_dir, M):
    """Tỉ lệ nhãn nhiều nhất và ít nhất của ảnh sinh, và đỉnh loss G đầu huấn luyện (trung bình các seed), theo biến thể E4."""
    import numpy as np
    for v, k in VKEY.items():
        hs = [r["hist"] for r in pick(recs, experiment="E4", variant=v) if r["hist"]]
        if hs:
            tot = [sum(h[i] for h in hs) for i in range(10)]
            sh = [x / sum(tot) * 100 for x in tot]
            M.set(f"sh.{k}.max", vnum(max(sh), 3))
            M.set(f"sh.{k}.maxc", str(sh.index(max(sh))))
            M.set(f"sh.{k}.min", vnum(min(sh), 3))
            M.set(f"sh.{k}.minc", str(sh.index(min(sh))))
        peaks = []
        for r in recs:
            if r["experiment"] == "E4" and r["variant"] == v and r["status"] in ("ok", "diverged"):
                p = os.path.join(results_dir, r["run_id"], "losses.csv")
                if os.path.exists(p):
                    with open(p, newline="", encoding="utf-8") as f:
                        g = [float(x["loss_g"]) for x in csv.DictReader(f)]
                    if len(g) > 200:
                        peaks.append(float(np.convolve(g, np.ones(200) / 200, mode="valid").max()))
        if peaks:
            M.set(f"gpeak.{k}", vnum(statistics.fmean(peaks), 3))


def goals(recs, e2):
    """Mục tiêu đo được: (mã, nội dung, kết quả đo, đạt?). Đạt hay không do mã tính."""
    out = []
    mean = lambda rs, k: statistics.fmean(col(rs, k)) if col(rs, k) else None            # noqa: E731
    Z = sorted({r["latent_dim"] for r in recs if r["experiment"] == "E1"})
    if Z:
        diffs = []
        for z in Z:
            a, v = mean(pick(recs, experiment="E1", model="AE", latent_dim=z), "recon_mse"), mean(pick(recs, experiment="E1", model="VAE", latent_dim=z), "recon_mse")
            if a is not None and v is not None:
                diffs.append((z, a < v))
        ok = bool(diffs) and all(x for _, x in diffs)
        tie = []
        for z in Z:
            a_ = mean_std(col(pick(recs, experiment="E1", model="AE", latent_dim=z), "recon_mse"))
            v_ = mean_std(col(pick(recs, experiment="E1", model="VAE", latent_dim=z), "recon_mse"))
            if a_ and v_ and abs(a_["mean"] - v_["mean"]) <= max(a_["std"] or 0, v_["std"] or 0):
                tie.append(z)
        out.append(("M1", "Sai số tái tạo trung bình của AE nhỏ hơn của VAE ở mọi chiều ẩn z", "AE nhỏ hơn VAE ở z = " + ", ".join(str(z) for z, x in diffs if x) + ("" if ok else "; không ở z = " + ", ".join(str(z) for z, x in diffs if not x))
                    + ("; ở z = " + ", ".join(str(z) for z in tie) + " chênh lệch nằm trong độ lệch chuẩn" if tie else ""), ok))
        mono = {}
        for m in ("AE", "VAE"):
            vals = [mean(pick(recs, experiment="E1", model=m, latent_dim=z), "recon_mse") for z in Z if z <= 32]
            mono[m] = all(a > b for a, b in zip(vals, vals[1:]))
        out.append(("M2", "Sai số tái tạo giảm khi z tăng từ 2 qua 8 đến 32, cả AE và VAE", "AE " + ("giảm" if mono["AE"] else "không giảm") + ", VAE " + ("giảm" if mono["VAE"] else "không giảm"), all(mono.values())))
    ca, cv = [x["mean_conf"] for x in e2 if x["model"] == "AE" and x["mean_conf"] is not None], [x["mean_conf"] for x in e2 if x["model"] == "VAE" and x["mean_conf"] is not None]
    if ca and cv:
        noise = abs(statistics.fmean(cv) - statistics.fmean(ca)) <= max(statistics.stdev(cv) if len(cv) > 1 else 0, statistics.stdev(ca) if len(ca) > 1 else 0)
        out.append(("M3", "độ tin cậy trung bình dọc đường nội suy của VAE không thấp hơn của AE", f"VAE {ms_str(cv)}, AE {ms_str(ca)}"
                    + ("; chênh lệch nằm trong độ lệch chuẩn" if noise else ""), statistics.fmean(cv) >= statistics.fmean(ca)))
    fa, fv, fg = (mean(pick(recs, experiment="E1", model="AE", latent_dim=32), "fid"), mean(pick(recs, experiment="E1", model="VAE", latent_dim=32), "fid"),
                  mean(pick(recs, experiment="E4", model="DCGAN", variant="baseline"), "fid"))
    if None not in (fa, fv, fg):
        out.append(("M4", "FID ở z = 32 xếp GAN < VAE < AE (trung bình 3 seed)", f"GAN {vnum(fg)}, VAE {vnum(fv)}, AE {vnum(fa)}", fg < fv < fa))
    fb, fn = mean(pick(recs, experiment="E4", variant="baseline"), "fid"), mean(pick(recs, experiment="E4", variant="no_bn"), "fid")
    if None not in (fb, fn):
        out.append(("M5", "bỏ BatchNorm làm FID trung bình tăng ít nhất 20% so với baseline", f"tăng {vnum((fn / fb - 1) * 100)}%", fn >= 1.2 * fb))
    return out


# ------------------------------------------------------------------ bảng
def tables(recs, e2, plan_cov):
    Z = sorted({r["latent_dim"] for r in recs if r["experiment"] == "E1"})
    rows = []
    for m in ("AE", "VAE"):
        for z in Z:
            rs = pick(recs, experiment="E1", model=m, latent_dim=z)
            if rs:
                rows.append([m, str(z), ms_str(col(rs, "recon_mse"), 3), ms_str(col(rs, "bce"), 3), ms_str(col(rs, "kl"), 3) if m == "VAE" else "không có",
                             ms_str(col(rs, "active_units"), 3)])
    if rows:
        V.write_table("bang_e1", ["Mô hình", "z", "recon_mse", "BCE/ảnh", "KL/ảnh", "chiều hoạt động"], rows, "lrrrrr")
    rows = []
    for m in ("AE", "VAE"):
        rs = [x for x in e2 if x["model"] == m]
        if rs:
            rows.append([m, ms_str([x["mean_conf"] for x in rs], 4), ms_str([x["min_conf"] for x in rs], 3), ms_str([x["step_cv"] for x in rs], 3)])
    if rows:
        V.write_table("bang_e2", ["Mô hình", "độ tin cậy trung bình", "độ tin cậy thấp nhất", "step_cv"], rows, "lrrr")
    rows = []
    for m, rs in (("AE", pick(recs, experiment="E1", model="AE", latent_dim=32)), ("VAE", pick(recs, experiment="E1", model="VAE", latent_dim=32)),
                  ("GAN (DCGAN)", pick(recs, experiment="E4", model="DCGAN", variant="baseline"))):
        if rs:
            rows.append([m, ms_str(col(rs, "fid")), ms_str(col(rs, "fid_clf")), str(int(min(col(rs, "n_classes")))) if col(rs, "n_classes") else "không có", ms_str(col(rs, "entropy_bits"), 3)])
    if rows:
        V.write_table("bang_e3", ["Mô hình (z = 32)", "FID", "FD-MNIST", "số lớp có mặt", "entropy nhãn (bit)"], rows, "lrrrr")
    rows = []
    for v in VARIANT_ORDER:
        allr = [r for r in recs if r["experiment"] == "E4" and r["variant"] == v]
        rs = pick(recs, experiment="E4", variant=v)
        if allr:
            rows.append([VNAME[v], f"{len(rs)}/{len(allr)}", ms_str(col(rs, "fid")), ms_str(col(rs, "fid_clf")), str(int(min(col(rs, "n_classes")))) if col(rs, "n_classes") else "không có",
                         ms_str(col(rs, "loss_d_last"), 3), ms_str(col(rs, "loss_g_last"), 3)])
    if rows:
        V.write_table("bang_e4", ["Biến thể", "đạt", "FID", "FD-MNIST", "số lớp", "loss D cuối", "loss G cuối"], rows, "lrrrrrr")
    rows = []
    for e, m, label in (("E5", "AE", "Fashion-MNIST, AE"), ("E5", "VAE", "Fashion-MNIST, VAE"), ("E5", "DCGAN", "Fashion-MNIST, GAN"),
                        ("E6", "VAE", "CelebA 64×64, VAE"), ("E6", "DCGAN", "CelebA 64×64, GAN"), ("E8", "CVAE", "MNIST có nhãn, CVAE"), ("E8", "CGAN", "MNIST có nhãn, CGAN")):
        rs = pick(recs, experiment=e, model=m)
        if rs:
            rows.append([label, str(len({r["seed"] for r in rs})), ms_str(col(rs, "fid")), ms_str(col(rs, "fid_clf")) if e != "E6" else "không có",
                         ms_str(col(rs, "cond_acc"), 4) if e == "E8" else "không có"])
    if rows:
        V.write_table("bang_mo_rong", ["Thí nghiệm, mô hình", "số seed", "FID", "FD", "cond_acc"], rows, "lrrrr")
    g = goals(recs, e2)
    if g:
        rows = [[a, b, c, "Đạt" if p else "Không đạt"] for a, b, c, p in g]
        write_goal_table(rows)
    return g


def write_goal_table(rows):
    os.makedirs(GEN, exist_ok=True)
    lines = [r"\begin{tabular}{@{}p{0.9cm}p{6.6cm}p{5.2cm}p{1.9cm}@{}}", r"\toprule",
             r"\textbf{Mục tiêu} & \textbf{Nội dung} & \textbf{Kết quả đo} & \textbf{Đạt hay không} \\", r"\midrule"]
    for a, b, c, d in rows:
        b = (b.replace("%", r"\%").replace("recon_mse", r"\texttt{recon\_mse}").replace(" < ", " $<$ ")
             .replace("chiều ẩn z", "chiều ẩn $z$").replace("khi z tăng", "khi $z$ tăng").replace("ở z = 32", "ở $z = 32$"))
        c = c.replace("z = ", "$z$ = ")
        lines.append(f"{a} & {b} & {V.vn(c)} & {d} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(GEN, "bang_muc_tieu.tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# ------------------------------------------------------------------ hình
def figures(recs, e2, results_dir):
    import matplotlib.pyplot as plt
    import numpy as np
    S.apply_print_style()
    made = []
    Z = sorted({r["latent_dim"] for r in recs if r["experiment"] == "E1"})
    if Z:
        fig, ax = plt.subplots(figsize=(S.W_FULL, 2.5))
        for m, c in (("AE", S.RED), ("VAE", S.NAVY)):
            st = [(z, mean_std(col(pick(recs, experiment="E1", model=m, latent_dim=z), "recon_mse"))) for z in Z]
            st = [(z, s) for z, s in st if s]
            ax.errorbar([z for z, _ in st], [s["mean"] for _, s in st], yerr=[s["std"] or 0 for _, s in st], marker="o", ms=4, capsize=3, color=c, label=m)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(Z)
        ax.set_xticklabels([str(z) for z in Z])
        ax.set_xlabel("chiều ẩn z")
        ax.set_ylabel("recon_mse (tập test)")
        ax.legend(frameon=False)
        S.save(fig, "hinh_e1")
        made.append("hinh_e1")
    e3 = [("AE", pick(recs, experiment="E1", model="AE", latent_dim=32)), ("VAE", pick(recs, experiment="E1", model="VAE", latent_dim=32)),
          ("GAN", pick(recs, experiment="E4", model="DCGAN", variant="baseline"))]
    e4 = [(v, pick(recs, experiment="E4", variant=v)) for v in VARIANT_ORDER]
    if any(col(rs, "fid") for _, rs in e3):
        fig, (a1, a2) = plt.subplots(1, 2, figsize=(S.W_FULL, 2.5), gridspec_kw={"width_ratios": [3, 4]})
        for ax, items, names in ((a1, e3, [n for n, _ in e3]), (a2, e4, ["baseline", "bỏ BN", "lr D\n$10^{-3}$", "nhãn\n0,9"])):
            for i, (_, rs) in enumerate(items):
                v = col(rs, "fid")
                ms = mean_std(v)
                if ms:
                    ax.bar(i, ms["mean"], yerr=ms["std"] or 0, capsize=3, color=S.NAVY if ax is a1 else S.GRAY, alpha=.85, width=.6)
                    ax.scatter([i] * len(v), v, color="black", s=7, zorder=3)
            ax.set_xticks(range(len(items)))
            ax.set_xticklabels(names)
        a1.set_ylabel("FID (nhỏ hơn là tốt hơn)")
        a1.set_title("z = 32, so sánh ba họ", fontsize=9)
        a2.set_title("bốn biến thể của GAN", fontsize=9)
        S.save(fig, "hinh_fid")
        made.append("hinh_fid")
    # đường loss GAN và phân bố nhãn
    ser = {}
    for r in recs:
        if r["experiment"] == "E4" and r["status"] in ("ok", "diverged"):
            p = os.path.join(results_dir, r["run_id"], "losses.csv")
            if os.path.exists(p):
                with open(p, newline="", encoding="utf-8") as f:
                    rows = list(csv.DictReader(f))
                ser[r["run_id"]] = (r["variant"], r["seed"], [float(x["loss_d"]) for x in rows], [float(x["loss_g"]) for x in rows])
    if ser:
        fig, axes = plt.subplots(1, 4, figsize=(S.W_FULL, 2.2), sharey=True)
        for ax, v in zip(axes, VARIANT_ORDER):
            for _, (vv, seed, d, g) in sorted(ser.items()):
                if vv == v:
                    w = 200
                    sm = lambda a: np.convolve(a, np.ones(w) / w, mode="valid")        # noqa: E731
                    if len(d) > w:
                        ax.plot(sm(d), color=S.RED, lw=.8, alpha=.7, label="D" if seed == 0 else None)
                        ax.plot(sm(g), color=S.NAVY, lw=.8, alpha=.7, label="G" if seed == 0 else None)
            ax.set_title(VNAME[v].replace("$10^{-3}$", "$10^{-3}$"), fontsize=8)
            ax.set_xlabel("bước")
        axes[0].set_ylabel("loss (trung bình trượt)")
        axes[0].legend(frameon=False, fontsize=7)
        S.save(fig, "hinh_loss")
        made.append("hinh_loss")
    hists = {v: [r["hist"] for r in pick(recs, experiment="E4", variant=v) if r["hist"]] for v in VARIANT_ORDER}
    if any(hists.values()):
        fig, axes = plt.subplots(1, 4, figsize=(S.W_FULL, 1.7), sharey=True)
        for ax, v in zip(axes, VARIANT_ORDER):
            hs = hists[v]
            if hs:
                tot = [sum(h[i] for h in hs) for i in range(10)]
                ax.bar(range(10), [x / sum(tot) for x in tot], color=S.GREEN)
                ax.axhline(0.1, color=S.GRAY, ls="--", lw=.7)
            ax.set_xticks(range(0, 10, 3))
            ax.set_title(VNAME[v], fontsize=8)
        axes[0].set_ylabel("tỉ lệ ảnh sinh")
        axes[1].set_xlabel("nhãn do bộ phân loại gán")
        S.save(fig, "hinh_nhan")
        made.append("hinh_nhan")
    au = {int(r["variant"].split("_")[-1]): r["auroc"] for r in pick(recs, experiment="E7") if r["auroc"] is not None}
    if au:
        fig, ax = plt.subplots(figsize=(S.W_FULL, 1.9))
        ax.bar(sorted(au), [au[d] for d in sorted(au)], color=S.ORANGE, width=.65)
        ax.axhline(0.5, color=S.GRAY, ls="--", lw=.8)
        ax.set_xticks(range(10))
        ax.set_xlabel("chữ số bị loại khỏi tập huấn luyện (coi là bất thường)")
        ax.set_ylabel("AUROC")
        S.save(fig, "hinh_e7")
        made.append("hinh_e7")
    # lưới ảnh sinh cùng epoch (chép từ results/)
    grids = [("AE", "E1-AE-z32-s0"), ("VAE", "E1-VAE-z32-s0"), ("GAN", "E4-DCGAN-z32-baseline-s0")]
    paths = [(n, os.path.join(results_dir, rid, "samples_epoch30.png")) for n, rid in grids]
    if all(os.path.exists(p) for _, p in paths):
        import matplotlib.image as mpimg
        fig, axes = plt.subplots(1, 3, figsize=(S.W_FULL, 2.45))
        for ax, (n, p) in zip(axes, paths):
            im = mpimg.imread(p)
            ax.imshow(im[24:])                      # bỏ dải tiêu đề nhỏ in sẵn trong ảnh lưới, ghi nhãn bằng tiêu đề đủ cỡ
            ax.set_title(n, fontsize=9, pad=3)
            ax.axis("off")
        S.save(fig, "hinh_luoi")
        made.append("hinh_luoi")
    e2dir = os.path.join(results_dir, "E2")
    for src, dst in (("interp_z32_s0.png", "e2_noi_suy.png"), ("latent_map_z2_s0.png", "e2_ban_do_an.png")):
        if os.path.exists(os.path.join(e2dir, src)):
            os.makedirs(FIGDIR, exist_ok=True)
            shutil.copyfile(os.path.join(e2dir, src), os.path.join(FIGDIR, dst))
            made.append(dst)
    return made


def clean():
    """Xóa bảng, hình và số liệu của lần chạy trước (tránh dùng nhầm tệp cũ khi lần này không có dữ liệu tương ứng)."""
    import glob
    for pat in (os.path.join(GEN, "*.tex"), os.path.join(FIGDIR, "hinh_*.pdf"), os.path.join(FIGDIR, "e2_*.png")):
        for f in glob.glob(pat):
            os.remove(f)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default=os.path.join(ROOT, "nhat_ky_thi_nghiem.csv"))
    ap.add_argument("--results", default=os.path.join(ROOT, "results"))
    ap.add_argument("--plan", default=os.path.join(ROOT, "ke_hoach_lan_chay.csv"))
    a = ap.parse_args(argv)
    rows = read_csv_strict(a.log, allow_old_header=True)
    recs, e2 = build_records(rows)
    plan_cov = coverage(rows, {k: r for k, r in read_plan(a.plan).items() if r.get("loai") != "khao_sat"})   # E9 là khảo sát, tính riêng
    os.makedirs(GEN, exist_ok=True)
    M = Macros()
    clean()
    collect(recs, e2, M, plan_cov, rows)
    extra_macros(recs, a.results, M)
    full = coverage(rows, read_plan(a.plan))                                     # cả E9: số lượt kế hoạch của mọi đợt
    M.set("n.plan.all", str(sum(d["total"] for d in full.values())))
    M.set("n.done.all", str(sum(d["done"] for d in full.values())))
    M.set("hours.all", vnum(sum(float(r["train_time_s"]) for r in rows if r.get("train_time_s") not in (None, "")) / 3600, 3))
    dup = {}
    for r in rows:
        dup.setdefault(r["run_id"], []).append(r)
    dup = {k: v for k, v in dup.items() if len(v) > 1}
    mx = 0.0
    for v in dup.values():
        for c in ("fid", "recon_mse", "kl", "auroc", "loss_d_last", "loss_g_last"):
            xs = [float(x[c]) for x in v if x.get(c) not in (None, "")]
            if len(xs) > 1:
                mx = max(mx, max(xs) - min(xs))
    M.set("rep.dup.n", str(len(dup)))
    e = int(f"{mx:.0e}".split("e")[1]) if mx else 0
    M.set("rep.dup.max", f"{round(mx / 10 ** e)} \\cdot 10^{{{e}}}" if mx else "0")
    M.write(os.path.join(GEN, "so_lieu.tex"))
    g = tables(recs, e2, plan_cov)
    made = figures(recs, e2, a.results)
    have = lambda **kw: bool(col(pick(recs, **kw), "recon_mse")) or bool(col(pick(recs, **kw), "fid"))     # noqa: E731
    e1 = all(col(pick(recs, experiment="E1", model=m, latent_dim=z), "recon_mse") for m in ("AE", "VAE") for z in (2, 8, 32, 128))
    e3 = all(col(pick(recs, **kw), "fid") for kw in (dict(experiment="E1", model="AE", latent_dim=32), dict(experiment="E1", model="VAE", latent_dim=32),
                                                       dict(experiment="E4", model="DCGAN", variant="baseline")))
    e4 = all(col(pick(recs, experiment="E4", variant=v), "fid") for v in VARIANT_ORDER)
    M.flag("Eone", e1)
    M.flag("Etwo", bool(e2))
    M.flag("Ethree", e3)
    M.flag("Efour", e4)
    M.flag("Eseven", bool([r for r in pick(recs, experiment="E7") if r["auroc"] is not None]))
    M.flag("Ext", any(pick(recs, experiment=e) for e in ("E5", "E6", "E7", "E8")))
    M.flag("All", e1 and e3 and e4 and bool(e2))
    M.flag("Goals", len(g) == 5)
    words = {"M1": "Mone", "M2": "Mtwo", "M3": "Mthree", "M4": "Mfour", "M5": "Mfive"}
    done_ids = {gid for gid, *_ in g}
    for gid, w in words.items():
        M.flag("Goal" + w, any(ok for i, _, _, ok in g if i == gid))
        M.flag("Done" + w, gid in done_ids)          # \ifhasGoalMone ... : lời văn đổi theo kết quả đo, không theo kỳ vọng
    M.set("goals.ok", str(sum(1 for *_, ok in g if ok)))
    M.set("goals.n", str(len(g)))
    M.write(os.path.join(GEN, "so_lieu.tex"))
    print(f"{len(rows)} dòng nhật ký, {len(M.d)} số, {len(g)} mục tiêu, hình: {', '.join(made)}")
    for gid, text, res, ok in g:
        print(f"  {gid}: {'Đạt' if ok else 'Không đạt'}  ({res})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
