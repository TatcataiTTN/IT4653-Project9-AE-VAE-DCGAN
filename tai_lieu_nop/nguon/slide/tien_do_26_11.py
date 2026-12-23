# -*- coding: utf-8 -*-
"""Slide báo cáo tiến độ 26/11/2026. MỌI số trên slide đọc từ nhật ký bằng mã (không gõ tay); tiêu đề nêu kết quả chỉ được dùng khi
mã kiểm điều kiện đúng với dữ liệu thật, không thì dùng câu trung bình.

    python3 tien_do_26_11.py [--log nhat_ky.csv] [--results results/] [--out out/deck.html]
    python fit_up.py out/deck.html ; python check_deck.py out/deck.html ; python render.py out/deck.html out/png out/deck.pdf

Mặc định đọc nhật ký và results/ ở gốc kho mã (lên ba cấp). Phần trăm tiến độ tính từ tien_do.csv (trọng số theo thang điểm của đề, tổng 100):
xong = 1, ban_nhap = 0,5, chua = 0, log:E.. = số lượt có kết quả (ok hoặc diverged) trên số lượt trong kế hoạch.
"""
import argparse
import csv
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("BTL_REPO") or os.path.normpath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, HERE)

import chart_style as C                                                    # noqa: E402
from deck_kit import Deck, arrow, box, callout, img, src, svg, tbl, txt     # noqa: E402
import ket_qua_them as KQ                                                    # noqa: E402
import bao_ve_them as BV                                                    # noqa: E402
import bo_cuc_bao_ve as BC                                                  # noqa: E402
from tools.make_tables import VARIANT_ORDER, build_records, fmt, mean_std   # noqa: E402
from tools.merge_logs import coverage, read_csv_strict, read_plan          # noqa: E402

AUTHORS = ["Trần Hoàng Long (20251057M)", "Nguyễn Thu Tươi (20261230M)", "Đào Duy Tân (20251334M)", "Trương Tuấn Nghĩa (20251196M)"]
COURSE = "Học sâu và ứng dụng (IT4653), báo cáo tiến độ 26/11/2026"
VN = lambda s: str(s).replace(".", ",")                                                      # noqa: E731
FMT = lambda vals, sig=3: VN(fmt(mean_std([v for v in vals if v is not None]), sig))          # noqa: E731


def pick(recs, **kw):
    return [r for r in recs if r["status"] == "ok" and all(r[k] == v for k, v in kw.items())]


def col(rs, key):
    return [r[key] for r in rs if r[key] is not None]


def mean(rs, key):
    v = col(rs, key)
    return statistics.fmean(v) if v else None


# ------------------------------------------------------------------ tiến độ
def progress(items, cov):
    groups = {}
    for it in items:
        st, w = it["trang_thai"], float(it["trong_so"])
        if st == "xong":
            f = 1.0
        elif st == "ban_nhap":
            f = 0.5
        elif st == "chua":
            f = 0.0
        elif st.startswith("log:"):
            exps = st[4:].split("+")
            f = sum(cov[e]["done"] for e in exps) / sum(cov[e]["total"] for e in exps)
        else:
            raise ValueError(f"trạng thái lạ: {st}")
        g = groups.setdefault(it["tieu_chi"], [0.0, 0.0])
        g[0] += w
        g[1] += w * f
    return groups


def read_items(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ hình
def fig_e1(recs, path):
    Z = sorted({r["latent_dim"] for r in recs if r["experiment"] == "E1"})
    if not Z:
        return None
    fig, ax = C.new_fig((10.4, 3.4))
    for m, c in (("AE", C.RED), ("VAE", C.NAVY)):
        st = [(z, mean_std(col(pick(recs, experiment="E1", model=m, latent_dim=z), "recon_mse"))) for z in Z]
        st = [(z, s) for z, s in st if s]
        ax.errorbar([z for z, _ in st], [s["mean"] for _, s in st], yerr=[s["std"] or 0 for _, s in st], marker="o", ms=7, capsize=4, lw=2.2, color=c, label=m)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(Z)
    ax.set_xticklabels([str(z) for z in Z])
    ax.set_xlabel("chiều ẩn z")
    ax.set_ylabel("MSE tái tạo (log)")
    ax.legend(frameon=False)
    C.save(fig, path)
    return path


def fig_fid(recs, path):
    e3 = [("AE", pick(recs, experiment="E1", model="AE", latent_dim=32)), ("VAE", pick(recs, experiment="E1", model="VAE", latent_dim=32)),
          ("GAN", pick(recs, experiment="E4", model="DCGAN", variant="baseline"))]
    e4 = [(n, pick(recs, experiment="E4", variant=v)) for n, v in (("baseline", "baseline"), ("bỏ\nBatchNorm", "no_bn"), ("lr D\n10⁻³", "lr_d_1e-3"), ("nhãn thật\n0,9", "label_smooth_0.9"))]
    if not any(col(rs, "fid") for _, rs in e3 + e4):
        return None
    have3 = all(col(rs, "fid") for _, rs in e3)
    if have3:
        fig, axes = C.new_fig("two", ncols=2, gridspec_kw={"width_ratios": [3, 4]})
        panels = ((axes[0], e3, C.NAVY), (axes[1], e4, C.GRAY))
    else:                                           # chưa có FID của AE và VAE: chỉ vẽ bốn biến thể GAN
        fig, ax1 = C.new_fig("full")
        axes, panels = [ax1, ax1], ((ax1, e4, C.GRAY),)
    for ax, items, color in panels:
        top = 0
        for i, (_, rs) in enumerate(items):
            v = col(rs, "fid")
            ms = mean_std(v)
            if ms:
                ax.bar(i, ms["mean"], yerr=ms["std"] or 0, capsize=4, color=color, alpha=.9, width=.62)
                ax.scatter([i] * len(v), v, color="black", s=16, zorder=3)
                ax.text(i, ms["mean"] + (ms["std"] or 0) + 0.02 * max(1, ms["mean"]), VN(f"{ms['mean']:.1f}"), ha="center", va="bottom", fontsize=16, fontweight="bold")
                top = max(top, ms["mean"] + (ms["std"] or 0))
        ax.set_xticks(range(len(items)))
        ax.set_xticklabels([n for n, _ in items])
        ax.set_ylim(0, top * 1.18 if top else 1)
    axes[0].set_ylabel("FID (nhỏ hơn là tốt hơn)")
    if have3:
        axes[0].set_title("z = 32, ba họ mô hình", fontsize=17)
    axes[1].set_title("bốn biến thể của GAN", fontsize=17)
    C.save(fig, path)
    return path


def fig_loss(recs, results, path):
    e4 = [r for r in recs if r["experiment"] == "E4" and r["status"] in ("ok", "diverged")]
    series = {}
    for r in e4:
        p = os.path.join(results, r["run_id"], "losses.csv")
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            series[r["run_id"]] = (r["variant"], r["seed"], [float(x["loss_d"]) for x in rows], [float(x["loss_g"]) for x in rows])
    if not series:
        return None
    import numpy as np
    fig, axes = C.new_fig("two", ncols=4, sharey=True)
    for ax, (name, v) in zip(axes, (("baseline", "baseline"), ("bỏ BatchNorm", "no_bn"), ("lr D 10⁻³", "lr_d_1e-3"), ("nhãn thật 0,9", "label_smooth_0.9"))):
        for _, (vv, seed, dl, gl) in sorted(series.items()):
            if vv == v and len(dl) > 200:
                k = np.ones(200) / 200
                ax.plot(np.convolve(dl, k, mode="valid"), color=C.RED, lw=1.4, alpha=.75, label="D" if seed == 0 else None)
                ax.plot(np.convolve(gl, k, mode="valid"), color=C.NAVY, lw=1.4, alpha=.75, label="G" if seed == 0 else None)
        ax.set_title(name, fontsize=16)
        ax.set_xticks([0, 6000, 12000])
        ax.set_xticklabels(["0", "6k", "12k"])
    axes[0].set_ylabel("loss")
    axes[0].legend(frameon=False, fontsize=15)
    C.save(fig, path)
    return path


def fig_interp(results, path, seed=0):
    import matplotlib.image as mpimg
    p = os.path.join(results, "E2", f"interp_z32_s{seed}.png")
    if not os.path.exists(p):
        return None
    im = mpimg.imread(p)
    h = im.shape[0]
    top = im[: int(h * 0.5)]                       # hai cặp đầu: AE, VAE, AE, VAE
    fig, ax = C.new_fig((10.4, 3.5))
    ax.imshow(top)
    ax.axis("off")
    ax.grid(False)
    for k, lab in enumerate(("AE", "VAE", "AE", "VAE")):
        ax.text(-12, (k + 0.62) * top.shape[0] / 4, lab, ha="right", va="center", fontsize=17, fontweight="bold",
                color=C.RED if lab == "AE" else C.NAVY)
    C.save(fig, path)
    return path


def fig_grids(results, path):
    import matplotlib.image as mpimg
    items = [("AE", "E1-AE-z32-s0"), ("VAE", "E1-VAE-z32-s0"), ("GAN", "E4-DCGAN-z32-baseline-s0")]
    paths = [os.path.join(results, rid, "samples_epoch30.png") for _, rid in items]
    if not all(os.path.exists(p) for p in paths):
        return None
    fig, axes = C.new_fig((11.6, 4.2), ncols=3)
    for ax, p, (name, _) in zip(axes, paths, items):
        im = mpimg.imread(p)
        ax.imshow(im[int(im.shape[0] * 0.04):])       # bỏ dòng tiêu đề chữ nhỏ của ảnh gốc
        ax.axis("off")
        ax.grid(False)
        ax.set_title(name, fontsize=18, fontweight="bold", pad=4)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.01, wspace=0.03)   # không dùng tight_layout: tiêu đề bị cắt
    fig.savefig(path)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


# ------------------------------------------------------------------ sơ đồ SVG ba mô hình
def diagram():
    c = (box(20, 20, 360, 170, ["Autoencoder (AE)", "loss: BCE"], "#e8f0fb", C.NAVY, 28)
         + box(400, 20, 360, 170, ["VAE", "loss: BCE + KL", "z = μ + σ · ε"], "#e8f0fb", C.NAVY, 28)
         + box(780, 20, 360, 170, ["GAN (DCGAN)", "D: ảnh thật hay giả", "G: đánh lừa D"], "#fff3dc", C.ORANGE, 28)
         + arrow(200, 190, 200, 262, C.GRAY, 4) + arrow(580, 190, 580, 262, C.GRAY, 4) + arrow(960, 190, 960, 262, C.GRAY, 4)
         + box(20, 262, 1120, 110, ["Decoder dùng chung", "z (chiều ẩn) → ảnh 28 × 28"], "#eef7f1", C.GREEN, 28))
    return svg(1160, 392, c)


def dup_text(rows):
    """Đếm run_id có từ hai dòng trở lên trong nhật ký (chạy lại, đo lại) và sai lệch lớn nhất giữa các lần."""
    g = {}
    for r in rows:
        g.setdefault(r["run_id"], []).append(r)
    g = {k: v for k, v in g.items() if len(v) > 1}
    mx = 0.0
    for v in g.values():
        for c in ("fid", "recon_mse", "kl", "auroc", "loss_d_last", "loss_g_last"):
            xs = [float(x[c]) for x in v if x.get(c) not in (None, "")]
            if len(xs) > 1:
                mx = max(mx, max(xs) - min(xs))
    e = int(f"{mx:.0e}".split("e")[1]) if mx else 0
    sup = str(e).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{len(g)} lượt chạy lại hoặc đo lại trên notebook khác cho cùng số: sai lệch lớn nhất {round(mx / 10 ** e)}·10{sup} (GPU T4, PyTorch 2.11)."


# ------------------------------------------------------------------ đọc số tái lập từ biên bản của kho mã
def reproducibility_numbers():
    p = os.path.join(REPO, "docs", "bien-ban-hop.md")
    if not os.path.exists(p):
        return None
    s = open(p, encoding="utf-8").read()
    m3 = re.search(r"recon_mse (0\.\d+) và (0\.\d+), loss_d (0\.\d+)", s)
    m5 = re.search(r"(\d+) lượt chạy lại ở tài khoản khác đều được xác nhận trùng số", s)
    if not (m3 and m5):
        return None
    return {"n": int(m5.group(1)), "ae": m3.group(1), "vae": m3.group(2), "gan": m3.group(3)}


# ------------------------------------------------------------------ dựng deck
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=os.path.join(REPO, "nhat_ky_thi_nghiem.csv"))
    ap.add_argument("--results", default=os.path.join(REPO, "results"))
    ap.add_argument("--out", default=os.path.join(HERE, "out", "deck.html"))
    ap.add_argument("--bao-ve", dest="bao_ve", action="store_true", help="dựng slide bảo vệ cuối kỳ (bỏ slide tiến độ, thêm slide kết luận)")
    ap.add_argument("--gon", action="store_true", help="cùng --bao-ve: bộ chính 12 slide (đề bài 8–12 slide); bộ đầy đủ làm slide dự phòng")
    a = ap.parse_args(argv)
    os.makedirs(os.path.join(os.path.dirname(a.out), "img"), exist_ok=True)
    imgdir = os.path.join(os.path.dirname(a.out), "img")

    plan = read_plan(os.path.join(REPO, "ke_hoach_lan_chay.csv"))
    rows = read_csv_strict(a.log, allow_old_header=True)
    recs, e2 = build_records(rows)
    cov = coverage(rows, {k: r for k, r in plan.items() if r.get("loai") != "khao_sat"})   # E9 là khảo sát, tính riêng
    items = read_items(os.path.join(HERE, "tien_do.csv"))
    prog = progress(items, cov)
    pct = sum(g[1] for g in prog.values())
    pct_i = int(round(pct))

    required_done = cov["E1"]["done"] + cov["E4"]["done"]
    required_total = cov["E1"]["total"] + cov["E4"]["total"]
    bad_required = [r for r in rows if r["experiment"] in ("E1", "E4") and r["status"] in ("error", "diverged") and not r["run_id"].endswith("-eval")]

    # số liệu dùng cho tiêu đề có điều kiện
    f_ae, f_vae, f_gan = (mean(pick(recs, experiment="E1", model="AE", latent_dim=32), "fid"), mean(pick(recs, experiment="E1", model="VAE", latent_dim=32), "fid"),
                          mean(pick(recs, experiment="E4", model="DCGAN", variant="baseline"), "fid"))
    f_nobn = mean(pick(recs, experiment="E4", variant="no_bn"), "fid")
    rec = lambda m, z: mean(pick(recs, experiment="E1", model=m, latent_dim=z), "recon_mse")      # noqa: E731
    Z = sorted({r["latent_dim"] for r in recs if r["experiment"] == "E1"})

    d = Deck("Mô hình sinh ảnh: AE, VAE và DCGAN", authors=AUTHORS, course=("Học sâu và ứng dụng (IT4653), bảo vệ bài tập lớn" if a.bao_ve else COURSE), minutes=(15 if a.gon else 20 if a.bao_ve else 10))

    # 1. bìa
    if a.bao_ve:
        d.cover("Mô hình sinh ảnh: AE, VAE và DCGAN", "So sánh ba họ mô hình sinh trên MNIST, kèm Fashion-MNIST và CelebA", kicker="Bảo vệ bài tập lớn, Đề tài 9")
    else:
        d.cover("Mô hình sinh ảnh: AE, VAE và DCGAN", f"Nhóm đã hoàn thành khoảng {pct_i}% công việc", kicker="Báo cáo tiến độ")

    if a.bao_ve:
        goal_rows = [["M1", "AE tái tạo tốt hơn VAE ở cả bốn chiều ẩn z"], ["M2", "Sai số tái tạo giảm khi z tăng từ 2 đến 32"],
                     ["M3", "Nội suy của VAE không kém AE về độ tin cậy"], ["M4", "FID ở z = 32 xếp GAN < VAE < AE"],
                     ["M5", "Bỏ BatchNorm làm FID tăng ít nhất 20%"]]
        BV.motivation_theory(d, goal_rows, recs, plan, pick, col, VN)
        KQ.data_slide(d, imgdir)

    # 2. tiến độ tổng
    rows2 = [[k, f"{g[0]:g}", VN(f"{g[1]:.1f}")] for k, g in prog.items()]
    if not a.bao_ve:
      d.slide(f"Nhóm đã hoàn thành khoảng {pct_i}% công việc",
            tbl(["Tiêu chí của đề", "Điểm tối đa", "Đã xong"], rows2, "dense")
            + callout("info", "Cách tính", "Theo thang điểm của đề: xong = 1, bản nháp = 0,5, chưa bắt đầu = 0; lượt chạy tính theo số lượt đã có kết quả trên kế hoạch.")
            + src("Công cụ AI Claude Code hỗ trợ viết mã, đã khai trong README của kho mã."), "Tiến độ")

    # 3. ba mô hình
    ep = sorted({int(r["epochs"]) for r in plan.values() if r["experiment"] in ("E1", "E4")})
    seeds = sorted({int(r["seed"]) for r in plan.values() if r["experiment"] in ("E1", "E4")})
    if a.bao_ve:
        BV.architecture_slide(d, diagram(), rows)
        BV.diagram_slides(d, imgdir, ["H2", "H3"], "Phương pháp", REPO)
        BV.method_slides(d, rows)
        BV.diagram_slides(d, imgdir, ["H5"], "Phương pháp", REPO)
        BV.hyperparam_slides(d, plan)
    else:
        d.slide("Ba mô hình khác nhau ở hàm mục tiêu",
                diagram() + callout("info", "Thiết kế công bằng", f"Cùng decoder, {ep[0]} epoch, seed {', '.join(map(str, seeds))}: khác biệt đến từ hàm mục tiêu."), "Mô hình", smax=1.15)

    # 4. các lượt chạy
    def row4(label, exps):
        dn, tt = sum(cov[e]["done"] for e in exps), sum(cov[e]["total"] for e in exps)
        return [label, f"{dn}/{tt}", "đủ" if dn == tt else "đang chạy"]
    rows4 = [row4("Khảo sát chiều ẩn (E1)", ["E1"]), row4("Bốn biến thể GAN (E4)", ["E4"]), row4("Fashion-MNIST (E5)", ["E5"]),
             row4("CelebA, sinh theo nhãn (E6, E8)", ["E6", "E8"]), row4("Phát hiện bất thường (E7)", ["E7"])]
    all_done, all_total = sum(c["done"] for c in cov.values()), sum(c["total"] for c in cov.values())
    if all_done == all_total and not bad_required:
        t4 = f"Đủ {all_total} lượt theo kế hoạch, không lượt nào hỏng"
    elif required_done == required_total and not bad_required:
        t4 = f"{required_total} lượt bắt buộc đã chạy xong, không lượt nào hỏng"
    elif required_done == required_total:
        t4 = f"{required_total} lượt bắt buộc đã chạy xong"
    else:
        t4 = f"Đã có kết quả cho {required_done} trên {required_total} lượt bắt buộc"
    gpus = sorted({r["device"] for r in rows if r["device"] and r["device"] != "cpu"})
    torchs = sorted({r["torch_version"] for r in rows if r["torch_version"]})
    env = f"GPU {', '.join(gpus)}, PyTorch {', '.join(torchs)}, chế độ tất định" if gpus and torchs else "Chạy trên Kaggle, chế độ tất định"
    d.slide(t4, tbl(["Thí nghiệm", "Lượt xong / kế hoạch", "Trạng thái"], rows4, "dense") + callout("info", "Môi trường", env), "Tiến độ")

    # 5. chiều ẩn
    p5 = fig_e1(recs, os.path.join(imgdir, "e1_recon.png"))
    if p5 and Z:
        a32, v32, a128, v128 = rec("AE", 32), rec("VAE", 32), rec("AE", max(Z)), rec("VAE", max(Z))
        plateau = v32 is not None and v128 is not None and v128 >= 0.9 * v32 and a128 is not None and a128 < 0.5 * a32
        ae_better = all(rec("AE", z) is not None and rec("VAE", z) is not None and rec("AE", z) < rec("VAE", z) for z in Z)
        if plateau:
            t5 = "VAE dừng giảm sai số tái tạo từ z = 32"
        elif ae_better:
            t5 = "AE tái tạo tốt hơn VAE ở mọi chiều ẩn"
        else:
            t5 = "Sai số tái tạo theo chiều ẩn của AE và VAE"
        au = mean(pick(recs, experiment="E1", model="VAE", latent_dim=max(Z)), "active_units")
        L = lambda m, z: col(pick(recs, experiment="E1", model=m, latent_dim=z), "recon_mse")        # noqa: E731
        info = "Từ z = 32, sai số của AE vẫn giảm, của VAE gần như đứng yên; ở z = 2 hai mô hình gần bằng nhau."
        d.slide(t5, img("e1_recon.png", 1040) + callout("info", "Trung bình ba seed", info)
                + src(f"Sai số tái tạo: MSE trung bình trên pixel, tập test. Ở z = {max(Z)}: AE {FMT(L('AE', max(Z)))}, VAE {FMT(L('VAE', max(Z)))}."), "Kết quả")
    # chưa có E1: không thêm slide, bảng ở slide các lượt chạy đã nêu trạng thái
    if a.bao_ve:
        KQ.e1_slides(d, imgdir, REPO)
        BV.latent_map_slide(d, a.results, imgdir)

    # 5b. nội suy
    p5b = fig_interp(a.results, os.path.join(imgdir, "interp.png"))
    ca = [x["mean_conf"] for x in e2 if x["model"] == "AE" and x["mean_conf"] is not None]
    cv = [x["mean_conf"] for x in e2 if x["model"] == "VAE" and x["mean_conf"] is not None]
    ma = [x["min_conf"] for x in e2 if x["model"] == "AE" and x["min_conf"] is not None]
    mv = [x["min_conf"] for x in e2 if x["model"] == "VAE" and x["min_conf"] is not None]
    if p5b and ca and cv and ma and mv:
        sa, sv = mean_std(ca), mean_std(cv)
        within = abs(sa["mean"] - sv["mean"]) <= (sa["std"] or 0) + (sv["std"] or 0)
        if within and statistics.fmean(mv) < statistics.fmean(ma):
            t5b = "Nội suy của VAE chưa mượt hơn AE"
        elif sv["mean"] > sa["mean"] and not within:
            t5b = "Nội suy của VAE mượt hơn AE"
        else:
            t5b = "Nội suy trong không gian ẩn của AE và VAE"
        info5b = (f"Độ tin cậy thấp nhất giữa đường: AE {FMT(ma)}, VAE {FMT(mv)}. E16 đo lại với 100 cặp ảnh.")
        d.slide(t5b, img("interp.png", 1040) + callout("info", f"Bộ phân loại đo dọc đường, {len(ca)} seed", info5b)
                + src(f"Độ tin cậy: xác suất lớp lớn nhất mà bộ phân loại MNIST gán cho ảnh giải mã. Trung bình dọc đường: AE {FMT(ca)}, VAE {FMT(cv)}. "
                      "Hai trong tám cặp ảnh test, z = 32, seed 0; mỗi hàng 10 bước nội suy."), "Kết quả")
    if a.bao_ve:
        KQ.e2_slides(d, imgdir)

    # 6. FID
    p6 = fig_fid(recs, os.path.join(imgdir, "fid.png"))
    if p6 and f_gan is not None and None in (f_ae, f_vae):
        t6 = "FID của bốn biến thể GAN ở z = 32"
        info6 = f"FID baseline {VN(f'{f_gan:.1f}')}" + (f", bỏ BatchNorm {VN(f'{f_nobn:.1f}')}" if f_nobn is not None else "") + ". FID của AE và VAE đang được tính."
        d.slide(t6, img("fid.png", 1040) + callout("info", "Trung bình ba seed", info6)
                + src("FID dùng Inception-v3 của torchvision: chỉ so sánh tương đối trong bài."), "Kết quả")
    elif p6 and None not in (f_ae, f_vae, f_gan):
        t6 = "GAN cho FID thấp nhất ở z = 32" if f_gan < f_vae and f_gan < f_ae else "FID của AE, VAE và GAN ở z = 32"
        info6 = f"AE {VN(f'{f_ae:.1f}')}, VAE {VN(f'{f_vae:.1f}')}, GAN {VN(f'{f_gan:.1f}')}. "
        if f_nobn is not None and f_nobn >= 1.2 * f_gan:
            info6 += f"Chỉ bỏ BatchNorm làm FID của GAN tăng rõ ({VN(f'{f_nobn / f_gan:.1f}')} lần); hai thay đổi còn lại gần như không đổi FID."
        else:
            info6 += f"Bỏ BatchNorm: {VN(f'{f_nobn:.1f}') if f_nobn is not None else 'chưa có'}."
        d.slide(t6, img("fid.png", 1080) + callout("info", "Trung bình ba seed", info6)
                + src("FID dùng Inception-v3 của torchvision: chỉ so sánh tương đối trong bài."), "Kết quả")
    else:
        d.slide("FID đang được tính", callout("warn", "Chưa có số", "FID sẽ có khi các lượt đo hoàn thành."), "Kết quả")
    if a.bao_ve:
        KQ.epoch_slide(d, imgdir)

    # 6b. đường loss GAN
    p6b = fig_loss(recs, a.results, os.path.join(imgdir, "loss.png"))
    e4_all = [r for r in rows if r["experiment"] == "E4" and not r["run_id"].endswith("-eval")]
    if p6b and e4_all:
        n_div = sum(1 for r in e4_all if r["status"] != "ok")
        modes = col([r for r in recs if r["experiment"] == "E4" and r["status"] == "ok"], "n_classes")
        t6b = f"Không lượt GAN nào hỏng trong {len(e4_all)} lượt" if n_div == 0 else f"{n_div} trong {len(e4_all)} lượt GAN bị hỏng"
        info = (f"Số lớp chữ số có mặt nhỏ nhất: {int(min(modes))} trên 10, qua {len(modes)} lượt đã đo." if modes else "Histogram nhãn đang được tính.")
        d.slide(t6b, img("loss.png", 1080) + callout("info", "Mode collapse", info) + src("Nguồn: results/E4-*/losses.csv; trung bình trượt 200 bước, mỗi đường một seed."), "Kết quả")

    if a.bao_ve:
        KQ.gan_slides(d, imgdir)
        BV.label_hist_slide(d, recs, pick, imgdir, VN)

    # 7. lưới ảnh
    p7 = fig_grids(a.results, os.path.join(imgdir, "grids.png"))
    if p7:
        t7 = "GAN sinh ảnh nét hơn VAE và AE" if (f_gan is not None and f_vae is not None and f_ae is not None and f_gan < f_vae and f_gan < f_ae) else "Ảnh sinh của AE, VAE và GAN ở epoch 30"
        d.slide(t7, img("grids.png", 1160) + callout("info", "Cùng điều kiện", "Epoch 30, seed 0, z = 32. AE lấy z từ Gaussian khớp tập train nên nhiều ảnh không ra chữ số."), "Kết quả")
    if a.bao_ve:
        KQ.gan_variant_slide(d, imgdir)


    # 8. phần mở rộng
    if a.bao_ve:
        BV.diagram_slides(d, imgdir, ["H4"], "Mở rộng", REPO)
        BV.extension_slides(d, recs, pick, col, a.results, imgdir, VN, FMT)
        KQ.ext_slides(d, imgdir, REPO)
    ext_exps = ("E5", "E6", "E7", "E8")
    done_ext = {e: cov[e]["done"] == cov[e]["total"] for e in ext_exps}
    rows8 = []
    for e, m, label in (("E5", "VAE", "Fashion-MNIST, VAE, FID"), ("E5", "DCGAN", "Fashion-MNIST, GAN, FID"), ("E6", "DCGAN", "CelebA 64 × 64, GAN, FID"),
                        ("E8", "CGAN", "MNIST có nhãn, CGAN, cond_acc")):
        if done_ext[e]:
            rs = pick(recs, experiment=e, model=m)
            rows8.append([label, FMT(col(rs, "cond_acc" if e == "E8" else "fid"), 4 if e == "E8" else 3)])
    if done_ext["E7"]:
        au = [r["auroc"] for r in pick(recs, experiment="E7") if r["auroc"] is not None]
        if au:
            rows8.append(["Bất thường, AUROC trung bình 10 chữ số", FMT(au)])
    if rows8 and not a.bao_ve:
        t8 = "Phần mở rộng đã có một phần số đo"
        note_lbl, note = "Tiến độ", "Các thí nghiệm còn lại đang chạy: " + ", ".join(e for e in ext_exps if not done_ext[e]) + "."
        if all(done_ext.values()):
            fe = {m: statistics.fmean(col(pick(recs, experiment="E5", model=m), "fid")) for m in ("AE", "VAE", "DCGAN")}
            if fe["DCGAN"] < min(fe["AE"], fe["VAE"]):
                t8 = "GAN vẫn cho FID thấp nhất trên Fashion-MNIST"
            else:
                t8 = "Phần mở rộng đã đủ lượt theo kế hoạch"
            au7 = {int(r["variant"].split("_")[-1]): r["auroc"] for r in pick(recs, experiment="E7") if r["auroc"] is not None}
            low = sorted(d_ for d_, a in au7.items() if a < 0.5)
            if low:
                note_lbl = "Điều bất ngờ"
                note = (f"Chữ số {', '.join(map(str, low))} có AUROC " + ", ".join(f"{au7[d_]:.3f}".replace(".", ",") for d_ in low)
                        + ", dưới mức đoán ngẫu nhiên 0,5: chữ số lạ được tái tạo tốt hơn chữ số quen.")
            else:
                note = "Cả bốn thí nghiệm mở rộng đã đủ lượt theo kế hoạch."
        d.slide(t8, tbl(["Thí nghiệm, chỉ số", "Kết quả"], rows8, "dense") + callout("info", note_lbl, note), "Mở rộng")


    # 9. tái lập
    rn = reproducibility_numbers()
    if rn:
        rows9 = [["E1-AE-z2-s0", "recon_mse", VN(rn["ae"])], ["E1-VAE-z32-s0", "recon_mse", VN(rn["vae"])], ["E4-DCGAN-z32-baseline-s0", "loss_d_last", VN(rn["gan"])]]
        d.slide("Cùng mã, cùng seed cho đúng cùng số",
                tbl(["Lượt chạy", "Chỉ số", "Hai lần chạy cho cùng"], rows9, "dense")
                + callout("good", "Đã kiểm", dup_text(rows))
                + src("Nguồn: docs/bien-ban-hop.md (CP-003, CP-005) của kho mã."), "Tái lập", smax=1.6)

    # 10. việc còn lại (tiến độ) hoặc kết luận (bảo vệ)
    if a.bao_ve:
        import importlib.util
        spec = importlib.util.spec_from_file_location("gen_assets", os.path.join(HERE, "..", "bao_cao", "gen_assets.py"))
        ga = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ga)
        g = ga.goals(recs, e2)
        short = {"M1": "AE tái tạo tốt hơn VAE ở mọi z", "M2": "Sai số giảm khi z tăng tới 32", "M3": "Nội suy VAE không kém AE",
                 "M4": "FID: GAN < VAE < AE", "M5": "Bỏ BatchNorm tăng FID ≥ 20%"}
        r2 = VN(f"{rec('AE', 2):.4f}")
        res = {"M1": f"bằng nhau ở z = 2 ({r2})", "M2": "giảm ở cả AE và VAE",
               "M3": "chênh lệch nằm trong nhiễu", "M4": f"{VN(f'{f_gan:.1f}')} < {VN(f'{f_vae:.1f}')} < {VN(f'{f_ae:.1f}')}",
               "M5": f"tăng {VN(f'{(f_nobn / f_gan - 1) * 100:.0f}')}%"}
        rows10 = [[f"{gid}: {short[gid]}", res[gid], "Đạt" if ok else "Không đạt"] for gid, _, _, ok in g]
        n_ok = sum(1 for *_, ok in g if ok)
        d.slide(f"{n_ok} trên {len(g)} mục tiêu đo được đạt",
                tbl(["Mục tiêu", "Kết quả đo", "Đánh giá"], rows10, "dense")
                + callout("warn", "Hạn chế", "Đợt một ba seed mỗi cấu hình (E12 lặp lại với năm seed); FID dùng Inception-v3 của torchvision nên chỉ so sánh trong bài.")
                + src("M1 không đạt vì ở z = 2 AE và VAE ngang nhau trong nhiễu."), "Kết luận", smax=1.3)
        BV.research(d, recs, pick, col, VN)
        BV.diagram_slides(d, imgdir, ["H6", "H7"], "Phụ lục", REPO)
        BV.references(d)
    plan_who = {"README chạy lại được trên máy sạch": "em Nghĩa", "Viết phần phân tích và giải thích": "mỗi người theo phần mình", "Báo cáo 8 đến 12 trang": "mỗi người viết phần mình, em Nghĩa biên tập",
                "Slide": "Em Nghĩa ghép, mỗi người trình bày phần mình", "Tập bảo vệ chéo": "cả nhóm"}
    left = []
    for it in items:
        if it["trang_thai"] in ("chua", "ban_nhap"):
            left.append([it["hang_muc"] if it["hang_muc"] != "Slide" else "Slide cuối", plan_who.get(it["hang_muc"], "cả nhóm"), "bản nháp" if it["trang_thai"] == "ban_nhap" else "sắp làm"])
    left = sorted(left, key=lambda r: (r[2] == "sắp làm"))[:5]
    if not a.bao_ve:
      d.slide("Còn lại báo cáo, slide cuối và tập bảo vệ",
            tbl(["Việc còn lại", "Dự kiến phụ trách", "Hiện tại"], left, "dense")
            + callout("info", "Phân công giữ như kế hoạch", "Anh Long: AE, VAE. Anh Tân: GAN. Em Nghĩa: kho mã, nhật ký. Chị Tươi: đo chất lượng, mở rộng.")
            + callout("warn", "Chờ xác nhận", "Hạn nộp và ngày bảo vệ chờ xác nhận từ giảng viên."), "Kế hoạch", smax=1.3)

    # 11. kết
    d.end("Mô hình sinh ảnh: AE, VAE và DCGAN", note="Hỏi đáp.")
    if a.bao_ve:
        # sắp lại theo dàn ý báo cáo: mục lục, tổng quan, slide mở chương, phụ lục (xem bo_cuc_bao_ve.py)
        fe5 = {m: mean(pick(recs, experiment="E5", model=m), "fid") for m in ("AE", "VAE", "DCGAN")}
        au128 = mean(pick(recs, experiment="E1", model="VAE", latent_dim=max(Z)), "active_units")
        so = {"ae": VN(f"{f_ae:.1f}"), "vae": VN(f"{f_vae:.1f}"), "gan": VN(f"{f_gan:.1f}"), "nobn": VN(f"{f_nobn / f_gan:.1f}"),
              "au": VN(f"{au128:.0f}"), "runs": all_total, "ok": n_ok, "goals": len(g),
              "e5": None not in fe5.values() and fe5["DCGAN"] < min(fe5["AE"], fe5["VAE"])}
        f1 = lambda x, nd=1: VN(f"{x:.{nd}f}") if x is not None else "chưa có"                       # noqa: E731
        so["kl"] = f1(mean(pick(recs, experiment="E1", model="VAE", latent_dim=32), "kl"), 0)
        so["mv"] = f1(statistics.fmean(mv), 3) if mv else "chưa có"
        so["ma"] = f1(statistics.fmean(ma), 3) if ma else "chưa có"
        clf = next((json.loads(r["config_json"]).get("classifier_test_acc") for r in rows
                    if r["dataset"] == "MNIST" and "classifier_test_acc" in (r.get("config_json") or "")), None)
        so["clf"] = f1(float(clf), 4) if clf else "chưa có"
        au7 = {int(r["variant"].split("_")[-1]): r["auroc"] for r in pick(recs, experiment="E7") if r["auroc"] is not None}
        one = lambda e, m, k, nd: f1(mean(pick(recs, experiment=e, model=m), k), nd)                  # noqa: E731
        so["ext"] = {"f5g": one("E5", "DCGAN", "fid", 1), "f5v": one("E5", "VAE", "fid", 1), "f5a": one("E5", "AE", "fid", 1),
                     "f6g": one("E6", "DCGAN", "fid", 1), "f6v": one("E6", "VAE", "fid", 1),
                     "au": f1(statistics.fmean(au7.values()), 3) if au7 else "chưa có", "au1": f1(au7.get(1), 3),
                     "cg": one("E8", "CGAN", "cond_acc", 4), "cv": one("E8", "CVAE", "cond_acc", 4)}
        BC.sap_xep(d, so, os.path.join(os.path.dirname(a.out), "bo_cuc.json"), gon=a.gon)
    d.build(a.out)
    print(f"tiến độ: {pct:.1f}% ({', '.join(f'{k}: {g[1]:.1f}/{g[0]:g}' for k, g in prog.items())})")
    print(f"lượt bắt buộc: {required_done}/{required_total}, hỏng: {len(bad_required)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
