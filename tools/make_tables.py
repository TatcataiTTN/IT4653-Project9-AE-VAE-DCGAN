"""Sinh bảng (trung bình ± độ lệch chuẩn) và hình TRỰC TIẾP từ `nhat_ky_thi_nghiem.csv` (vai C, việc C4: không gõ số tay).

    python -m tools.make_tables                                # đọc nhat_ky_thi_nghiem.csv, ghi vào results/tong_hop/
    python -m tools.make_tables --log <file> --out <thư mục>   # đọc nhật ký khác (ví dụ log kiểm chứng), ghi chỗ khác

Đầu ra trong thư mục `--out`: `tong_hop.md` (mọi bảng, kèm nguồn và cảnh báo), mỗi bảng một file `.csv`, các hình `.png`.
Chạy lại cùng nhật ký cho đúng cùng bảng (không có mốc thời gian trong nội dung), nên "xóa hình rồi chạy lại ra đúng hình" kiểm được.

Quy ước:
  * Mỗi run_id lấy DÒNG CUỐI trong nhật ký (nhật ký chỉ được thêm dòng). Chỉ lượt `ok` vào trung bình; lượt `diverged`
    (GAN hỏng) được đếm riêng ở bảng E4 và không bị loại lặng lẽ.
  * Độ lệch chuẩn là độ lệch chuẩn mẫu (chia n-1) trên các seed; chỉ có 1 seed thì không có độ lệch chuẩn và ghi "(n=1)".
  * Một lượt huấn luyện được ghép với dòng đo `<run_id>-eval` của nó (FID, FD-MNIST, histogram nhãn) thành một bản ghi.
  * Bảng E3 = AE z=32 và VAE z=32 (từ E1) cùng GAN baseline (từ E4), cùng số ảnh và cùng nhiễu lấy mẫu.
  * Đầu `tong_hop.md` ghi tiến độ so với kế hoạch và cảnh báo nếu chưa đủ 3 seed: bảng làm từ log chưa đủ KHÔNG phải kết quả cuối.
  * Hình loss GAN đọc `<results>/<run_id>/losses.csv` nếu có (file này nằm ở `results/`, không nằm trong nhật ký).
"""
import argparse
import re
import csv
import math
import os
import statistics
import sys
from collections import Counter, OrderedDict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.run_log import LOG_PATH                                                    # noqa: E402
from tools.merge_logs import PLAN_PATH, _config, coverage, read_csv_strict, read_plan   # noqa: E402

MODEL_ORDER = ["AE", "VAE", "CVAE", "DCGAN", "CGAN"]
VARIANT_ORDER = ["baseline", "no_bn", "lr_d_1e-3", "label_smooth_0.9"]
EVAL_KEYS = ("n_classes", "entropy_bits", "mean_conf", "cond_acc", "hist", "fid_val", "fid_clf_val")
VAL_KEYS = ("val_mse", "val_neg_elbo")
FULL_SEEDS = 3


# ------------------------------------------------------------------ đọc nhật ký thành bản ghi
def _f(s):
    if s in ("", None):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def build_records(rows: list):
    """Trả về (bản ghi huấn luyện đã ghép dòng -eval, danh sách dòng E2). Mỗi run_id lấy dòng cuối."""
    last = OrderedDict()
    for r in rows:
        last[r["run_id"]] = r
    recs, e2 = [], []
    for rid, r in last.items():
        if rid.endswith("-eval") or re.search(r"-fidn\d+$", rid):
            continue
        cfg = _config(r)
        if r["experiment"] == "E2":
            if r["status"] == "ok":
                e2.append({"model": r["model"], "seed": int(r["seed"]), **{k: cfg.get(k) for k in ("mean_conf", "min_conf", "step_cv")}})
            continue
        rec = {"run_id": rid, "experiment": r["experiment"], "model": r["model"], "dataset": r["dataset"], "seed": int(r["seed"]),
               "latent_dim": int(r["latent_dim"]), "variant": cfg.get("variant", ""), "status": r["status"]}
        for c in ("recon_mse", "bce", "kl", "active_units", "auroc", "loss_g_last", "loss_d_last", "train_time_s"):
            rec[c] = _f(r[c])
        for k in VAL_KEYS:
            rec[k] = cfg.get(k)
        ev = last.get(rid + "-eval")
        rec["fid"] = rec["fid_clf"] = None
        for k in EVAL_KEYS:
            rec[k] = None
        if ev is not None and ev["status"] == "ok":
            ecfg = _config(ev)
            rec["fid"], rec["fid_clf"] = _f(ev["fid"]), _f(ev["fid_clf"])
            for k in EVAL_KEYS:
                rec[k] = ecfg.get(k)
        recs.append(rec)
    return recs, e2


# ------------------------------------------------------------------ thống kê và định dạng
def mean_std(values):
    v = [x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not v:
        return None
    return {"n": len(v), "mean": statistics.fmean(v), "std": statistics.stdev(v) if len(v) > 1 else None}


def fmt(ms, sig: int = 3) -> str:
    """'trung bình ± độ lệch chuẩn' với `sig` chữ số có nghĩa của trung bình; độ lệch chuẩn cùng số chữ số thập phân."""
    if ms is None:
        return "—"
    m, s = ms["mean"], ms["std"]
    dec = sig - 1 if m == 0 else max(0, min(8, sig - 1 - math.floor(math.log10(abs(m)))))
    out = f"{m:.{dec}f}"
    if s is None:
        return out + " (n=1)"
    sdec = dec if s == 0 or round(s, dec) != 0 else min(10, -math.floor(math.log10(s)))   # SD quá nhỏ: hiện một chữ số có nghĩa, không hiện ± 0
    return out + f" ± {s:.{sdec}f}"


def _order(value, order):
    return (order.index(value), "") if value in order else (len(order), str(value))


def table(title: str, name: str, group_cols: list, recs: list, metrics: list, key_order=None, note: str = "", full_seeds: int = FULL_SEEDS):
    """metrics: [(nhãn, trường, cách gộp)] với cách gộp 'ms' (trung bình ± độ lệch chuẩn), 'min' hoặc 'sum'."""
    groups = OrderedDict()
    for r in recs:
        groups.setdefault(tuple(r[c] for c in group_cols), []).append(r)
    keys = sorted(groups, key=key_order or (lambda k: tuple(str(x) for x in k)))
    header = [lbl for lbl, _ in group_cols_labels(group_cols)] + ["n seed", "đạt"] + [m[0] for m in metrics]
    out, raw = [], []
    for k in keys:
        g = groups[k]
        ok = [r for r in g if r["status"] == "ok"]
        row = [str(x) for x in k] + [str(len({r["seed"] for r in g})), f"{len(ok)}/{len(g)}"]
        rawrow = dict(zip(group_cols, k), n_seed=len({r["seed"] for r in g}), n_ok=len(ok), n_chay=len(g))
        for lbl, col, how in metrics:
            vals = [r[col] for r in ok]
            if how == "ms":
                ms = mean_std(vals)
                row.append(fmt(ms))
                rawrow[col + "_mean"], rawrow[col + "_std"] = (ms["mean"], ms["std"]) if ms else (None, None)
            else:
                v = [x for x in vals if x is not None]
                res = (min(v) if how == "min" else sum(v)) if v else None
                row.append("—" if res is None else f"{res:g}")
                rawrow[f"{col}_{how}"] = res
        out.append(row)
        raw.append(rawrow)
    return {"title": title, "name": name, "header": header, "rows": out, "raw": raw, "note": note,
            "short": [k for k in keys if len({r["seed"] for r in groups[k]}) < full_seeds], "full_seeds": full_seeds}


def group_cols_labels(cols):
    names = {"model": "Mô hình", "latent_dim": "z", "variant": "Biến thể", "dataset": "Dữ liệu"}
    return [(names.get(c, c), c) for c in cols]


# ------------------------------------------------------------------ các bảng
def make_tables(recs: list, e2: list) -> list:
    t = []
    e1 = [r for r in recs if r["experiment"] == "E1"]
    if e1:
        t.append(table("E1: sai số tái tạo theo chiều ẩn z (tập test)", "E1_tai_tao", ["model", "latent_dim"], e1,
                       [("recon_mse (MSE/pixel)", "recon_mse", "ms"), ("BCE/ảnh", "bce", "ms"), ("KL/ảnh (VAE)", "kl", "ms"),
                        ("chiều hoạt động", "active_units", "ms")],
                       key_order=lambda k: (_order(k[0], MODEL_ORDER), k[1]),
                       note="recon_mse đo khi giải mã từ z = mu nên so sánh được giữa AE và VAE. Chiều hoạt động: số chiều có Var_x[mu_j] > 0,01."))
    if e2:
        rows = [{"model": r["model"], "seed": r["seed"], "status": "ok", **{k: r[k] for k in ("mean_conf", "min_conf", "step_cv")}} for r in e2]
        t.append(table("E2: độ tin cậy của bộ phân loại dọc đường nội suy (z=32)", "E2_noi_suy", ["model"], rows,
                       [("độ tin cậy trung bình", "mean_conf", "ms"), ("độ tin cậy thấp nhất", "min_conf", "ms"),
                        ("step_cv (độ đều của bước)", "step_cv", "ms")], key_order=lambda k: _order(k[0], MODEL_ORDER),
                       note="Độ tin cậy cao và đều dọc đường nội suy nghĩa là ảnh trung gian vẫn giống một chữ số. step_cv nhỏ nghĩa là các bước đều nhau."))
    e3 = [r for r in recs if (r["experiment"] == "E1" and r["latent_dim"] == 32) or (r["experiment"] == "E4" and r["variant"] == "baseline")]
    if any(r["fid"] is not None for r in e3):
        t.append(table("E3: FID và FD-MNIST của AE, VAE, GAN ở z=32 (10 000 ảnh sinh so với tập test)", "E3_fid", ["model"], e3,
                       [("FID", "fid", "ms"), ("FD-MNIST", "fid_clf", "ms"), ("số lớp có mặt (nhỏ nhất)", "n_classes", "min"),
                        ("entropy nhãn (bit, tối đa 3,32)", "entropy_bits", "ms")], key_order=lambda k: _order(k[0], MODEL_ORDER),
                       note="FID dùng Inception-v3 của torchvision, không phải bản TensorFlow của FID gốc: chỉ so sánh tương đối trong bài. "
                            "FD-MNIST là chỉ số riêng của nhóm (cùng công thức, đặc trưng của bộ phân loại MNIST tự huấn luyện). Nhỏ hơn là tốt hơn."))
    e4 = [r for r in recs if r["experiment"] == "E4"]
    if e4:
        t.append(table("E4: bốn biến thể DCGAN (z=32)", "E4_gan", ["variant"], e4,
                       [("FID", "fid", "ms"), ("FD-MNIST", "fid_clf", "ms"), ("số lớp có mặt (nhỏ nhất)", "n_classes", "min"),
                        ("entropy nhãn (bit)", "entropy_bits", "ms"), ("loss D cuối", "loss_d_last", "ms"), ("loss G cuối", "loss_g_last", "ms")],
                       key_order=lambda k: _order(k[0], VARIANT_ORDER),
                       note="Cột 'đạt' = số lượt hoàn thành trên tổng số lượt chạy của biến thể; lượt GAN hỏng (diverged) được đếm ở đây, không bị loại lặng lẽ. "
                            "Ngưỡng 'GAN hỏng' do nhóm chốt; bảng chỉ ghi số đo."))
    e5 = [r for r in recs if r["experiment"] == "E5"]
    if e5:
        t.append(table("E5: Fashion-MNIST (z=32)", "E5_fashion", ["model"], e5,
                       [("recon_mse", "recon_mse", "ms"), ("FID", "fid", "ms"), ("FD-phân loại", "fid_clf", "ms"),
                        ("số lớp có mặt (nhỏ nhất)", "n_classes", "min"), ("entropy nhãn (bit)", "entropy_bits", "ms")],
                       key_order=lambda k: _order(k[0], MODEL_ORDER),
                       note="Hai thước đo (FID và FD-phân loại) có thể xếp mô hình ngược nhau; báo cáo cả hai."))
    e6 = [r for r in recs if r["experiment"] == "E6"]
    if e6:
        t.append(table("E6: CelebA 64×64 (chỉ FID; không có nhãn lớp)", "E6_celeba", ["model"], e6,
                       [("recon_mse", "recon_mse", "ms"), ("FID", "fid", "ms")], key_order=lambda k: _order(k[0], MODEL_ORDER), full_seeds=1,
                       note="BCE trên ảnh màu liên tục chỉ là hàm mất mát tái tạo gần đúng. Ảnh CelebA không được đưa vào repo (giấy phép)."))
    e7 = [r for r in recs if r["experiment"] == "E7"]
    if e7:
        tb = table("E7: phát hiện bất thường bằng sai số tái tạo, theo chữ số bị loại (AE z=32)", "E7_bat_thuong", ["variant"], e7,
                   [("AUROC", "auroc", "ms")], key_order=lambda k: int(k[0].split("_")[-1]) if k[0].split("_")[-1].isdigit() else 99, full_seeds=1,
                   note="AUROC dưới 0,5 nghĩa là chữ số 'bất thường' được tái tạo TỐT hơn chữ số bình thường (đã gặp ở chữ số 1). "
                        "Dòng cuối là trung bình và độ lệch chuẩn GIỮA CÁC CHỮ SỐ (không phải giữa các seed).")
        ms = mean_std([r["auroc"] for r in e7 if r["status"] == "ok"])
        if ms:
            tb["rows"].append(["trung bình các chữ số", "", f"{ms['n']}/{len(e7)}", fmt(ms)])
            tb["raw"].append({"variant": "trung_binh_cac_chu_so", "auroc_mean": ms["mean"], "auroc_std": ms["std"], "n_chu_so": ms["n"]})
        t.append(tb)
    e8 = [r for r in recs if r["experiment"] == "E8"]
    if e8:
        t.append(table("E8: mô hình có điều kiện nhãn (z=32, nhãn cân bằng)", "E8_dieu_kien", ["model"], e8,
                       [("recon_mse", "recon_mse", "ms"), ("FID", "fid", "ms"), ("FD-MNIST", "fid_clf", "ms"), ("cond_acc", "cond_acc", "ms")],
                       key_order=lambda k: _order(k[0], MODEL_ORDER), full_seeds=1,
                       note="cond_acc = tỉ lệ ảnh sinh theo nhãn y mà bộ phân loại gán đúng y; không bị chặn cứng bởi độ chính xác test của bộ phân loại: ảnh sinh có thể rõ nét, điển hình hơn ảnh test; chỉ số chỉ cho biết bộ phân loại đồng ý với nhãn, không bảo đảm ảnh đúng."))
    t += e9_tables(recs)
    return t


def fidn_records(rows: list) -> list:
    """Dòng `<run_id>-fidn<n>` của lệnh `runner fidn` (E9): FID của một checkpoint theo số ảnh sinh n."""
    last = OrderedDict((r["run_id"], r) for r in rows)
    out = []
    for rid, r in last.items():
        m = re.search(r"^(.+)-fidn(\d+)$", rid)
        if m and r["status"] == "ok":
            out.append({"source": m.group(1), "n": int(m.group(2)), "fid": _f(r["fid"]), "fid_clf": _f(r["fid_clf"])})
    return out


def e9_tables(recs: list) -> list:
    """Khảo sát siêu tham số (E9). Cấu hình gốc lấy từ E1 (AE, VAE z=32) và E4 baseline (GAN) để so cùng bảng.
    Cột chọn cấu hình là chỉ số trên tập KIỂM ĐỊNH (val_mse, val_neg_elbo, fid_val); số trên tập test chỉ để báo cáo."""
    out = []
    e9 = [r for r in recs if r["experiment"] == "E9"]
    if not e9:
        return out
    def base(model):
        if model == "DCGAN":
            return [dict(r, variant="(gốc) baseline") for r in recs if r["experiment"] == "E4" and r["variant"] == "baseline"]
        return [dict(r, variant="(gốc) Adam 1e-3, batch 128, beta 1") for r in recs if r["experiment"] == "E1" and r["model"] == model and r["latent_dim"] == 32]
    order = lambda k: (0 if str(k[0]).startswith("(gốc)") else 1, str(k[0]))                                       # noqa: E731
    for model, title, metrics in (
            ("VAE", "E9: khảo sát siêu tham số của VAE (z=32). Chọn theo val_neg_elbo (−ELBO trên tập kiểm định, beta = 1)",
             [("val_neg_elbo (chọn)", "val_neg_elbo", "ms"), ("val_mse", "val_mse", "ms"), ("recon_mse test", "recon_mse", "ms"),
              ("KL", "kl", "ms"), ("chiều hoạt động", "active_units", "ms"), ("FID val", "fid_val", "ms")]),
            ("AE", "E9: khảo sát tốc độ học của AE (z=32). Chọn theo val_mse",
             [("val_mse (chọn)", "val_mse", "ms"), ("recon_mse test", "recon_mse", "ms")]),
            ("DCGAN", "E9: khảo sát siêu tham số của GAN (z=32 trừ dòng z_100). Chọn theo FID trên tập kiểm định",
             [("FID val (chọn)", "fid_val", "ms"), ("FID test", "fid", "ms"), ("FD-MNIST", "fid_clf", "ms"), ("số lớp", "n_classes", "min"),
              ("loss D cuối", "loss_d_last", "ms")])):
        rows = [r for r in e9 if r["model"] == model and not str(r["variant"]).startswith("heldout")]
        if rows:
            out.append(table(title, f"E9_{model}", ["variant"], base(model) + rows, metrics, key_order=order,
                             note="Mỗi biến thể đổi một thứ so với cấu hình gốc. Chênh lệch nhỏ hơn độ lệch chuẩn giữa các seed thì không kết luận."))
    e7z = [r for r in e9 if str(r["variant"]).startswith("heldout")]
    if e7z:
        rows = e7z + [r for r in recs if r["experiment"] == "E7"]
        out.append(table("E9: AUROC phát hiện bất thường theo chiều ẩn (trung bình trên các chữ số)", "E9_bat_thuong_z", ["latent_dim"], rows,
                         [("AUROC", "auroc", "ms")], key_order=lambda k: k[0], full_seeds=1,
                         note="Độ lệch chuẩn tính giữa các chữ số bị loại, không phải giữa các seed."))
    return out


# ------------------------------------------------------------------ hình
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata={"Software": "tools/make_tables.py"})
    import matplotlib.pyplot as plt
    plt.close(fig)
    return path


def _bar_with_points(ax, labels, groups, ylabel):
    for i, vals in enumerate(groups):
        ms = mean_std(vals)
        if ms is None:
            continue
        ax.bar(i, ms["mean"], yerr=ms["std"] or 0, capsize=4, color="#6baed6", alpha=.85)
        ax.scatter([i] * len(vals), vals, color="black", s=14, zorder=3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)


def make_figures(recs: list, out: str, results_dir: str = None) -> list:
    plt = _plt()
    made = []
    ok = [r for r in recs if r["status"] == "ok"]
    e1 = [r for r in ok if r["experiment"] == "E1" and r["recon_mse"] is not None]
    if e1:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for m, c in (("AE", "#d6604d"), ("VAE", "#4393c3")):
            zs = sorted({r["latent_dim"] for r in e1 if r["model"] == m})
            stats = [mean_std([r["recon_mse"] for r in e1 if r["model"] == m and r["latent_dim"] == z]) for z in zs]
            if zs:
                ax.errorbar(zs, [s["mean"] for s in stats], yerr=[s["std"] or 0 for s in stats], marker="o", capsize=3, label=m, color=c)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("chiều ẩn z")
        ax.set_ylabel("recon_mse trên tập test")
        ax.set_title("E1: sai số tái tạo theo chiều ẩn")
        ax.legend()
        made.append(_save(fig, os.path.join(out, "E1_tai_tao_theo_z.png")))
    e3 = [r for r in ok if ((r["experiment"] == "E1" and r["latent_dim"] == 32) or (r["experiment"] == "E4" and r["variant"] == "baseline")) and r["fid"] is not None]
    if e3:
        models = [m for m in MODEL_ORDER if any(r["model"] == m for r in e3)]
        fig, ax = plt.subplots(figsize=(4.8, 4))
        _bar_with_points(ax, models, [[r["fid"] for r in e3 if r["model"] == m] for m in models], "FID (nhỏ hơn là tốt hơn)")
        ax.set_title("E3: FID ở z=32")
        made.append(_save(fig, os.path.join(out, "E3_fid.png")))
    e4 = [r for r in ok if r["experiment"] == "E4" and r["fid"] is not None]
    if e4:
        variants = [v for v in VARIANT_ORDER if any(r["variant"] == v for r in e4)]
        fig, ax = plt.subplots(figsize=(6, 4))
        _bar_with_points(ax, variants, [[r["fid"] for r in e4 if r["variant"] == v] for v in variants], "FID (nhỏ hơn là tốt hơn)")
        ax.set_title("E4: FID theo biến thể DCGAN")
        made.append(_save(fig, os.path.join(out, "E4_fid_bien_the.png")))
        fig, axes = plt.subplots(1, len(variants), figsize=(3 * len(variants), 3), sharey=True, squeeze=False)
        for ax, v in zip(axes[0], variants):
            hs = [r["hist"] for r in e4 if r["variant"] == v and r["hist"]]
            if hs:
                total = [sum(h[i] for h in hs) for i in range(10)]
                ax.bar(range(10), [x / sum(total) for x in total], color="#74c476")
                ax.axhline(0.1, color="gray", ls="--", lw=.8)
            ax.set_title(v, fontsize=9)
            ax.set_xticks(range(10))
        axes[0][0].set_ylabel("tỉ lệ ảnh sinh theo lớp")
        fig.suptitle("E4: phân bố nhãn của ảnh sinh (đường đứt = 0,1 nếu đều)", fontsize=10)
        made.append(_save(fig, os.path.join(out, "E4_phan_bo_nhan.png")))
    e7 = [r for r in ok if r["experiment"] == "E7" and r["auroc"] is not None]
    if e7:
        e7 = sorted(e7, key=lambda r: r["variant"])
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.bar([r["variant"].split("_")[-1] for r in e7], [r["auroc"] for r in e7], color="#fd8d3c")
        ax.axhline(0.5, color="gray", ls="--", lw=.8)
        ax.set_xlabel("chữ số bị loại (coi là bất thường)")
        ax.set_ylabel("AUROC")
        ax.set_title("E7: AUROC theo chữ số (đường đứt = đoán ngẫu nhiên)")
        made.append(_save(fig, os.path.join(out, "E7_auroc.png")))
    if results_dir:
        made += _loss_figure(recs, out, results_dir, plt)
    return made


def _smooth(v, w=200):
    out, s = [], 0.0
    for i, x in enumerate(v):
        s += x
        if i >= w:
            s -= v[i - w]
        out.append(s / min(i + 1, w))
    return out


def _loss_figure(recs, out, results_dir, plt):
    e4 = [r for r in recs if r["experiment"] == "E4" and r["status"] in ("ok", "diverged")]
    variants = [v for v in VARIANT_ORDER if any(r["variant"] == v for r in e4)]
    series = {}
    for r in e4:
        p = os.path.join(results_dir, r["run_id"], "losses.csv")
        if os.path.exists(p):
            with open(p, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            series[r["run_id"]] = (r["variant"], r["seed"], [float(x["loss_d"]) for x in rows], [float(x["loss_g"]) for x in rows])
    if not series:
        return []
    fig, axes = plt.subplots(1, len(variants), figsize=(3.4 * len(variants), 3.2), sharey=True, squeeze=False)
    for ax, v in zip(axes[0], variants):
        for _, (vv, seed, d, g) in sorted(series.items()):
            if vv == v:
                ax.plot(_smooth(d), color="#d6604d", alpha=.6, lw=.9, label="D" if seed == 0 else None)
                ax.plot(_smooth(g), color="#4393c3", alpha=.6, lw=.9, label="G" if seed == 0 else None)
        ax.set_title(v, fontsize=9)
        ax.set_xlabel("bước")
    axes[0][0].set_ylabel("loss (trung bình trượt 200 bước)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle("E4: đường loss của D và G, mỗi đường một seed", fontsize=10)
    return [_save(fig, os.path.join(out, "E4_duong_loss.png"))]


# ------------------------------------------------------------------ xuất
def write_all(rows: list, out: str, plan: dict, results_dir: str = None, source: str = "") -> dict:
    os.makedirs(out, exist_ok=True)
    recs, e2 = build_records(rows)
    tables = make_tables(recs, e2)
    fn = fidn_records(rows)
    if fn:
        tables.append(table("E9: FID theo số ảnh sinh n (cùng checkpoint)", "E9_fid_theo_n", ["source", "n"],
                            [dict(r, status="ok", seed=0) for r in fn], [("FID", "fid", "ms"), ("FD-MNIST", "fid_clf", "ms")],
                            key_order=lambda k: (k[0], k[1]), full_seeds=1,
                            note="FID thiên lệch theo số mẫu (Chong và Forsyth 2020): các bảng chính dùng cùng n = 10 000."))
    survey = {k for k, r in plan.items() if r.get("loai") == "khao_sat"}          # E9: khảo sát siêu tham số, không thuộc kế hoạch chính
    cov = coverage(rows, {k: r for k, r in plan.items() if k not in survey})
    cov_survey = coverage(rows, {k: r for k, r in plan.items() if k in survey}) if survey else {}
    kernels = Counter(_config(r).get("kaggle_kernel", "(không ghi)") for r in rows)
    commits = sorted({r["git_commit"] for r in rows if r["git_commit"]})
    incomplete = [e for e, d in sorted(cov.items()) if d["done"] < d["total"]]
    lines = ["# Bảng tổng hợp sinh tự động từ nhật ký", "",
             f"Nguồn: `{source}`; {len(rows)} dòng nhật ký, mã (git) {', '.join(commits) or '(không ghi)'}.", ""]
    all_done = all(d["done"] == d["total"] for d in cov.values())
    if not rows:
        lines += ["**NHẬT KÝ RỖNG: chưa có kết quả nào.**", ""]
    elif not all_done:
        prog = ", ".join(f"{e} {d['done']}/{d['total']}" for e, d in sorted(cov.items()))
        lines += [f"> **BẢN NHÁP: nhật ký chưa đủ kế hoạch** ({prog}). Số liệu dưới đây chưa phải kết quả cuối của báo cáo.", ""]
    if cov_survey:
        lines += ["Khảo sát siêu tham số (ngoài kế hoạch chính, `docs/sieu-tham-so.md`): "
                  + ", ".join(f"{e} {d['done']}/{d['total']}" for e, d in sorted(cov_survey.items())) + ".", ""]
    lines += ["Kernel đã chạy: " + ", ".join(f"{k} ({n} dòng)" for k, n in sorted(kernels.items())), ""]
    for tb in tables:
        lines += [f"## {tb['title']}", "", "| " + " | ".join(tb["header"]) + " |", "|" + "---|" * len(tb["header"])]
        lines += ["| " + " | ".join(r) + " |" for r in tb["rows"]]
        if tb["short"]:
            lines += ["", f"⚠ Chưa đủ {tb['full_seeds']} seed ở nhóm: " + ", ".join("/".join(str(x) for x in k) for k in tb["short"]) + "."]
        if tb["note"]:
            lines += ["", tb["note"]]
        lines += [""]
        keys = sorted({k for r in tb["raw"] for k in r})
        with open(os.path.join(out, tb["name"] + ".csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(tb["raw"])
    figs = make_figures(recs, out, results_dir) if rows else []
    if figs:
        lines += ["## Hình", ""] + [f"- `{os.path.basename(p)}`" for p in figs] + [""]
    with open(os.path.join(out, "tong_hop.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return {"tables": tables, "figures": figs, "coverage": cov, "incomplete": incomplete}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Sinh bảng và hình từ nhật ký (xem docstring đầu file).")
    ap.add_argument("--log", default=LOG_PATH)
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(LOG_PATH), "results", "tong_hop"))
    ap.add_argument("--results", default=os.path.join(os.path.dirname(LOG_PATH), "results"), help="thư mục results/ (để đọc losses.csv)")
    ap.add_argument("--allow-old-header", action="store_true", help="nhận nhật ký của phiên bản mã cũ chỉ thiếu cột")
    a = ap.parse_args(argv)
    try:
        rows = read_csv_strict(a.log, a.allow_old_header)
    except (ValueError, OSError) as e:
        print(f"LỖI: {e}")
        return 3
    root = os.path.dirname(LOG_PATH)
    src = os.path.relpath(a.log, root) if os.path.abspath(a.log).startswith(root + os.sep) else os.path.basename(a.log)   # không in đường dẫn máy cá nhân
    res = write_all(rows, a.out, read_plan(a.plan), a.results, source=src)
    print(f"Đã ghi {len(res['tables'])} bảng và {len(res['figures'])} hình vào {a.out}")
    if not rows:
        print("Nhật ký rỗng: chưa có gì để tổng hợp.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
