"""Số và bảng LaTeX cho mục 3.4 (E16, E17, E18 và khảo sát siêu tham số E9), đọc từ results/dot3/so_lieu_dot3.json
(do tools/ve_hinh_dot3.py sinh từ nhật ký), nhật ký thí nghiệm và logs/ (lượt chạy lại để kiểm tái lập).
Ghi generated/so_lieu_dot3.tex (macro \\num{d3....}) và generated/bang_e16.tex, bang_e17.tex, bang_e18.tex, bang_e9.tex.
KHÔNG sửa tay các tệp sinh ra; muốn đổi số thì chạy lại: python3 gen_dot3.py
"""
import csv
import glob
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
from src.stats import mean_ci          # noqa: E402

D = json.load(open(os.path.join(ROOT, "results", "dot3", "so_lieu_dot3.json"), encoding="utf-8"))
LOG = {r["run_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "nhat_ky_thi_nghiem.csv"), encoding="utf-8"))}
PLAN = list(csv.DictReader(open(os.path.join(ROOT, "ke_hoach_lan_chay.csv"), encoding="utf-8")))
OUT = os.path.join(HERE, "generated")
M = {}


def vn(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def clean(xs):
    return [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]


def mean(xs):
    xs = clean(xs)
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    xs = clean(xs)
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ms(xs, nd=1):
    xs = clean(xs)
    if not xs:
        return "—"
    return f"{vn(mean(xs), nd)} ± {vn(sd(xs), nd)}" if len(xs) > 1 else vn(xs[0], nd)


def put(key, xs, nd=1):
    """d3.<key> = trung bình ± sd, d3.<key>.m = trung bình."""
    if clean(xs):
        M[f"d3.{key}"] = ms(xs, nd)
        M[f"d3.{key}.m"] = vn(mean(xs), nd)


def ci(xs, nd=3):
    """Trung bình [khoảng tin cậy 95% bootstrap theo seed]."""
    m, lo, hi = mean_ci(clean(xs))
    return f"{vn(m, nd)} [{vn(lo, nd)}; {vn(hi, nd)}]"


def sci(x):
    if x == 0:
        return "0"
    k = math.floor(math.log10(abs(x)))
    return f"${vn(x / 10 ** k, 1).replace(',', '{,}')}\\cdot 10^{{{k}}}$"


def write(name, rows):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write("\n".join(rows) + "\n")


# ---------------------------------------------------------------- E16
E16 = D["E16"]
N16 = {"AE": "AE", "VAE": "VAE", "BVAE4": "$\\beta$-VAE ($\\beta = 4$)"}
K16 = {"AE": "ae", "VAE": "vae", "BVAE4": "bvae"}
rows = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
        "\\textbf{Mô hình} & \\textbf{Cách nội suy} & \\textbf{Tin cậy TB} & \\textbf{Tin cậy thấp nhất} & "
        "\\textbf{Chữ số thứ ba} & \\textbf{\\texttt{step\\_cv}} & \\textbf{$\\lVert u\\rVert$ hụt ở giữa} \\\\", "\\midrule"]
for name in N16:
    for m in ("lerp", "slerp"):
        d = E16[f"{name}-{m}"]
        k = f"e16.{K16[name]}.{m}"
        put(k + ".mean", d["mean_conf"], 3); put(k + ".min", d["min_conf"], 3); put(k + ".third", d["third_class_rate_diff"], 3)
        put(k + ".cv", d["step_cv"], 3); put(k + ".dip", d["unorm_dip"], 2)
        put(k + ".mindiff", d["min_conf_diff"], 3); put(k + ".minsame", d["min_conf_same"], 3)
        M[f"d3.{k}.dippct"] = vn(100 * mean(d["unorm_dip"]), 0)
        rows.append(f"{N16[name] if m == 'lerp' else ''} & {m} & {ms(d['mean_conf'], 3)} & {ms(d['min_conf'], 3)} & "
                    f"{ms(d['third_class_rate_diff'], 3)} & {ms(d['step_cv'], 3)} & {ms(d['unorm_dip'], 2)} \\\\")
    if name != "BVAE4":
        rows.append("\\addlinespace")
rows += ["\\midrule", "\\multicolumn{7}{@{}l}{\\textbf{Chênh lệch ``tin cậy thấp nhất'' ghép cặp theo seed, khoảng tin cậy 95\\% bootstrap (5 seed)}} \\\\"]
DIFF = {"slerp-lerp AE min_conf": ("slerp trừ lerp, AE", "sl.ae"), "slerp-lerp VAE min_conf": ("slerp trừ lerp, VAE", "sl.vae"),
        "slerp-lerp BVAE4 min_conf": ("slerp trừ lerp, $\\beta$-VAE", "sl.bvae"), "VAE-AE lerp min_conf": ("VAE trừ AE, lerp", "va.lerp"),
        "VAE-AE slerp min_conf": ("VAE trừ AE, slerp", "va.slerp")}
for key, (lab, kk) in DIFF.items():
    xs = E16["diffs"][key]
    m, lo, hi = mean_ci(xs)
    M[f"d3.e16.d.{kk}"] = f"{vn(m, 3)} [{vn(lo, 3)}; {vn(hi, 3)}]"
    M[f"d3.e16.d.{kk}.m"] = vn(m, 3)
    M[f"d3.e16.d.{kk}.sig"] = "có" if lo > 0 or hi < 0 else "không"
    rows.append(f"\\multicolumn{{2}}{{@{{}}l}}{{{lab}}} & \\multicolumn{{5}}{{l}}{{{vn(m, 3)} [{vn(lo, 3)}; {vn(hi, 3)}]"
                f"{'' if (lo > 0 or hi < 0) else ' (khoảng chứa 0)'}}} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
write("bang_e16.tex", rows)
M["d3.e16.n"] = str(sum(1 for r in PLAN if r["experiment"] == "E16" and LOG.get(r["run_id"], {}).get("status") == "ok"))

# ---------------------------------------------------------------- E17
E17 = D["E17"]
N17 = {"baseline": "baseline (E12)", "dw_0.5": "$D$ hẹp $0{,}5\\times$", "dw_2": "$D$ rộng $2\\times$", "lrg_1e-4+lrd_4e-4": "TTUR",
       "b1_0": "$\\beta_1 = 0$", "b1_0.9": "$\\beta_1 = 0{,}9$", "sn_1": "chuẩn hóa phổ ở $D$"}
K17 = {"baseline": "base", "dw_0.5": "narrow", "dw_2": "wide", "lrg_1e-4+lrd_4e-4": "ttur", "b1_0": "bzero", "b1_0.9": "bnine", "sn_1": "sn"}
rows = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
        "\\textbf{Biến thể} & \\textbf{FID} & \\textbf{FD-MNIST} & \\textbf{Precision} & \\textbf{Recall} & "
        "\\textbf{Dao động loss $D$} & \\textbf{Chuẩn grad $G$} & \\textbf{Hỏng} \\\\", "\\midrule"]
for v, lab in N17.items():
    d = E17[v]
    k = "e17." + K17[v]
    put(k + ".fid", d["fid"]); put(k + ".fd", d["fd"]); put(k + ".prec", d["prec"], 3); put(k + ".rec", d["rec"], 3)
    put(k + ".std", d["std"], 3); put(k + ".gn", d["gn"], 2)
    M[f"d3.{k}.bad"] = f"{sum(bool(x) for x in d['bad'])}/{len(d['bad'])}"
    rows.append(f"{lab} & {ms(d['fid'])} & {ms(d['fd'])} & {ms(d['prec'], 3)} & {ms(d['rec'], 3)} & {ms(d['std'], 3)} & "
                f"{ms(d['gn'], 2)} & {M[f'd3.{k}.bad']} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
write("bang_e17.tex", rows)
M["d3.e17.bad"] = str(sum(bool(x) for v in N17 if v != "baseline" for x in E17[v]["bad"]))
M["d3.e17.n"] = str(sum(len(E17[v]["bad"]) for v in N17 if v != "baseline"))
M["d3.e17.sn.ratio"] = vn(mean(E17["baseline"]["std"]) / mean(E17["sn_1"]["std"]), 0)

# ---------------------------------------------------------------- E18
E18 = D["E18"]
NR = {"bce": "BCE (Bernoulli)", "mse": "MSE (Gauss, $\\sigma^2 = \\tfrac12$)", "l1": "L1 (Laplace)", "gauss": "Gauss, $\\sigma$ học được"}
rows = ["\\begin{tabular}{@{}llrrrrrrrr@{}}", "\\toprule",
        "\\textbf{Mô hình} & \\textbf{Hàm tái tạo} & \\textbf{FID} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{Nét (sinh)} & "
        "\\textbf{Nét (tái tạo)} & \\textbf{MSE tái tạo} & \\textbf{KL} & \\textbf{Chiều HĐ} \\\\", "\\midrule"]
for mdl in ("AE", "VAE"):
    for r_, lab in NR.items():
        d = E18[f"{mdl}-{r_}"]
        k = f"e18.{mdl.lower()}.{r_}"
        put(k + ".fid", d["fid"]); put(k + ".fd", d["fd"]); put(k + ".prec", d["prec"], 3); put(k + ".rec", d["rec"], 3)
        put(k + ".lap", d["lap"], 3); put(k + ".rlap", d["rlap"], 3); put(k + ".mse", d["mse"], 4); put(k + ".kl", d["kl"], 1)
        put(k + ".au", d["au"], 1); put(k + ".sigma", d["sigma"], 3)
        rows.append(f"{mdl if r_ == 'bce' else ''} & {lab} & {ms(d['fid'])} & {ms(d['prec'], 3)} & {ms(d['rec'], 3)} & {ms(d['lap'], 3)} & "
                    f"{ms(d['rlap'], 3)} & {ms(d['mse'], 4)} & {ms(d['kl'])} & {ms(d['au'])} \\\\")
    if mdl == "AE":
        rows.append("\\midrule")
rows += ["\\bottomrule", "\\end{tabular}"]
write("bang_e18.tex", rows)
M["d3.e18.real"] = vn(E18["real_lap"], 3)
M["d3.e18.gan"] = vn(mean(E18["gan_lap"]), 3)
M["d3.e18.l1.gain"] = vn(mean(E18["VAE-bce"]["fid"]) - mean(E18["VAE-l1"]["fid"]), 1)

# ---------------------------------------------------------------- E9
E9 = D["E9"]
NV = {"ep_60": "60 epoch", "bs_64": "batch 64", "lr_3e-3": "lr $3\\cdot 10^{-3}$", "opt_rmsprop": "RMSprop", "opt_adamw": "AdamW",
      "bs_256": "batch 256", "beta_0.5": "$\\beta = 0{,}5$", "sched_cos": "lịch cosine", "beta_2": "$\\beta = 2$",
      "lr_3e-4": "lr $3\\cdot 10^{-4}$", "opt_sgd+lr_1e-3": "SGD, lr $10^{-3}$", "beta_4": "$\\beta = 4$",
      "opt_sgd+lr_1e-4": "SGD, lr $10^{-4}$", "opt_sgd+lr_1e-2": "SGD, lr $10^{-2}$"}
NG = {"ep_60": "60 epoch", "bs_64": "batch 64", "lr_4e-4": "lr $4\\cdot 10^{-4}$", "opt_rmsprop": "RMSprop", "b1_0.0": "$\\beta_1 = 0$",
      "sched_cos": "lịch cosine", "z_100": "$z = 100$", "lrg_1e-4+lrd_4e-4": "TTUR", "lr_1e-4": "lr $10^{-4}$",
      "bs_256": "batch 256", "b1_0.9": "$\\beta_1 = 0{,}9$"}


def key9(v):
    return v.replace("_", "").replace("+", "").replace(".", "p").replace("-", "m")


rows = ["\\begin{tabular}{@{}lrrr@{\\hspace{1.4em}}lrrr@{}}", "\\toprule",
        "\\multicolumn{4}{@{}l}{\\textbf{VAE ($z = 32$), mốc gốc FID " + ms(E9["base"]["VAE"]["fid"]) + "}} & "
        "\\multicolumn{4}{l}{\\textbf{GAN ($z = 32$), mốc gốc FID " + ms(E9["base"]["DCGAN"]["fid"]) + "}} \\\\",
        "\\textbf{Biến thể} & \\textbf{$-$ELBO val} & \\textbf{FID test} & \\textbf{Chiều HĐ} & "
        "\\textbf{Biến thể} & \\textbf{FID val} & \\textbf{FID test} & \\textbf{FD-MNIST} \\\\", "\\midrule"]
vae = list(NV)
gan = list(NG)
for i in range(max(len(vae), len(gan))):
    left = right = "& & &"
    if i < len(vae):
        v = vae[i]
        d = E9["VAE"][v]
        if d["fid"]:
            left = f"{NV[v]} & {ms(d['val_elbo'])} & {ms(d['fid'])} & {ms(d['au'])}"
        else:
            left = f"{NV[v]} & \\multicolumn{{3}}{{l}}{{phân kỳ ở epoch 1 (cả 3 seed)}}"
        for kk, nd in (("fid", 1), ("val_elbo", 1), ("au", 1), ("kl", 1)):
            put(f"e9.vae.{key9(v)}.{kk}", d[kk], nd)
    if i < len(gan):
        v = gan[i]
        d = E9["DCGAN"][v]
        right = f"{NG[v]} & {ms(d['fid_val'])} & {ms(d['fid'])} & {ms(d['fd'])}"
        for kk in ("fid", "fid_val", "fd"):
            put(f"e9.gan.{key9(v)}.{kk}", d[kk])
    rows.append(f"{left} & {right} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
write("bang_e9.tex", rows)
for m, k in (("VAE", "vae"), ("DCGAN", "gan"), ("AE", "ae")):
    put(f"e9.{k}.base.fid", E9["base"][m]["fid"]); put(f"e9.{k}.base.mse", E9["base"][m]["mse"], 5)
for v, d in E9["AE"].items():
    put(f"e9.ae.{key9(v)}.mse", d["mse"], 5); put(f"e9.ae.{key9(v)}.fid", d["fid"])
put("e9.ae.base.fid", E9["base"]["AE"]["fid"])
M["d3.e9.ae.ep60.gain"] = vn(100 * (1 - mean(E9["AE"]["ep_60"]["mse"]) / mean(E9["base"]["AE"]["mse"])), 1)
AU = E9["auroc"]
rows = ["\\begin{tabular}{@{}l" + "r" * 11 + "@{}}", "\\toprule",
        "\\textbf{$z$} & " + " & ".join(f"\\textbf{{{k}}}" for k in range(10)) + " & \\textbf{TB} \\\\", "\\midrule"]
for z in ("8", "32", "128"):
    vals = [AU[z][str(k)] for k in range(10)]
    M[f"d3.e9.au.z{z}"] = vn(mean(vals), 3)
    M[f"d3.e9.au.z{z}.one"] = vn(AU[z]["1"], 3)
    rows.append(f"{z}{' (E7)' if z == '32' else ''} & " + " & ".join(vn(x, 2) for x in vals) + f" & {vn(mean(vals), 3)} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
write("bang_e9_auroc.tex", rows)
# biến thể tốt nhất theo tiêu chí chọn trên tập kiểm định
bv = min((v for v in NV if E9["VAE"][v]["val_elbo"]), key=lambda v: mean(E9["VAE"][v]["val_elbo"]))
bg = min((v for v in NG if E9["DCGAN"][v]["fid_val"]), key=lambda v: mean(E9["DCGAN"][v]["fid_val"]))
M["d3.e9.best.vae"] = NV[bv]; M["d3.e9.best.gan"] = NG[bg]
n9 = [r for r in PLAN if r["experiment"] == "E9"]
M["d3.e9.n"] = str(len(n9))
M["d3.e9.div"] = str(sum(1 for r in n9 if LOG.get(r["run_id"], {}).get("status") == "diverged"))
M["d3.e9.ok"] = str(sum(1 for r in n9 if LOG.get(r["run_id"], {}).get("status") == "ok"))

# ---------------------------------------------------------------- tái lập và tổng
# (1) E16 huấn luyện lại 15 mô hình của E10, E12 trên kernel khác: so từng số đo với nhật ký chính
cols = ("recon_mse", "bce", "kl", "active_units", "loss_g_last", "loss_d_last")
# Lượt chạy lại cũng đã được gộp vào nhật ký (ghi "chạy lại xác nhận"), nên so với dòng của KERNEL KHÁC, tức dòng gốc.
ALL = {}
for r in csv.DictReader(open(os.path.join(ROOT, "nhat_ky_thi_nghiem.csv"), encoding="utf-8")):
    ALL.setdefault(r["run_id"], []).append(r)


def kernel(r):
    return json.loads(r["config_json"] or "{}").get("kaggle_kernel")


worst, n_rep = 0.0, 0
for p in glob.glob(os.path.join(ROOT, "logs", "*_tai_lap.csv")):
    for r in csv.DictReader(open(p, encoding="utf-8")):
        goc = [o for o in ALL.get(r["run_id"], []) if kernel(o) != kernel(r)]
        if not goc:
            continue
        n_rep += 1
        for o in goc:
            for c in cols:
                if r.get(c) and o.get(c):
                    a, b = float(r[c]), float(o[c])
                    worst = max(worst, abs(a - b) / max(abs(b), 1e-12))
M["d3.rep.n"] = str(n_rep)
M["d3.rep.max"] = "0" if worst == 0 else sci(worst)
# (2) ba cấu hình GAN có ở cả E9 và E17 (khác kernel): chênh FID lớn nhất
pairs = (("b1_0.0", "b1_0"), ("b1_0.9", "b1_0.9"), ("lrg_1e-4+lrd_4e-4", "lrg_1e-4+lrd_4e-4"))
dmax = max(abs(a - b) for g9, g17 in pairs for a, b in zip(E9["DCGAN"][g9]["fid"], E17[g17]["fid"]))
M["d3.rep.overlap"] = "0" if dmax == 0 else sci(dmax)
dot3 = [r for r in PLAN if r["experiment"] in ("E16", "E17", "E18")]
M["d3.plan"] = str(len(dot3) + len(n9))
M["d3.done"] = str(sum(1 for r in dot3 + n9 if LOG.get(r["run_id"], {}).get("status") in ("ok", "diverged")))
with open(os.path.join(ROOT, "nhat_ky_thi_nghiem.csv"), encoding="utf-8") as fh:
    M["d3.log"] = str(sum(1 for _ in csv.DictReader(fh)))          # số dòng (kể cả lượt chạy lại xác nhận), không phải số run_id

# Bảng danh mục thí nghiệm (mục 2.3): số lượt đếm từ ke_hoach_lan_chay.csv, nội dung mô tả cố định
DANH_MUC = [
    ("E1", "Chiều ẩn ảnh hưởng thế nào tới tái tạo của AE và VAE?", "AE, VAE; $z \\in \\{2, 8, 32, 128\\}$", "\\ref{muc:ket-qua}"),
    ("E2", "Không gian ẩn có cấu trúc không, nội suy có mượt không?", "dùng lại mô hình E1", "\\ref{muc:ket-qua}"),
    ("E3", "Ba họ xếp hạng thế nào về chất lượng ảnh sinh?", "dùng lại mô hình E1, E4 ở $z = 32$", "\\ref{muc:ket-qua}"),
    ("E4", "Thành phần nào của DCGAN quan trọng?", "baseline và ba biến thể", "\\ref{muc:ket-qua}"),
    ("E5", "Kết luận có giữ trên dữ liệu khác?", "AE, VAE, GAN trên Fashion-MNIST", "\\ref{muc:ket-qua}"),
    ("E6", "VAE và GAN làm gì trên ảnh màu lớn hơn?", "CelebA $64 \\times 64$, một seed", "\\ref{muc:ket-qua}"),
    ("E7", "AE có phát hiện được chữ số lạ?", "AE, mỗi lượt bỏ một chữ số khỏi tập huấn luyện", "\\ref{muc:ket-qua}"),
    ("E8", "Mô hình có nhãn sinh đúng chữ số yêu cầu?", "CVAE, CGAN", "\\ref{muc:ket-qua}"),
    ("E10", "KL giới hạn lượng thông tin của VAE thế nào?", "quét trọng số $\\beta$, free bits", "\\ref{muc:dot2}"),
    ("E11", "GAN hỏng khi nào, cách nào ngăn được?", "loss bão hòa, bỏ mẹo DCGAN, R1", "\\ref{muc:dot2}"),
    ("E12", "Thứ tự ba họ có vững với năm seed?", "AE, VAE, GAN, năm seed", "\\ref{muc:dot2}"),
    ("E13", "Sụp đổ diễn ra theo thời gian thế nào?", "theo dõi nhãn ảnh sinh mỗi 100 bước", "\\ref{muc:dot2}"),
    ("E14", "So ở cùng số giây GPU thì sao?", "cùng ngân sách thời gian", "\\ref{muc:dot2}"),
    ("E15", "Tốc độ học của $G$ và $D$ ảnh hưởng thế nào?", "lưới tốc độ học $G \\times D$", "\\ref{muc:dot2}"),
    ("E16", "VAE có nội suy mượt hơn AE trên nhiều cặp ảnh?", "100 cặp, nội suy tuyến tính và nội suy cầu", "\\ref{muc:dot3}"),
    ("E17", "Cách cân bằng $G$ và $D$ nào tốt hơn cấu hình gốc?", "độ rộng $D$, $\\beta_1$, TTUR, chuẩn hóa phổ", "\\ref{muc:dot3}"),
    ("E18", "Ảnh VAE mờ do bản chất hay do hàm tái tạo?", "BCE, MSE, L1, Gauss học $\\sigma$", "\\ref{muc:dot3}"),
    ("E9", "Chọn lại siêu tham số có đổi kết luận?", "epoch, tốc độ học, batch, $\\beta$, bộ tối ưu", "\\ref{muc:dot3}"),
]
_cnt = {}
for r in PLAN:
    _cnt[r["experiment"]] = _cnt.get(r["experiment"], 0) + 1
rows = []
for ma, hoi, cauhinh, muc in DANH_MUC:
    rows.append(f"{ma} & {hoi} & {cauhinh} & {_cnt.get(ma, 0) or '0'} & {muc} \\\\")
head = ["\\begin{tabular}{@{}lp{6.2cm}p{4.6cm}rl@{}}", "\\toprule",
        "\\textbf{Mã} & \\textbf{Câu hỏi} & \\textbf{Mô hình, cấu hình} & \\textbf{Lượt} & \\textbf{Mục} \\\\", "\\midrule"]
open(os.path.join(OUT, "bang_danh_muc.tex"), "w", encoding="utf-8").write("\n".join(head + rows + ["\\bottomrule", "\\end{tabular}"]) + "\n")
M["dm.tong"] = str(sum(_cnt.values()))

lines = ["% Sinh tự động bởi gen_dot3.py từ results/dot3/so_lieu_dot3.json và nhật ký. KHÔNG sửa tay."]
for k in sorted(M):
    lines.append(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{M[k]}}}")
open(os.path.join(OUT, "so_lieu_dot3.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(f"gen_dot3: {len(M)} số, 5 bảng; đợt ba có {M['d3.done']}/{M['d3.plan']} lượt; tái lập {n_rep} mô hình, lệch {M['d3.rep.max']}; "
      f"E9 và E17 trùng cấu hình lệch {M['d3.rep.overlap']}")
