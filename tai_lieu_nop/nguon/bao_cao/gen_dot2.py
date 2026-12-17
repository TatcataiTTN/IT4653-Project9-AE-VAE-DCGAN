"""Số và bảng LaTeX cho phần đợt 2 (E10–E15) của báo cáo, đọc từ results/dot2/so_lieu_dot2.json (do tools/ve_hinh_dot2.py sinh
từ nhật ký) và nhật ký thí nghiệm. Ghi generated/so_lieu_dot2.tex (macro \\num{d2....}) và generated/bang_e10.tex ... bang_e15.tex.
KHÔNG sửa tay các tệp sinh ra; muốn đổi số thì chạy lại: python3 gen_dot2.py
"""
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)
from src.stats import welch, permutation_p          # noqa: E402

D = json.load(open(os.path.join(ROOT, "results", "dot2", "so_lieu_dot2.json"), encoding="utf-8"))
LOG = {r["run_id"]: r for r in csv.DictReader(open(os.path.join(ROOT, "nhat_ky_thi_nghiem.csv"), encoding="utf-8"))}
OUT = os.path.join(HERE, "generated")
M = {}


def vn(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs)


def sd(xs):
    xs = [x for x in xs if x is not None]
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ms(xs, nd=1):
    return f"{vn(mean(xs), nd)} ± {vn(sd(xs), nd)}"


def put(key, xs, nd=1):
    """d2.<key> = trung bình ± sd, d2.<key>.m = trung bình."""
    M[f"d2.{key}"] = ms(xs, nd)
    M[f"d2.{key}.m"] = vn(mean(xs), nd)


def sci(x):
    """Số rất nhỏ hoặc rất lớn dạng a·10^{k} (LaTeX)."""
    if x == 0:
        return "0"
    k = math.floor(math.log10(abs(x)))
    a = x / 10 ** k
    return f"${vn(a, 1).replace(',', '{,}')}\\cdot 10^{{{k}}}$"


# ---------------------------------------------------------------- E10
E10 = D["E10"]
BETAS = ["0.1", "0.25", "0.5", "1", "2", "4"]
for key, d in E10.items():
    z, v = key.split("-", 1)
    k = f"e10.{z}.{v.replace('_', '').replace('.', 'p')}"
    put(k + ".rate", d["rate"]); put(k + ".dist", d["dist"]); put(k + ".au", d["au"])
    put(k + ".fid", d["fid"]); put(k + ".prec", d["prec"], 3); put(k + ".rec", d["rec"], 3)
    put(k + ".lap", d["lap"], 3)
best = min(E10, key=lambda k: mean(E10[k]["fid"]))
M["d2.e10.best"] = best.replace("z32-", "").replace("z128-", "").replace("beta_", "β = ").replace("fb_", "free bits ").replace(".", ",")
M["d2.e10.n"] = str(sum(len(d["fid"]) for d in E10.values()))
rows = ["\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule",
        "\\textbf{$z$} & \\textbf{Biến thể} & \\textbf{Rate (KL)} & \\textbf{Distortion (BCE)} & \\textbf{Chiều hoạt động} & \\textbf{FID} & \\textbf{Precision} & \\textbf{Recall} \\\\", "\\midrule"]
names = {"anneal_10": "annealing 10 epoch", "fb_0.5": "free bits 0,5"}
order = [f"z32-beta_{b}" for b in BETAS] + ["z32-anneal_10", "z32-fb_0.5", "z128-beta_0.25", "z128-beta_1", "z128-beta_4", "z128-fb_0.5"]
for i, key in enumerate(order):
    if key == "z128-beta_0.25":
        rows.append("\\midrule")
    z, v = key.split("-", 1)
    d = E10[key]
    lab = names.get(v, v.replace("beta_", "$\\beta = $ ").replace(".", ","))
    rows.append(f"{z[1:]} & {lab} & {ms(d['rate'])} & {ms(d['dist'])} & {ms(d['au'])} & {ms(d['fid'])} & {ms(d['prec'], 3)} & {ms(d['rec'], 3)} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "bang_e10.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- E11
E11 = D["E11"]
N11 = {"baseline": "baseline", "gloss_sat": "loss G bão hòa", "gloss_sat+lrd_1e-3": "bão hòa + lr D $10^{-3}$",
       "dsteps_5": "D cập nhật 5 lần / G", "bn_0+lr_1e-3+b1_0.9": "bỏ mẹo DCGAN", "z_2": "$z = 2$",
       "bn_0+lr_1e-3+b1_0.9+r1_10": "bỏ mẹo DCGAN + R1"}
KEY11 = {"baseline": "base", "gloss_sat": "sat", "gloss_sat+lrd_1e-3": "satlrd", "dsteps_5": "dsteps",
         "bn_0+lr_1e-3+b1_0.9": "nobn", "z_2": "ztwo", "bn_0+lr_1e-3+b1_0.9+r1_10": "rone"}
rows = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
        "\\textbf{Biến thể} & \\textbf{Hỏng} & \\textbf{FID} & \\textbf{FD-MNIST} & \\textbf{Entropy cuối (bit)} & \\textbf{Số lớp ít nhất} & \\textbf{Chuẩn grad G (trung vị)} \\\\", "\\midrule"]
for v, d in E11.items():
    k = "e11." + KEY11[v]
    put(k + ".fid", d["fid"]); put(k + ".fd", d["fd"]); put(k + ".ent", d["entropy"], 2)
    M[f"d2.{k}.bad"] = f"{d['n_bad']}/{len(d['fid'])}"
    g = mean(d["gnorm_g_median"])
    M[f"d2.{k}.gn"] = sci(g) if g < 0.01 else vn(g, 2)
    def rid11(v, s):
        if v == "baseline":
            return f"E11-DCGAN-z32-s{s}"
        return f"E11-DCGAN-z{2 if v == 'z_2' else 32}-{v.replace('_', '').replace('+', '-')}-s{s}"
    ncls = [json.loads(LOG[rid11(v, s)]["config_json"]).get("mon_last", {}).get("n_classes") for s in range(3) if rid11(v, s) in LOG]
    M[f"d2.{k}.cls"] = str(min(ncls)) if ncls else "—"
    rows.append(f"{N11[v]} & {d['n_bad']}/{len(d['fid'])} & {ms(d['fid'])} & {ms(d['fd'])} & {ms(d['entropy'], 2)} & {M[f'd2.{k}.cls']} & {M[f'd2.{k}.gn']} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "bang_e11.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
gb, gs, gsl = (mean(E11[v]["gnorm_g_median"]) for v in ("baseline", "gloss_sat", "gloss_sat+lrd_1e-3"))
M["d2.e11.gn.orders"] = str(int(round(math.log10(gb / gsl))))           # số bậc 10 mà gradient G giảm (bão hòa + lr D cao)
M["d2.e11.gn.orders.sat"] = str(int(round(math.log10(gb / gs))))
M["d2.e11.sat.fids"] = "; ".join(vn(x) for x in E11["gloss_sat"]["fid"])

# ---------------------------------------------------------------- E12
E12 = D["E12"]
for key, d in E12.items():
    m, e = key.split("-")
    k = f"e12.{m}.{e}"
    put(k + ".fid", d["fid"]); put(k + ".fd", d["fd"])
    for kk in ("precision", "recall", "density", "coverage", "is_clf"):
        put(f"{k}.{kk}", d[kk], 3 if kk != "is_clf" else 2)
rows = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule",
        "\\textbf{Mô hình} & \\textbf{FID} & \\textbf{FD-MNIST} & \\textbf{IS (MNIST)} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{Density} & \\textbf{Coverage} \\\\", "\\midrule"]
for m in ("AE", "VAE", "DCGAN"):
    d = E12[f"{m}-ep30"]
    rows.append(f"{m if m != 'DCGAN' else 'GAN'} & {ms(d['fid'])} & {ms(d['fd'])} & {ms(d['is_clf'], 2)} & {ms(d['precision'], 3)} & {ms(d['recall'], 3)} & {ms(d['density'], 3)} & {ms(d['coverage'], 3)} \\\\")
rows += ["\\midrule", "\\multicolumn{8}{@{}l}{\\textbf{Kiểm định chênh lệch FID ở epoch 30 (5 seed mỗi mô hình)}} \\\\",
         "\\textbf{Cặp} & \\multicolumn{2}{r}{\\textbf{Chênh trung bình}} & \\multicolumn{2}{r}{\\textbf{Welch $p$}} & \\multicolumn{3}{r}{\\textbf{Hoán vị $p$}} \\\\"]
for a, b, kk in (("DCGAN", "VAE", "gv"), ("VAE", "AE", "va"), ("DCGAN", "AE", "ga")):
    fa, fb = E12[f"{a}-ep30"]["fid"], E12[f"{b}-ep30"]["fid"]
    _, _, p = welch(fa, fb)
    pp = permutation_p(fa, fb)
    M[f"d2.e12.p.{kk}"] = sci(p)
    M[f"d2.e12.pp.{kk}"] = vn(pp, 4)
    rows.append(f"{'GAN' if a == 'DCGAN' else a} so với {b} & \\multicolumn{{2}}{{r}}{{{vn(mean(fa) - mean(fb))}}} & \\multicolumn{{2}}{{r}}{{{sci(p)}}} & \\multicolumn{{3}}{{r}}{{{vn(pp, 4)}}} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "bang_e12.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
M["d2.e12.pmin"] = vn(2 / math.comb(10, 5), 4)            # p hoán vị nhỏ nhất có thể với 5 so với 5
# tái lập E1/E4: chênh lớn nhất giữa FID của E12 seed 0-2 và của E1/E4
diffs = []
for m, old in (("AE", "E1-AE-z32"), ("VAE", "E1-VAE-z32"), ("DCGAN", "E4-DCGAN-z32-baseline")):
    for s in range(3):
        a, b = LOG.get(f"E12-{m}-z32-ckpt1-s{s}-ep30-eval"), LOG.get(f"{old}-s{s}-eval")
        if a and b:
            diffs.append(abs(float(a["fid"]) - float(b["fid"])))
M["d2.e12.repro.n"] = str(len(diffs))
M["d2.e12.repro.max"] = sci(max(diffs)) if diffs else "—"

# ---------------------------------------------------------------- E13
E13 = D["E13"]
N13 = {"mon_100": "baseline", "mon_100+z_2": "$z = 2$", "mon_100+bn_0+lr_1e-3+b1_0.9": "bỏ mẹo DCGAN",
       "mon_100+gloss_sat+lrd_1e-3": "bão hòa + lr D $10^{-3}$"}
K13 = {"mon_100": "base", "mon_100+z_2": "ztwo", "mon_100+bn_0+lr_1e-3+b1_0.9": "nobn", "mon_100+gloss_sat+lrd_1e-3": "sat"}
rows = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
        "\\textbf{Cấu hình} & \\textbf{Lượt có sụp} & \\textbf{Tỉ lệ thời gian sụp} & \\textbf{Đủ lớp ở cuối} & \\textbf{FD nhẹ cuối từng seed} & \\textbf{FID cuối} \\\\", "\\midrule"]
for v, d in E13.items():
    k = "e13." + K13[v]
    frac = 100 * mean(d["collapsed_frac"])
    M[f"d2.{k}.frac"] = vn(frac, 0)
    M[f"d2.{k}.ncol"] = f"{len(d['collapse_starts'])}/{len(d['fid'])}"
    M[f"d2.{k}.full"] = f"{sum(d['full_classes_end'])}/{len(d['fid'])}"
    M[f"d2.{k}.fdl"] = "; ".join(vn(x, 0) for x in d["fd_light_end"])
    put(k + ".fid", d["fid"])
    rows.append(f"{N13[v]} & {M[f'd2.{k}.ncol']} & {M[f'd2.{k}.frac']}\\,\\% & {M[f'd2.{k}.full']} & {M[f'd2.{k}.fdl']} & {ms(d['fid'])} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "bang_e13.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
fl = E13["mon_100+gloss_sat+lrd_1e-3"]["fd_light_end"]
M["d2.e13.sat.rec"] = vn(min(fl), 0)

# ---------------------------------------------------------------- E14
E14 = D["E14"]
MARKS = (25, 50, 100, 200)
ep = {}
for rid, r in LOG.items():
    if rid.startswith("E14-") and not rid.endswith("-eval"):
        m = rid.split("-")[1]
        for b in json.loads(r["config_json"]).get("budget_log") or []:
            ep.setdefault((m, int(b["mark_s"])), []).append(b["epoch"])
rows = ["\\begin{tabular}{@{}l" + "r" * len(MARKS) + "r@{}}", "\\toprule",
        "\\textbf{Mô hình} & " + " & ".join(f"\\textbf{{{b} s}}" for b in MARKS) + " & \\textbf{Epoch đạt ở 200 s} \\\\", "\\midrule"]
for m in ("AE", "VAE", "DCGAN"):
    for b in MARKS:
        put(f"e14.{m}.{b}", E14[f"{m}-{b}-fid"])
        if ep.get((m, b)):
            M[f"d2.e14.{m}.{b}.ep"] = vn(mean(ep[(m, b)]), 0)
    rows.append(f"{m if m != 'DCGAN' else 'GAN'} & " + " & ".join(ms(E14[f'{m}-{b}-fid']) for b in MARKS)
                + f" & {M.get(f'd2.e14.{m}.200.ep', '—')} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "bang_e14.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")

# ---------------------------------------------------------------- E15
E15 = D["E15"]
lrs = E15["lrs"]
tex = {"5e-5": "$5\\cdot 10^{-5}$", "2e-4": "$2\\cdot 10^{-4}$", "5e-4": "$5\\cdot 10^{-4}$", "1e-3": "$10^{-3}$"}
rows = ["\\begin{tabular}{@{}l" + "r" * len(lrs) + "@{}}", "\\toprule",
        "\\textbf{lr của $G$ $\\backslash$ lr của $D$} & " + " & ".join(f"\\textbf{{{tex[x]}}}" for x in lrs) + " \\\\", "\\midrule"]
cells = []
for i, g in enumerate(lrs):
    row = []
    for j, d in enumerate(lrs):
        mu, s = E15["mean"][i][j], E15["sd"][i][j]
        cells.append((mu, g, d))
        txt = f"{vn(mu)} ± {vn(s)}"
        if (g, d) == ("2e-4", "2e-4"):
            txt = f"\\underline{{{txt}}}"
        row.append(txt)
    rows.append(f"{tex[g]} & " + " & ".join(row) + " \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
open(os.path.join(OUT, "bang_e15.tex"), "w", encoding="utf-8").write("\n".join(rows) + "\n")
mu, g, d = min(cells)
M["d2.e15.best"] = vn(mu); M["d2.e15.best.g"] = tex[g]; M["d2.e15.best.d"] = tex[d]
M["d2.e15.def"] = vn(E15["mean"][lrs.index("2e-4")][lrs.index("2e-4")])
row0 = E15["mean"][0]
M["d2.e15.low.min"] = vn(min(row0)); M["d2.e15.low.max"] = vn(max(row0))
M["d2.e15.bad"] = str(sum(map(sum, E15["bad"]))); M["d2.e15.n"] = str(sum(map(sum, E15["n"])))
M["d2.e15.lrd1e3"] = vn(E15["mean"][lrs.index("2e-4")][lrs.index("1e-3")])

# ---------------------------------------------------------------- tổng
DOT2 = ("E10", "E11", "E12", "E13", "E14", "E15")      # loai "dot2" của kế hoạch còn gồm E16–E18 (đợt ba, gen_dot3.py)
plan = [r for r in csv.DictReader(open(os.path.join(ROOT, "ke_hoach_lan_chay.csv"), encoding="utf-8"))
        if r["loai"] == "dot2" and r["experiment"] in DOT2]
done = sum(1 for r in plan if LOG.get(r["run_id"], {}).get("status") in ("ok", "diverged"))
M["d2.plan"] = str(len(plan)); M["d2.done"] = str(done)
M["d2.evals"] = str(sum(1 for k in LOG if k.startswith(("E10", "E11", "E12", "E13", "E14", "E15")) and k.endswith("-eval")))

lines = ["% Sinh tự động bởi gen_dot2.py từ results/dot2/so_lieu_dot2.json và nhật ký. KHÔNG sửa tay."]
for k in sorted(M):
    lines.append(f"\\expandafter\\def\\csname num@{k}\\endcsname{{{M[k]}}}")
open(os.path.join(OUT, "so_lieu_dot2.tex"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print(f"gen_dot2: {len(M)} số, 6 bảng; đợt 2 có {done}/{len(plan)} lượt")
