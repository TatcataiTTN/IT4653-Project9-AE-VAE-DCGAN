# -*- coding: utf-8 -*-
"""Các slide chỉ có trong slide bảo vệ (chế độ --bao-ve của tien_do_26_11.py): động lực, mục tiêu, lý thuyết, phương pháp,
kết quả bổ sung, hướng nghiên cứu (đề xuất, chưa làm) và tài liệu tham khảo.
Số liệu đọc từ nhật ký qua `recs`/`rows`; bài trích dẫn đều có trong 03_Sach-giao-trinh-va-tai-lieu/danh-sach-bai-bao.csv.
Ảnh CelebA và ảnh sinh từ CelebA KHÔNG được đưa vào slide (giấy phép CelebA)."""
import json
import os
import shutil
import statistics

import chart_style as C
from deck_kit import callout, code, cols, img, src, tbl

# ------------------------------------------------------------------ tài liệu tham khảo (thứ tự = số [n])
REFS = [
    ("hinton06", "Hinton, Salakhutdinov. Reducing the Dimensionality of Data with Neural Networks. Science, 2006"),
    ("bengio13", "Bengio, Courville, Vincent. Representation Learning: A Review and New Perspectives. TPAMI, 2013"),
    ("kingma14", "Kingma, Welling. Auto-Encoding Variational Bayes. ICLR, 2014"),
    ("rezende14", "Rezende, Mohamed, Wierstra. Stochastic Backpropagation in Deep Generative Models. ICML, 2014"),
    ("kingma19", "Kingma, Welling. An Introduction to Variational Autoencoders. Found. Trends ML, 2019"),
    ("goodfellow14", "Goodfellow et al. Generative Adversarial Nets. NIPS, 2014"),
    ("radford16", "Radford, Metz, Chintala. Unsupervised Representation Learning with DCGANs. ICLR, 2016"),
    ("arjovsky17", "Arjovsky, Bottou. Towards Principled Methods for Training GANs. ICLR, 2017"),
    ("goodfellow16", "Goodfellow. NIPS 2016 Tutorial: Generative Adversarial Networks. arXiv, 2016"),
    ("ioffe15", "Ioffe, Szegedy. Batch Normalization. ICML, 2015"),
    ("maas13", "Maas, Hannun, Ng. Rectifier Nonlinearities Improve Neural Network Acoustic Models. ICML, 2013"),
    ("adam15", "Kingma, Ba. Adam: A Method for Stochastic Optimization. ICLR, 2015"),
    ("heusel17", "Heusel et al. GANs Trained by a Two Time-Scale Update Rule (FID). NIPS, 2017"),
    ("szegedy16", "Szegedy et al. Rethinking the Inception Architecture for Computer Vision. CVPR, 2016"),
    ("chong20", "Chong, Forsyth. Effectively Unbiased FID and Inception Score. arXiv, 2020"),
    ("theis16", "Theis, van den Oord, Bethge. A Note on the Evaluation of Generative Models. ICLR, 2016"),
    ("dumoulin16", "Dumoulin, Visin. A Guide to Convolution Arithmetic for Deep Learning. arXiv, 2016"),
    ("lecun98", "LeCun, Bottou, Bengio, Haffner. Gradient-Based Learning Applied to Document Recognition. Proc. IEEE, 1998"),
    ("xiao17", "Xiao, Rasul, Vollgraf. Fashion-MNIST. arXiv, 2017"),
    ("liu15", "Liu, Luo, Wang, Tang. Deep Learning Face Attributes in the Wild (CelebA). ICCV, 2015"),
    ("mirza14", "Mirza, Osindero. Conditional Generative Adversarial Nets. arXiv, 2014"),
    ("kingma14b", "Kingma et al. Semi-Supervised Learning with Deep Generative Models. NIPS, 2014"),
    ("nalisnick19", "Nalisnick et al. Do Deep Generative Models Know What They Don't Know. ICLR, 2019"),
    ("burda16", "Burda, Grosse, Salakhutdinov. Importance Weighted Autoencoders. ICLR, 2016"),
    ("higgins17", "Higgins et al. beta-VAE: Learning Basic Visual Concepts. ICLR, 2017"),
    ("bowman16", "Bowman et al. Generating Sentences from a Continuous Space. CoNLL, 2016"),
    ("white16", "White. Sampling Generative Networks. arXiv, 2016"),
    ("kynk19", "Kynkäänniemi et al. Improved Precision and Recall Metric for Generative Models. NeurIPS, 2019"),
    ("kynk23", "Kynkäänniemi et al. The Role of ImageNet Classes in Fréchet Inception Distance. ICLR, 2023"),
    ("kingma21", "Kingma et al. Variational Diffusion Models. NeurIPS, 2021"),
    ("kingma23", "Kingma et al. Understanding Diffusion Objectives as the ELBO. arXiv, 2023"),
    ("liu22", "Liu et al. Flow Straight and Fast: Rectified Flow. arXiv, 2022"),
    ("alemi18", "Alemi et al. Fixing a Broken ELBO. ICML, 2018"),
    ("mescheder18", "Mescheder, Geiger, Nowozin. Which Training Methods for GANs do actually Converge? ICML, 2018"),
    ("naeem20", "Naeem et al. Reliable Fidelity and Diversity Metrics for Generative Models. ICML, 2020"),
    ("miyato18", "Miyato et al. Spectral Normalization for Generative Adversarial Networks. ICLR, 2018"),
    ("rybkin21", "Rybkin, Daniilidis, Levine. Simple and Effective VAE Training with Calibrated Decoders. ICML, 2021"),
]
_NUM = {k: i + 1 for i, (k, _) in enumerate(REFS)}
USED = set()


def cite(*keys):
    for k in keys:
        USED.add(k)
    return "[" + ", ".join(str(_NUM[k]) for k in keys) + "]"


def formula(html, fs=34):
    """Khối công thức viết bằng HTML (chỉ số trên, dưới), không cần tải KaTeX từ mạng; cỡ chữ co theo fit_up."""
    return (f'<div style="font-family:\'Times New Roman\',serif;font-size:calc({fs}px*var(--s,1));text-align:center;line-height:1.45;'
            f'margin:10px 0 14px 0">{html}</div>')


def _mean(vals):
    v = [x for x in vals if x is not None]
    return statistics.fmean(v) if v else None


def _cfg(row):
    try:
        c = json.loads(row.get("config_json") or "{}")
        return c if isinstance(c, dict) else {}
    except ValueError:
        return {}


# ------------------------------------------------------------------ 2 đến 11: động lực, mục tiêu, lý thuyết
def motivation_theory(d, goals_rows, recs, plan, pick, col, VN):
    d.slide("Ý tưởng năm 2014 vẫn nằm trong mô hình sinh 2026",
            tbl(["Ý tưởng gốc", "Còn thấy trong mô hình mới"],
                [[f"ELBO của VAE {cite('kingma14')}", f"Diffusion biến phân: hàm mục tiêu là một dạng ELBO {cite('kingma21', 'kingma23')}"],
                 ["Decoder biến nhiễu thành ảnh", f"Rectified flow học đường đi từ nhiễu tới dữ liệu {cite('liu22')}"],
                 [f"Đo ảnh sinh bằng FID {cite('heusel17')}", f"Vẫn là thước đo chuẩn, nhưng bị chỉ ra hạn chế {cite('kynk23')}"]], "dense")
            + callout("info", "Câu hỏi của nhóm", "Cùng decoder, cùng dữ liệu, cùng ngân sách: hàm mục tiêu nào cho ảnh tốt hơn, và vì sao."), "Động lực")
    ep = sorted({int(r["epochs"]) for r in plan.values() if r["experiment"] in ("E1", "E4")})
    seeds = sorted({int(r["seed"]) for r in plan.values() if r["experiment"] in ("E1", "E4")})
    t_ae = _mean(col(pick(recs, experiment="E1", model="AE"), "train_time_s"))
    t_gan = _mean(col(pick(recs, experiment="E4", model="DCGAN"), "train_time_s"))
    d.slide("MNIST giúp tách riêng tác động của hàm mục tiêu",
            tbl(["Giữ cố định", "Giá trị"],
                [["Kiến trúc", "Một decoder cho AE, VAE và bộ sinh của GAN"],
                 ["Dữ liệu", f"MNIST {cite('lecun98')}: 55 000 train, 5 000 val, 10 000 test, chia cố định"],
                 ["Ngân sách", f"{ep[0]} epoch, batch 128, seed {', '.join(map(str, seeds))}"],
                 ["Cách đo", "Cùng 10 000 ảnh sinh, cùng nhiễu, cùng bộ đặc trưng"]], "dense")
            + callout("info", "Vì sao chạy được nhiều lượt",
                      f"Một lượt AE hoặc VAE mất khoảng {VN(f'{t_ae:.0f}')} giây, một lượt GAN khoảng {VN(f'{t_gan:.0f}')} giây trên GPU T4." if t_ae and t_gan
                      else "Mô hình nhỏ nên chạy được ba seed cho mọi cấu hình."), "Động lực")
    d.slide("Năm mục tiêu đo được đặt trước khi chạy",
            tbl(["Mục tiêu", "Nội dung"], goals_rows, "dense")
            + callout("info", "Cách chấm", "Mỗi mục so trung bình 3 seed; đạt hay không do mã tính từ nhật ký.")
            + src("M1 đến M4 lấy từ giả thuyết của kế hoạch 22/11/2026; ngưỡng 20% của M5 đặt sau một lượt chạy thử."), "Động lực")
    d.slide("Autoencoder nén ảnh rồi dựng lại, không có prior",
            formula("x̂ = g<sub>θ</sub>(f<sub>φ</sub>(x)), &nbsp; L<sub>AE</sub> = − Σ<sub>i</sub> [x<sub>i</sub> log x̂<sub>i</sub> + (1 − x<sub>i</sub>) log(1 − x̂<sub>i</sub>)]")
            + formula("Sinh ảnh: z ∼ 𝒩(m, S), &nbsp; m và S khớp trên mã f<sub>φ</sub>(x) của tập huấn luyện", 30)
            + cols(callout("info", "Trong bài", "Encoder hai lớp Conv stride 2; decoder dùng chung với VAE và bộ sinh của GAN."),
                   callout("warn", "Hệ quả", "Không có prior trên z: muốn sinh ảnh phải khớp một Gaussian lên mã huấn luyện."))
            + src(f"Nguồn: Hinton, Salakhutdinov 2006 {cite('hinton06')}; Bengio và cộng sự 2013 {cite('bengio13')}."), "Lý thuyết", smax=1.6)
    d.slide("VAE cực đại một cận dưới của log-likelihood",
            formula("log p(x) = ELBO(x) + KL(q(z|x) ‖ p(z|x)) &nbsp; ≥ &nbsp; ELBO(x)", 32)
            + formula("ELBO = 𝔼<sub>q(z|x)</sub>[log p(x|z)] − KL(q(z|x) ‖ 𝒩(0, I))", 32)
            + formula("KL = −½ Σ<sub>j</sub> (1 + log σ<sub>j</sub><sup>2</sup> − μ<sub>j</sub><sup>2</sup> − σ<sub>j</sub><sup>2</sup>)", 30)
            + cols(callout("info", "Hàm mất mát", "Loss = BCE + KL = −ELBO. KL với posterior thật luôn ≥ 0 nên ELBO là cận dưới."),
                   callout("warn", "Cái giá", "KL kéo mã về 𝒩(0, I), giới hạn thông tin mã giữ về ảnh."))
            + src(f"Nguồn: Kingma, Welling 2014 {cite('kingma14')}; Kingma, Welling 2019 {cite('kingma19')}."), "Lý thuyết")
    d.slide("Đổi biến giúp gradient đi qua phép lấy mẫu",
            formula("z = μ + σ ⊙ ε, &nbsp; ε ∼ 𝒩(0, I) &nbsp; ⇒ &nbsp; ∂z/∂μ = 1, &nbsp; ∂z/∂σ = ε")
            + cols(callout("warn", "Lấy mẫu trực tiếp", "z ∼ 𝒩(μ, σ²) là nút ngẫu nhiên, không có đạo hàm theo μ và σ."),
                   callout("good", "Tách nhiễu ε ra", "z là hàm tất định của μ, σ, nên gradient chạy về encoder."))
            + callout("info", "Trong mã", "Hàm VAE.reparameterize; một kiểm thử xác nhận gradient tới μ và log σ² khác 0.")
            + src(f"Nguồn: Kingma, Welling 2014 {cite('kingma14')}; Rezende và cộng sự 2014 {cite('rezende14')}."), "Lý thuyết")
    d.slide("GAN tối ưu khi phân phối sinh trùng dữ liệu",
            formula("min<sub>G</sub> max<sub>D</sub> &nbsp; 𝔼<sub>x</sub>[log D(x)] + 𝔼<sub>z</sub>[log(1 − D(G(z)))]")
            + formula("D*(x) = p<sub>data</sub>(x) / (p<sub>data</sub>(x) + p<sub>g</sub>(x))", 32)
            + formula("V(D*, G) = −log 4 + 2·JSD(p<sub>data</sub> ‖ p<sub>g</sub>)", 32)
            + callout("info", "Ý nghĩa", "JSD nhỏ nhất bằng 0 khi p<sub>g</sub> = p<sub>data</sub>; khi đó D* = ½ ở mọi điểm.")
            + src(f"Nguồn: Goodfellow và cộng sự 2014 {cite('goodfellow14')}, Mệnh đề 1 và Định lý 1."), "Lý thuyết", smax=1.6)
    d.slide("Gradient của G tắt dần khi D thắng thế",
            formula("D(G(z)) → 0 &nbsp; ⇒ &nbsp; ∇<sub>θ</sub> log(1 − D(G(z))) → 0", 32)
            + formula("Thay bằng loss không bão hòa: &nbsp; min<sub>G</sub> − 𝔼<sub>z</sub>[log D(G(z))]", 32)
            + cols(callout("warn", "Vì sao bão hòa", "Khi phân phối thật và sinh gần như rời nhau, D tách được hoàn toàn và gradient của G biến mất."),
                   callout("info", "Trong mã", "G cực tiểu BCE(D(G(z)), 1) trên logit, đúng dạng không bão hòa."))
            + src(f"Nguồn: Goodfellow 2014 {cite('goodfellow14')}; Arjovsky, Bottou 2017 {cite('arjovsky17')}; Goodfellow 2016 {cite('goodfellow16')}."), "Lý thuyết")
    d.slide("BatchNorm và LeakyReLU giữ gradient ổn định",
            formula("BN(h) = γ · (h − μ<sub>B</sub>) / √(σ<sub>B</sub><sup>2</sup> + ϵ) + β", 32)
            + formula("LeakyReLU(h) = max(h, 0,2 · h)", 32)
            + cols(callout("info", "Công thức DCGAN", "BatchNorm ở G và D, LeakyReLU 0,2 ở D, Adam tốc độ 2·10⁻⁴, β₁ = 0,5."),
                   callout("warn", "Nhóm kiểm lại", "Biến thể bỏ BatchNorm đo trực tiếp vai trò này (mục tiêu M5)."))
            + src(f"Nguồn: Ioffe, Szegedy 2015 {cite('ioffe15')}; Maas và cộng sự 2013 {cite('maas13')}; Radford 2016 {cite('radford16')}; Kingma, Ba 2015 {cite('adam15')}."), "Lý thuyết", smax=1.6)
    d.slide("FID so hai đám mây đặc trưng bằng Gaussian",
            formula("FD = ‖μ<sub>1</sub> − μ<sub>2</sub>‖<sup>2</sup> + Tr(Σ<sub>1</sub> + Σ<sub>2</sub> − 2(Σ<sub>1</sub>Σ<sub>2</sub>)<sup>1/2</sup>)")
            + callout("info", "Hai bộ đặc trưng", "FID: Inception-v3, 2048 chiều. FD-MNIST: bộ phân loại tự huấn luyện, 128 chiều. Nhỏ hơn là tốt hơn.")
            + callout("warn", "Hạn chế", f"FID thiên lệch theo số mẫu và có thể bám theo lớp ImageNet {cite('chong20', 'kynk23')}; nhóm dùng cùng 10 000 ảnh và đo thêm FD-MNIST.")
            + src(f"Nguồn: Heusel 2017 {cite('heusel17')}; Szegedy 2016 {cite('szegedy16')}; Theis 2016 {cite('theis16')}."), "Lý thuyết")


# ------------------------------------------------------------------ phương pháp
def architecture_slide(d, diagram_svg, rows):
    par = {}
    for r in rows:
        c = _cfg(r)
        if r["run_id"] == "E1-AE-z32-s0" and "n_params" in c:
            par["AE"] = c["n_params"]
        if r["run_id"] == "E1-VAE-z32-s0" and "n_params" in c:
            par["VAE"] = c["n_params"]
        if r["run_id"] == "E4-DCGAN-z32-baseline-s0" and "n_params_g" in c:
            par["G"], par["D"] = c["n_params_g"], c["n_params_d"]
    th = lambda n: f"{int(n):,}".replace(",", " ")                       # noqa: E731
    p = (f"Số tham số ở z = 32: AE {th(par['AE'])}, VAE {th(par['VAE'])}, G {th(par['G'])}, D {th(par['D'])}. "
         if len(par) == 4 else "")
    d.slide("Ba mô hình dùng chung một decoder",
            diagram_svg
            + formula("Conv: (H + 2p − k)/s + 1 = (28 + 2 − 4)/2 + 1 = 14; &nbsp; ConvT: (H − 1)s − 2p + k = (7 − 1)·2 − 2 + 4 = 14", 24)
            + src(p + f"Công thức kích thước theo Dumoulin, Visin 2016 {cite('dumoulin16')}."), "Phương pháp")


def method_slides(d, rows):
    vae = ("VAE, mỗi batch x:\n μ, log σ² ← Enc(x)\n z ← μ + σ ⊙ ε\n L ← BCE(Dec(z), x) + KL\n Adam: cập nhật Enc, Dec")
    gan = ("GAN, mỗi batch x:\n x̃ ← G(z), z ∼ 𝒩(0, I)\n L_D ← BCE(D(x),1) + BCE(D(x̃),0)\n Adam: cập nhật D\n L_G ← BCE(D(G(z)),1); cập nhật G")
    d.slide("Mỗi bước VAE một cập nhật, GAN hai cập nhật",
            cols(code(vae), code(gan), "1fr 1.3fr")
            + callout("info", "Một lượt", "30 epoch × 429 batch; mọi lượt ghi một dòng nhật ký, kể cả lượt lỗi.")
            + callout("warn", "Khác biệt chính", "VAE cực tiểu một hàm mất mát; GAN luân phiên hai bài toán ngược chiều nên dễ dao động.")
            + src(f"Gõ lại theo Kingma, Welling 2014 {cite('kingma14')}, Algorithm 1 và Goodfellow 2014 {cite('goodfellow14')}, Algorithm 1; "
                  "mã: src/ae_vae/train.py, src/gan/train.py."), "Phương pháp", smax=1.25)
    acc = None
    for r in rows:
        c = _cfg(r)
        if r["dataset"] == "MNIST" and c.get("classifier_test_acc"):
            acc = float(c["classifier_test_acc"])
            break
    d.slide("Năm thước đo phụ đi cùng FID",
            tbl(["Thước đo", "Đo điều gì"],
                [["FD-MNIST", "Fréchet trên đặc trưng của bộ phân loại" + (f" (độ chính xác test {acc:.4f})".replace(".", ",") if acc else "")],
                 ["Histogram nhãn", "Số lớp có mặt, entropy: phát hiện mode collapse"],
                 ["Độ tin cậy nội suy", "Xác suất lớp lớn nhất dọc 10 bước, 8 cặp ảnh"],
                 ["cond_acc", "Tỉ lệ ảnh sinh theo nhãn y được phân loại đúng y"],
                 ["AUROC", "Sai số tái tạo làm điểm bất thường; 0,5 là đoán ngẫu nhiên"]], "dense")
            + src(f"Nguồn: Theis 2016 {cite('theis16')}; Nalisnick 2019 {cite('nalisnick19')}; cách tính ở src/eval/ của kho mã."), "Phương pháp", smax=1.6)


def hyperparam_slides(d, plan):
    """Hai slide siêu tham số: cấu hình chính (đặt trước theo bài gốc) và kế hoạch khảo sát E9 (đếm lượt từ kế hoạch)."""
    d.slide("Siêu tham số đặt trước theo bài gốc",
            tbl(["Tham số", "Giá trị", "Vì sao"],
                [["AE, VAE", "Adam, lr 10⁻³, batch 128", "Mặc định của Adam"],
                 ["GAN", "Adam, lr 2·10⁻⁴, β₁ = 0,5", "DCGAN: lr 10⁻³ quá lớn, β₁ = 0,9 dao động"],
                 ["Số epoch", "30 cho cả ba họ", "VAE gần hội tụ; AE còn giảm khoảng 4%"],
                 ["Trọng số KL β", "1", "Loss bằng đúng −ELBO"],
                 ["Đo FID", "10 000 ảnh, cùng nhiễu", "FID lệch theo số mẫu"]], "dense")
            + callout("info", "Nguyên tắc", "Chốt trước mọi lượt chạy; tập test chỉ để báo cáo, không dùng để chỉnh.")
            + src(f"Nguồn: Kingma, Ba {cite('adam15')}; Radford et al. {cite('radford16')}; Higgins et al. {cite('higgins17')}; "
                  f"Chong, Forsyth {cite('chong20')}. Bảng đủ: docs/sieu-tham-so.md."), "Phương pháp", smax=1.3)
    cnt = {}
    for r in plan.values():
        if r["experiment"] == "E9":
            who = r["ghi_chu"].split(";")[0].strip()
            cnt[who] = cnt.get(who, 0) + 1
    rows = [["Trần Hoàng Long", "VAE, AE: lr, batch, β, AdamW, SGD, RMSprop", cnt.get("Long", 0)],
            ["Đào Duy Tân", "GAN: lr, β₁, TTUR, batch, RMSprop, z = 100", cnt.get("Tân", 0)],
            ["Trương Tuấn Nghĩa", "60 epoch và lịch cosine cho AE, VAE, GAN", cnt.get("Nghĩa", 0)],
            ["Nguyễn Thu Tươi", "Bất thường với z = 8, 128; FID theo số ảnh", cnt.get("Tươi", 0)]]
    d.slide(f"Khảo sát {sum(cnt.values())} lượt, chọn theo tập kiểm định",
            tbl(["Người", "Đổi một tham số mỗi lượt", "Số lượt"], [[a, b, str(c)] for a, b, c in rows], "dense")
            + callout("warn", "Giới hạn", "Đổi từng tham số quanh cấu hình gốc, ba seed; cách này không đo được tương tác giữa các tham số.")
            + src(f"Phân công theo kế hoạch; đã chạy đủ {sum(cnt.values())} lượt, kết quả ở mục 3.3 và Phụ lục F của báo cáo. TTUR theo Heusel et al. {cite('heusel17')}."),
            "Phương pháp", smax=1.3)


# ------------------------------------------------------------------ kết quả bổ sung
def latent_map_slide(d, results, imgdir):
    p = os.path.join(results, "E2", "latent_map_z2_s0.png")
    if not os.path.exists(p):
        return
    shutil.copyfile(p, os.path.join(imgdir, "latent_map.png"))
    d.slide("Ở z = 2, mã VAE gọn quanh gốc hơn mã AE",
            img("latent_map.png", 680)
            + callout("info", "Cách đọc", "Mỗi điểm là một ảnh test ở z = 2, tô theo chữ số. KL kéo mã của VAE về quanh gốc tọa độ.")
            + src("Seed 0, 5 000 ảnh test; hình do src/ae_vae/latent.py sinh."), "Kết quả")


def label_hist_slide(d, recs, pick, imgdir, VN):
    variants = [("baseline", "baseline"), ("no_bn", "bỏ BN"), ("lr_d_1e-3", "lr D 10⁻³"), ("label_smooth_0.9", "nhãn 0,9")]
    hs = {v: [r["hist"] for r in pick(recs, experiment="E4", variant=v) if r["hist"]] for v, _ in variants}
    if not any(hs.values()):
        return
    fig, axes = C.new_fig("two", ncols=4, sharey=True)
    share = {}
    for ax, (v, name) in zip(axes, variants):
        if hs[v]:
            tot = [sum(h[i] for h in hs[v]) for i in range(10)]
            s = [x / sum(tot) for x in tot]
            share[v] = s
            ax.bar(range(10), s, color=C.NAVY)
            ax.axhline(0.1, color=C.GRAY, ls="--", lw=1)
        ax.set_title(name)
        ax.set_xticks(range(0, 10, 3))
    axes[0].set_ylabel("tỉ lệ ảnh sinh")
    axes[0].yaxis.set_major_formatter(C.vn_axis)
    C.save(fig, os.path.join(imgdir, "label_hist.png"))
    n_min = min((min(int(r["n_classes"]) for r in pick(recs, experiment="E4", variant=v) if r["n_classes"] is not None) for v, _ in variants if hs[v]), default=None)
    t = "Cả bốn biến thể GAN sinh đủ 10 chữ số" if n_min == 10 else "Một số biến thể GAN thiếu chữ số"
    b, nb = share.get("baseline"), share.get("no_bn")
    info = (f"Tỉ lệ mỗi lớp: baseline {VN(f'{min(b)*100:.1f}')}% đến {VN(f'{max(b)*100:.1f}')}%, bỏ BatchNorm "
            f"{VN(f'{min(nb)*100:.1f}')}% đến {VN(f'{max(nb)*100:.1f}')}%.") if b and nb else "Phân bố nhãn gộp ba seed."
    d.slide(t, img("label_hist.png", 1080) + callout("info", "Không thấy mode collapse", info)
            + src("Gộp ba seed, 10 000 ảnh mỗi lượt; đường đứt là 10% nếu đều. Bộ phân loại có sai số riêng."), "Kết quả")


def extension_slides(d, recs, pick, col, results, imgdir, VN, FMT):
    fe = {m: _mean(col(pick(recs, experiment="E5", model=m), "fid")) for m in ("AE", "VAE", "DCGAN")}
    fd = {m: _mean(col(pick(recs, experiment="E5", model=m), "fid_clf")) for m in ("AE", "VAE", "DCGAN")}
    c6 = {m: col(pick(recs, experiment="E6", model=m), "fid") for m in ("VAE", "DCGAN")}
    if None not in fe.values():
        rows = [["Fashion-MNIST, AE", FMT(col(pick(recs, experiment="E5", model="AE"), "fid")), FMT(col(pick(recs, experiment="E5", model="AE"), "fid_clf"))],
                ["Fashion-MNIST, VAE", FMT(col(pick(recs, experiment="E5", model="VAE"), "fid")), FMT(col(pick(recs, experiment="E5", model="VAE"), "fid_clf"))],
                ["Fashion-MNIST, GAN", FMT(col(pick(recs, experiment="E5", model="DCGAN"), "fid")), FMT(col(pick(recs, experiment="E5", model="DCGAN"), "fid_clf"))]]
        if c6["VAE"] and c6["DCGAN"]:
            rows += [["CelebA 64×64, VAE (1 seed)", FMT(c6["VAE"]), "không có"], ["CelebA 64×64, GAN (1 seed)", FMT(c6["DCGAN"]), "không có"]]
        gan_low = fe["DCGAN"] < min(fe["AE"], fe["VAE"]) and (not c6["DCGAN"] or c6["DCGAN"][0] < c6["VAE"][0])
        rev = fe["VAE"] < fe["AE"] and fd["AE"] < fd["VAE"]
        d.slide("GAN vẫn có FID thấp nhất khi đổi bộ dữ liệu" if gan_low else "Kết quả trên Fashion-MNIST và CelebA",
                tbl(["Dữ liệu, mô hình", "FID", "FD"], rows, "dense")
                + (callout("warn", "Hai thước đo xếp ngược", "Trên Fashion-MNIST, FID cho VAE tốt hơn AE còn FD cho AE tốt hơn VAE; nhóm báo cáo cả hai.") if rev else "")
                + src(f"Nguồn dữ liệu: Xiao 2017 {cite('xiao17')}; Liu 2015 {cite('liu15')}. Ảnh CelebA ở slide sau là ảnh do mô hình sinh, không phải ảnh dữ liệu."), "Mở rộng")
    au = {int(r["variant"].split("_")[-1]): r["auroc"] for r in pick(recs, experiment="E7") if r["auroc"] is not None}
    if au:
        fig, ax = C.new_fig((9.8, 3.4))
        ds = sorted(au)
        ax.bar(ds, [au[k] for k in ds], color=[C.RED if au[k] < 0.5 else C.NAVY for k in ds])
        ax.axhline(0.5, color=C.GRAY, ls="--", lw=1.2)
        ax.set_xticks(ds)
        ax.set_xlabel("chữ số bị loại khỏi tập huấn luyện")
        ax.set_ylabel("AUROC")
        ax.yaxis.set_major_formatter(C.vn_axis)
        C.save(fig, os.path.join(imgdir, "auroc.png"))
        # Bản hẹp cho slide bảo vệ ghép E7 với E8 (đặt cạnh lưới ảnh CVAE, CGAN), chữ giữ cỡ gốc
        fig, ax = C.new_fig((6.0, 3.6))
        ax.bar(ds, [au[k] for k in ds], color=[C.RED if au[k] < 0.5 else C.NAVY for k in ds])
        ax.axhline(0.5, color=C.GRAY, ls="--", lw=1.2)
        ax.set_xticks(ds)
        ax.set_xlabel("chữ số bị loại khi huấn luyện")
        ax.set_ylabel("AUROC")
        ax.yaxis.set_major_formatter(C.vn_axis)
        C.save(fig, os.path.join(imgdir, "auroc_nho.png"))
        low =sorted(k for k in au if au[k] < 0.5)
        t = (f"Chữ số {low[0]} có AUROC {VN(f'{au[low[0]]:.3f}')}, dưới mức ngẫu nhiên" if len(low) == 1
             else "AUROC phát hiện bất thường dao động theo chữ số")
        d.slide(t, img("auroc.png", 980)
                + callout("info", "Trung bình mười chữ số", f"AUROC {FMT(list(au.values()))} (độ lệch giữa các chữ số). Chữ số lạ đơn giản có thể được tái tạo tốt hơn chữ số quen.")
                + src(f"AE z = 32 huấn luyện trên chín chữ số, điểm bất thường là sai số tái tạo. Hiện tượng tương tự: Nalisnick 2019 {cite('nalisnick19')}."), "Mở rộng")
    acc = {m: col(pick(recs, experiment="E8", model=m), "cond_acc") for m in ("CVAE", "CGAN")}
    fid = {m: col(pick(recs, experiment="E8", model=m), "fid") for m in ("CVAE", "CGAN")}
    grids = [(m, os.path.join(results, f"E8-{m}-z32-s0", "samples_epoch30.png")) for m in ("CVAE", "CGAN")]
    if acc["CGAN"] and acc["CVAE"] and all(os.path.exists(p) for _, p in grids):
        import matplotlib.image as mpimg
        fig, axes = C.new_fig((9.6, 3.8), ncols=2)
        for ax, (m, p) in zip(axes, grids):
            ax.imshow(mpimg.imread(p))
            ax.axis("off")
        C.save(fig, os.path.join(imgdir, "cond_grids.png"))
        # Bản gọn cho slide bảo vệ ghép E7 với E8: hai lưới sát nhau, có nhãn
        fig, axes = C.new_fig((5.6, 3.2), ncols=2)
        for ax, (m, p) in zip(axes, grids):
            ax.imshow(mpimg.imread(p))
            ax.set_title(m)
            ax.axis("off")
        C.save(fig, os.path.join(imgdir, "cond_grids_gon.png"))
        pct = acc["CGAN"][0] * 100
        t = f"CGAN sinh đúng chữ số yêu cầu ở {VN(f'{pct:.2f}')}% ảnh" if acc["CGAN"][0] > acc["CVAE"][0] else "Hai mô hình có nhãn sinh đúng chữ số yêu cầu"
        d.slide(t, img("cond_grids.png", 960)
                + callout("info", "Một seed theo kế hoạch",
                          f"cond_acc: CVAE {VN(f'{acc['CVAE'][0]:.4f}')}, CGAN {VN(f'{acc['CGAN'][0]:.4f}')}. FID: CVAE {VN(f'{fid['CVAE'][0]:.1f}')}, CGAN {VN(f'{fid['CGAN'][0]:.1f}')}.")
                + src(f"Mỗi hàng một chữ số, epoch 30. Nguồn: Mirza, Osindero 2014 {cite('mirza14')}; Kingma và cộng sự 2014 {cite('kingma14b')}."), "Mở rộng")


# ------------------------------------------------------------------ hướng nghiên cứu (đề xuất, chưa làm)
def research(d, recs, pick, col, VN):
    au = _mean(col(pick(recs, experiment="E1", model="VAE", latent_dim=128), "active_units"))
    kl32 = _mean(col(pick(recs, experiment="E1", model="VAE", latent_dim=32), "kl"))
    a1 = [r["auroc"] for r in pick(recs, experiment="E7") if r["variant"] == "heldout_1"]
    fe = {m: _mean(col(pick(recs, experiment="E5", model=m), "fid")) for m in ("AE", "VAE")}
    fd = {m: _mean(col(pick(recs, experiment="E5", model=m), "fid_clf")) for m in ("AE", "VAE")}
    rev = None not in (*fe.values(), *fd.values()) and fe["VAE"] < fe["AE"] and fd["AE"] < fd["VAE"]
    rows = [["Nội suy cầu thay nội suy tuyến tính", "VAE không nội suy mượt hơn AE (M3)"],
            ["β-VAE, KL annealing, đo chiều hoạt động", f"VAE chỉ dùng {VN(f'{au:.1f}')} trên 128 chiều ở z = 128" if au else "VAE dừng giảm sai số từ z = 32"],
            ["Precision, recall, đặc trưng hiện đại", "FID và FD xếp AE, VAE ngược nhau (Fashion-MNIST)" if rev else "Hai thước đo cần đối chiếu"],
            ["Diffusion, flow trên cùng decoder", "GAN cho FID thấp nhất trong ba họ (M4)"],
            ["Bất thường bằng tỉ số likelihood", f"Chữ số 1 có AUROC {VN(f'{a1[0]:.3f}')}" if a1 else "AUROC dao động theo chữ số"]]
    d.slide("Năm hướng nối tiếp từ chính kết quả của nhóm",
            tbl(["Hướng (đề xuất, chưa làm)", "Xuất phát từ kết quả đo"], rows, "dense")
            + src(f"Nguồn: White {cite('white16')}; Higgins {cite('higgins17')}; Kynkäänniemi {cite('kynk19', 'kynk23')}; Kingma {cite('kingma21')}; Nalisnick {cite('nalisnick19')}."), "Hướng nghiên cứu")
    d.slide("Kiểm giả thuyết KL bằng β-VAE và nội suy cầu",
            tbl(["Mục", "Nội dung"],
                [["Giả thuyết", "Hệ số KL nhỏ hơn giữ thêm chiều hoạt động, giảm sai số; trung điểm của hai mã chuẩn có chuẩn khoảng √(d/2), lệch khỏi vùng prior"],
                 ["Thí nghiệm", "β ∈ {0,25; 0,5; 1; 2; 4} và KL annealing, z ∈ {32, 128}, 3 seed; nội suy tuyến tính so với nội suy cầu"],
                 ["Thước đo", "recon_mse, KL, chiều hoạt động, FID, độ tin cậy dọc đường nội suy"],
                 ["Rủi ro", "β nhỏ đưa VAE về gần AE và mất khả năng sinh; phải đo FID song song"]], "dense")
            + src((f"Gốc: KL của VAE ở z = 32 là {VN(f'{kl32:.1f}')} nat mỗi ảnh. " if kl32 else "")
                  + f"Nguồn: Higgins {cite('higgins17')}; Bowman {cite('bowman16')}; Burda {cite('burda16')}; White {cite('white16')}."), "Hướng nghiên cứu")
    d.slide("So ba họ với diffusion trên cùng một decoder",
            tbl(["Mục", "Nội dung"],
                [["Giả thuyết", "Diffusion hoặc flow cho FID thấp hơn GAN ở cùng số tham số, đổi lại lấy mẫu chậm hơn"],
                 ["Thí nghiệm", "Dùng decoder hiện có làm mạng khử nhiễu theo thời gian t; 30 epoch, 3 seed, MNIST và Fashion-MNIST"],
                 ["Thước đo", "FID, precision và recall, số bước lấy mẫu, thời gian GPU"],
                 ["Rủi ro", "Decoder nhỏ có thể chưa đủ để khử nhiễu; cần thêm mã hóa thời gian và kết nối tắt"]], "dense")
            + src(f"Nguồn: Kingma 2021, 2023 {cite('kingma21', 'kingma23')}; Liu 2022 {cite('liu22')}; Kynkäänniemi 2019, 2023 {cite('kynk19', 'kynk23')}."), "Hướng nghiên cứu")
    d.slide("Đo lại bằng precision, recall và tỉ số likelihood",
            tbl(["Mục", "Nội dung"],
                [["Giả thuyết", "FID gộp độ nét và độ phủ làm một số; tách ra sẽ giải thích vì sao hai thước đo xếp AE, VAE ngược nhau"],
                 ["Thí nghiệm", "Precision và recall trên đặc trưng Inception và bộ phân loại; điểm bất thường chia cho độ phức tạp ảnh"],
                 ["Thước đo", "Precision, recall, AUROC theo từng chữ số"],
                 ["Rủi ro", "Kết quả phụ thuộc số láng giềng k; phải cố định k và số mẫu trước"]], "dense")
            + src(f"Nguồn: Kynkäänniemi 2019, 2023 {cite('kynk19', 'kynk23')}; Theis 2016 {cite('theis16')}; Nalisnick 2019 {cite('nalisnick19')}."), "Hướng nghiên cứu")


def references(d):
    unused = [k for k, _ in REFS if k not in USED]
    if unused:
        print("CẢNH BÁO: tài liệu chưa được trích trên slide nào:", ", ".join(unused))
    n = 4
    size = (len(REFS) + n - 1) // n
    for k in range(n):
        part = REFS[k * size:(k + 1) * size]
        d.slide(f"Tài liệu tham khảo ({k + 1}/{n})", tbl(["#", "Trích dẫn"], [[f"[{k * size + i + 1}]", r] for i, (_, r) in enumerate(part)], "refs"), "Tài liệu")

# Sơ đồ draw.io (docs/so-do/png, sinh bằng docs/so-do/src/gen_pages.py từ chính các lớp trong src/)
DIAGRAMS = {
    "H2": ("H2_encoder_decoder.png", "Encoder nén 28×28 về 7×7, decoder dựng ngược lại",
           "Kích thước tensor và số tham số trong hình do mã chạy thử các lớp của src/ae_vae/models.py."),
    "H3": ("H3_dcgan.png", "G là decoder cộng tanh; D chấm thật hay giả bằng một logit",
           "Khởi tạo và tối ưu theo Radford 2016; loss BCE-with-logits, G dùng dạng không bão hòa."),
    "H5": ("H5_do_chat_luong.png", "FID và FD-MNIST khác nhau ở bộ đặc trưng",
           "Cùng 10 000 ảnh sinh, seed 777 cho mọi mô hình; thống kê ảnh thật lưu cache."),
    "H4": ("H4_cvae_cgan.png", "Nhãn vào CVAE và CGAN bằng one-hot và 10 kênh ảnh",
           "Ghép one-hot(y) vào z; ghép 10 kênh hằng vào ảnh ở encoder của CVAE và ở D của CGAN."),
    "H6": ("H6_uml_lop.png", "Phụ lục: sơ đồ lớp UML của mã mô hình",
           "AE, VAE chứa Encoder và Decoder; Generator dùng lại Decoder; CVAE kế thừa VAE."),
    "H7": ("H7_luong_chay.png", "Phụ lục: một lệnh chạy đi tới bảng trong báo cáo thế nào",
           "Mọi số trong báo cáo, slide đọc lại từ nhật ký; merge_logs từ chối khi hai lần chạy lệch số."),
}


def diagram_slides(d, imgdir, keys, sect, repo):
    """Mỗi sơ đồ một slide. Ảnh lấy từ docs/so-do/png của kho mã; thiếu ảnh thì bỏ qua."""
    for k in keys:
        name, title, note = DIAGRAMS[k]
        p = os.path.join(repo, "docs", "so-do", "png", name)
        if not os.path.exists(p):
            continue
        # Cắt thanh tiêu đề, phụ đề và chú giải của trang A4 (slide đã có tiêu đề) để hình to hơn trong khung 16:9
        from PIL import Image
        im = Image.open(p)
        h = im.height
        im = im.crop((0, round(h * 96 / 827), im.width, round(h * 784 / 827)))
        # cắt lề trắng còn lại để sơ đồ chiếm hết khung (chữ trong hình to nhất có thể)
        from PIL import ImageChops
        rgb = im.convert("RGB")
        box = ImageChops.difference(rgb, Image.new("RGB", rgb.size, (255, 255, 255))).getbbox()
        if box:
            pad = 12
            im = im.crop((max(box[0] - pad, 0), max(box[1] - pad, 0), min(box[2] + pad, im.width), min(box[3] + pad, im.height)))
        im.save(os.path.join(imgdir, name))
        w = int(min(1140, 520 * im.width / im.height))
        d.slide(title, img(name, w) + src(note + " Nguồn draw.io: docs/so-do/."), sect)

