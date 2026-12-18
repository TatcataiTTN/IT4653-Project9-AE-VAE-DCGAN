# -*- coding: utf-8 -*-
"""Sinh 7 sơ đồ draw.io (A4 ngang) về mô hình và mã nguồn của BTL Đề tài 9.
Mọi kích thước tensor và số tham số đọc từ model_info.json, do model_info.py chạy thử chính các lớp trong src/ (không gõ tay).
Chạy (từ docs/so-do/src):  python3 model_info.py ../../..  &&  python3 gen_pages.py  &&  sh export_all.sh
"""
import json
import os

from lib import FONT, FS, PAL, Page, cards, esc, write

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, ".."))
I = json.load(open(os.path.join(HERE, "model_info.json"), encoding="utf-8"))
P = I["params"]


def nf(n):
    """Số nguyên có dấu cách nghìn: 339521 -> '339 521'."""
    return f"{n:,}".replace(",", " ")


def shp(s):
    return " × ".join(str(v) for v in s)


def shc(s):
    """Dạng gọn không dấu cách (dùng trong ô hẹp): 64×14×14."""
    return "×".join(str(v) for v in s)


# Chú giải riêng cho sơ đồ mô hình: mỗi màu một vai trò, giống nhau ở cả bộ
LEG_MODEL = [("blue", "tensor, dữ liệu"), ("yellow", "lớp có tham số"), ("green", "phép không tham số"),
             ("purple", "đầu ra"), ("orange", "mất mát, ghi chú"), ("grey", "dùng chung")]
LEG_CODE = [("blue", "dữ liệu, tệp"), ("yellow", "lớp, hàm xử lý"), ("green", "kết quả"),
            ("purple", "lệnh, đầu ra cuối"), ("orange", "ghi chú"), ("grey", "lớp cha, dùng chung")]


def legend(p, items):
    """Thay chú giải mặc định của lib bằng danh sách riêng (một hàng ở đáy trang)."""
    p.show_legend = False
    colw = (p.W - 48) / len(items)
    y = p.H - 36
    for k, (role, lab) in enumerate(items):
        f, st, _, _ = PAL[role]
        x = 24 + k * colw
        p.add("", f"rounded=1;fillColor={f};strokeColor={st};", x, y + 6, 22, 14)
        p.text(x + 28, y, colw - 34, 26, lab, 13, "#555555", "left")


def frame(p, x, y, w, h, label, color="#6B7785"):
    """Khung nét đứt không nền, nhãn ở mép trên (đánh dấu phần dùng chung)."""
    p.add("", f"rounded=1;arcSize=6;fillColor=none;strokeColor={color};strokeWidth=2;dashed=1;dashPattern=8 5;", x, y, w, h)
    if label:
        p.text(x, y - 30, w, 28, label, 14, color, "center", bold=True)


def mono(p, x, y, w, h, text, role="white", size=13, align="left"):
    f, s, tc, _ = PAL[role]
    st = (f"rounded=0;whiteSpace=wrap;html=1;fillColor={f};strokeColor={s};strokeWidth=1.4;fontSize={round(size * FS)};"
          f"fontFamily=Courier New;fontColor={tc};align={align};verticalAlign=top;spacingLeft=8;spacingTop=4;")
    return p.add(text, st, x, y, w, h)


# --------------------------------------------------------------------------------------------- H1
def h1():
    p = Page("H1", "Sơ đồ 1. Ba họ mô hình, một decoder: AE, VAE, DCGAN chỉ khác hàm mục tiêu",
             "Cùng kiến trúc ảnh 1 × 28 × 28, z = 32. Cột tô xám là cùng một lớp Decoder trong mã (src/ae_vae/models.py).", w=1169).a4(True)
    W, G, X0 = 150, 22, 130
    cx = [X0 + i * (W + G) for i in range(6)]
    H, S = 92, 15
    yA, yV, yG = 150, 330, 510
    frame(p, cx[4] - 9, yA - 12, W + 18, yG + H - yA + 24, "")
    p.text(cx[4] - 150, yA - 46, W + 300, 28, f"Decoder dùng chung: {nf(P['dec'])} tham số", 14, "#4B5563", bold=True)
    for y, lab, role in ((yA, "AE", "blue"), (yV, "VAE", "purple"), (yG, "DCGAN", "red")):
        p.bar(24, y, 92, H, lab, 15, PAL[role][3])
    # AE
    a1 = p.box(cx[0], yA, W, H, "ảnh x\n1 × 28 × 28", "blue", S)
    a2 = p.box(cx[1], yA, W, H, "Encoder\n2 Conv + ReLU", "yellow", S)
    a3 = p.box(cx[2], yA, W, H, "z = μ(x)\n32 chiều", "blue", S)
    a5 = p.box(cx[4], yA, W, H, "Decoder\n+ sigmoid", "grey", S)
    a6 = p.box(cx[5], yA, W, H, "BCE(x̂, x)\ncộng 784 pixel", "orange", 14)
    p.arrow(a1, a2); p.arrow(a2, a3); p.arrow(a3, a5); p.arrow(a5, a6)
    # VAE
    v1 = p.box(cx[0], yV, W, H, "ảnh x\n1 × 28 × 28", "blue", S)
    v2 = p.box(cx[1], yV, W, H, "Encoder\nhai đầu Linear", "yellow", S)
    v3 = p.box(cx[2], yV, W, H, "μ, log σ²\n2 × 32", "blue", S)
    v4 = p.box(cx[3], yV, W, H, "z = μ + σ ⊙ ε\nε ~ N(0, I)", "green", S)
    v5 = p.box(cx[4], yV, W, H, "Decoder\n+ sigmoid", "grey", S)
    v6 = p.box(cx[5], yV, W, H, "BCE(x̂, x)\n+ KL(q ‖ p)\np = N(0, I)", "orange", 14)
    p.arrow(v1, v2); p.arrow(v2, v3); p.arrow(v3, v4); p.arrow(v4, v5); p.arrow(v5, v6)
    # DCGAN
    g4 = p.box(cx[3], yG, W, H, "z ~ N(0, I)\n32 chiều", "blue", S)
    g5 = p.box(cx[4], yG, W, H, "Generator\n= Decoder\n+ tanh", "grey", S)
    g6 = p.box(cx[5], yG, W, H, "Discriminator\n→ 1 logit", "yellow", S)
    gr = p.box(cx[5], yG + H + 50, W, 72, "ảnh thật x\nvề [−1, 1]", "blue", S)
    p.arrow(g4, g5); p.arrow(g5, g6); p.arrow(gr, g6)
    cards(p, X0, yG, 3 * W + 2 * G, [("Hàm mất mát của GAN (BCE với logit)",
          "D: BCE(D(x), 1) + BCE(D(G(z)), 0)\nG: BCE(D(G(z)), 1), dạng không bão hòa", "orange")], size=14)
    cards(p, X0, yG + H + 50, 3 * W + 2 * G, [("Số tham số (z = 32, chạy thử bằng mã)",
          f"AE {nf(P['AE'])}  ·  VAE {nf(P['VAE'])}  ·  G {nf(P['G'])}  ·  D {nf(P['D'])}", "grey")], size=14)
    legend(p, LEG_MODEL)
    return p


# --------------------------------------------------------------------------------------------- H2
def h2():
    e, d = I["encoder"], I["decoder"]
    conv1, conv2, flat = e["conv"][0], e["conv"][2], e["conv"][4]
    bn0, ct1, bn1, ct2 = d["net"][0], d["net"][2], d["net"][3], d["net"][5]
    p = Page("H2", "Sơ đồ 2. Encoder và decoder từng lớp (MNIST, z = 32)",
             "Kích thước tensor (bỏ chiều batch) và số tham số lấy bằng cách chạy thử chính các lớp trong src/ae_vae/models.py.", w=1169).a4(True)
    # Encoder
    p.bar(40, 108, 1086, 36, f"Encoder: AE {nf(P['AE_enc'])} tham số, VAE {nf(P['VAE_enc'])} (thêm đầu log σ²)", 16, PAL["yellow"][3])
    W, G, Y, H = 190, 34, 172, 124
    xs = [40 + i * (W + G) for i in range(5)]
    b = [p.box(xs[0], Y, W, H, f"ảnh x\n{shp([1, 28, 28])}\ngiá trị trong [0, 1]", "blue"),
         p.box(xs[1], Y, W, H, f"Conv 4×4, s2, p1\n+ ReLU\n→ {shc(conv1['shape'])}\n{nf(conv1['params'])} tham số", "yellow"),
         p.box(xs[2], Y, W, H, f"Conv 4×4, s2, p1\n+ ReLU\n→ {shc(conv2['shape'])}\n{nf(conv2['params'])} tham số", "yellow"),
         p.box(xs[3], Y, W, H, f"Flatten\n→ {flat['shape'][0]}\n0 tham số", "green")]
    mu = p.box(xs[4], Y - 2, W, 58, f"Linear → μ ({e['mu']['shape'][0]})\n{nf(e['mu']['params'])} tham số", "yellow", 14)
    lv = p.box(xs[4], Y + 68, W, 58, f"Linear → log σ² ({e['logvar']['shape'][0]})\nchỉ VAE: {nf(e['logvar']['params'])}", "purple", 14)
    for a, c in zip(b, b[1:]):
        p.arrow(a, c)
    p.arrow(b[3], mu, exit=(1, 0.3), entry=(0, 0.5)); p.arrow(b[3], lv, exit=(1, 0.7), entry=(0, 0.5))
    # Decoder
    p.bar(40, 352, 1086, 36, f"Decoder: {nf(P['dec'])} tham số, dùng lại nguyên vẹn làm Generator của DCGAN", 16, PAL["grey"][3])
    W, G, Y, H = 165, 22, 414, 124
    xs = [40 + i * (W + G) for i in range(6)]
    c = [p.box(xs[0], Y, W, H, "z\n32 chiều\nAE: μ, VAE: mẫu", "blue", 14),
         p.box(xs[1], Y, W, H, f"Linear\n→ {d['fc']['shape'][0]}\n{nf(d['fc']['params'])} tham số", "yellow", 14),
         p.box(xs[2], Y, W, H, f"view → {shc(d['view'])}\nBN + ReLU\n{nf(bn0['params'])} tham số", "yellow", 14),
         p.box(xs[3], Y, W, H, f"ConvT 4×4, s2, p1\n+ BN + ReLU\n→ {shc(bn1['shape'])}\n{nf(ct1['params'] + bn1['params'])} tham số", "yellow", 14),
         p.box(xs[4], Y, W, H, f"ConvT 4×4, s2, p1\n→ {shc(ct2['shape'])}\n{nf(ct2['params'])} tham số", "yellow", 14),
         p.box(xs[5], Y, W, H, "logit\nAE, VAE: sigmoid\nGAN: tanh", "purple", 14)]
    for a, c2 in zip(c, c[1:]):
        p.arrow(a, c2)
    cards(p, 40, 590, 530, [("Kích thước sau mỗi lớp (stride 2)",
          "Conv: H_out = (H_in + 2p − k)/s + 1 = (28 + 2 − 4)/2 + 1 = 14, rồi 7\nConvT: H_out = (H_in − 1)s − 2p + k = (7 − 1)·2 − 2 + 4 = 14, rồi 28", "orange")], size=14)
    cards(p, 596, 590, 530, [("Lựa chọn thiết kế",
          "Stride 2 thay cho pooling, như DCGAN. BatchNorm chỉ ở decoder. Đầu ra là logit: hàm mất mát dùng BCE-with-logits cho ổn định số học.", "grey")], size=14)
    legend(p, LEG_MODEL)
    return p


# --------------------------------------------------------------------------------------------- H3
def h3():
    d, D = I["decoder"], I["disc"]
    p = Page("H3", "Sơ đồ 3. DCGAN: Generator sinh ảnh, Discriminator chấm thật hay giả",
             "MNIST, z = 32. G là decoder của Sơ đồ 2 cộng tanh; D có 3 lớp có tham số. Số tham số do mã chạy ra.", w=1169).a4(True)
    W, G, H = 190, 28, 120
    xs = [40 + i * (W + G) for i in range(5)]
    p.bar(40, 100, 1078, 34, f"Generator G: {nf(P['G'])} tham số", 16, PAL["grey"][3])
    Y = 150
    g = [p.box(xs[0], Y, W, H, "z ~ N(0, I)\n32 chiều", "blue"),
         p.box(xs[1], Y, W, H, f"Linear → {d['fc']['shape'][0]}\nview {shc(d['view'])}\nBN + ReLU", "yellow"),
         p.box(xs[2], Y, W, H, f"ConvT 4×4, s2\n→ {shc(d['net'][3]['shape'])}\nBN + ReLU", "yellow"),
         p.box(xs[3], Y, W, H, f"ConvT 4×4, s2\n→ {shc(d['net'][5]['shape'])}", "yellow"),
         p.box(xs[4], Y, W, H, "tanh\nG(z) ∈ [−1, 1]", "purple")]
    for a, b in zip(g, g[1:]):
        p.arrow(a, b)
    p.bar(40, 340, 1078, 34, f"Discriminator D: {nf(P['D'])} tham số", 16, PAL["yellow"][3])
    Y2 = 392
    dd = [p.box(xs[0], Y2, W, H, "ảnh 1 × 28 × 28\nthật hoặc G(z)", "blue"),
          p.box(xs[1], Y2, W, H, f"Conv 4×4, s2\n→ {shc(D[0]['shape'])}\nLeakyReLU 0,2\n{nf(D[0]['params'])} tham số", "yellow"),
          p.box(xs[2], Y2, W, H, f"Conv 4×4, s2\n→ {shc(D[2]['shape'])}\nBN + LeakyReLU\n{nf(D[2]['params'] + D[3]['params'])} tham số", "yellow"),
          p.box(xs[3], Y2, W, H, f"Flatten\n→ {D[5]['shape'][0]}", "green"),
          p.box(xs[4], Y2, W, H, f"Linear → 1 logit\n{nf(D[6]['params'])} tham số\n(không sigmoid)", "purple")]
    for a, b in zip(dd, dd[1:]):
        p.arrow(a, b)
    # G(z) đi xuống vào D: đi dưới hàng G, trên thanh D, rồi xuống đỉnh ô đầu vào D
    p.arrow(g[4], dd[0], "", [(xs[4] + W / 2, 306), (xs[0] + W * 0.7, 306)], exit=(0.5, 1), entry=(0.7, 0), dashed=True)
    p.text(xs[2] - 40, 280, W + 80, 24, "ảnh giả G(z)", 14, "#4B5563")
    real = p.box(xs[0], 572, W, 84, "ảnh thật x\nx · 2 − 1 ∈ [−1, 1]", "blue")
    p.arrow(real, dd[0])
    cards(p, xs[1], 572, 2 * W + G, [("Hàm mất mát (BCE-with-logits)",
          "D: BCE(D(x), 1) + BCE(D(G(z)), 0)\nG: BCE(D(G(z)), 1), không bão hòa", "orange")], size=14)
    cards(p, xs[3], 572, 2 * W + G, [("Khởi tạo và tối ưu (Radford 2016)",
          "Trọng số N(0; 0,02), BN γ ~ N(1; 0,02)\nAdam lr 2·10⁻⁴, β₁ = 0,5 cho cả G và D", "grey")], size=14)
    legend(p, LEG_MODEL)
    return p


# --------------------------------------------------------------------------------------------- H4
def h4():
    cv, cg = I["cvae"], I["cgan"]
    p = Page("H4", "Sơ đồ 4. Đưa nhãn y vào mô hình: CVAE và CGAN (thí nghiệm E8)",
             "Nhãn vào bằng hai cách: ghép one-hot(y) vào vectơ z, hoặc ghép 10 kênh ảnh hằng (kênh y bằng 1) vào ảnh.", w=1169).a4(True)
    H, gap = 62, 30
    ys = [150 + i * (H + gap) for i in range(5)]
    for x0, title, role in ((40, f"CVAE: {nf(P['CVAE'])} tham số (VAE: {nf(P['VAE'])})", "purple"),
                            (610, f"CGAN: G {nf(P['CG'])}, D {nf(P['CD'])} tham số", "red")):
        p.bar(x0, 100, 520, 34, title, 16, PAL[role][3])
    # CVAE (cột trái)
    L, Wf, Wh = 40, 520, 250
    x = p.box(L, ys[0], Wh, H, "ảnh x\n1 × 28 × 28", "blue")
    yp = p.box(L + Wf - Wh, ys[0], Wh, H, "nhãn y → 10 kênh hằng\n10 × 28 × 28", "blue")
    cat1 = p.box(L, ys[1], Wf, H, f"ghép kênh → {cv['enc_in_ch']} × 28 × 28", "green")
    enc = p.box(L, ys[2], Wf, H, f"Encoder (Conv đầu nhận {cv['enc_in_ch']} kênh, {nf(cv['enc_first_params'])} tham số)\n→ μ, log σ²", "yellow")
    z = p.box(L, ys[3], Wf, H, f"z = μ + σ ⊙ ε, ghép one-hot(y) → {cv['dec_in']} chiều", "green")
    dec = p.box(L, ys[4], Wf, H, f"Decoder (Linear nhận {cv['dec_in']} chiều) + sigmoid → x̂", "grey")
    p.arrow(x, cat1, entry=(Wh / 2 / Wf, 0)); p.arrow(yp, cat1, entry=(1 - Wh / 2 / Wf, 0))
    p.arrow(cat1, enc); p.arrow(enc, z); p.arrow(z, dec)
    # CGAN (cột phải)
    R = 610
    zz = p.box(R, ys[0], Wh, H, "z ~ N(0, I)\n32 chiều", "blue")
    oh = p.box(R + Wf - Wh, ys[0], Wh, H, "one-hot(y)\n10 chiều", "blue")
    cat2 = p.box(R, ys[1], Wf, H, f"ghép → {cg['g_in']} chiều", "green")
    gen = p.box(R, ys[2], Wf, H, "Generator (decoder nhận 42 chiều) + tanh → G(z, y)", "grey")
    cat3 = p.box(R, ys[3], Wf, H, f"ghép 10 kênh nhãn → {cg['d_in_ch']} × 28 × 28", "green")
    dis = p.box(R, ys[4], Wf, H, f"Discriminator (Conv đầu nhận {cg['d_in_ch']} kênh) → 1 logit", "yellow")
    p.arrow(zz, cat2, entry=(Wh / 2 / Wf, 0)); p.arrow(oh, cat2, entry=(1 - Wh / 2 / Wf, 0))
    p.arrow(cat2, gen); p.arrow(gen, cat3); p.arrow(cat3, dis)
    yb = ys[4] + H + 26
    cards(p, 40, yb, 520, [("Khi sinh ảnh", "Chọn nhãn y tùy ý và lấy z ~ N(0, I); đo cond_acc = tỉ lệ ảnh mà bộ phân loại gán đúng y.", "orange")], size=14)
    cards(p, 610, yb, 520, [("Hàm mất mát giữ nguyên", "CVAE: BCE + KL như VAE; CGAN: BCE như DCGAN. Ảnh thật đưa vào D cũng được ghép kênh nhãn thật.", "orange")], size=14)
    legend(p, LEG_MODEL)
    return p


# --------------------------------------------------------------------------------------------- H5
def h5():
    c = I["clf"]
    p = Page("H5", "Sơ đồ 5. Đo chất lượng ảnh sinh: bộ phân loại, FID và FD-MNIST",
             "Cùng 10 000 ảnh sinh (seed nhiễu 777) cho mọi mô hình; thống kê ảnh thật tính một lần trên 10 000 ảnh test rồi lưu cache.", w=1169).a4(True)
    p.bar(40, 100, 400, 34, f"Bộ phân loại CNN: {nf(P['clf'])} tham số", 16, PAL["yellow"][3])
    H, gap, W = 74, 24, 400
    ys = [150 + i * (H + gap) for i in range(5)]
    k = [p.box(40, ys[0], W, H, "ảnh 1 × 28 × 28 ∈ [0, 1]", "blue"),
         p.box(40, ys[1], W, H, f"Conv 3×3 + ReLU + MaxPool\n→ {shp(c[2]['shape'])}, {nf(c[0]['params'])} tham số", "yellow"),
         p.box(40, ys[2], W, H, f"Conv 3×3 + ReLU + MaxPool\n→ {shp(c[5]['shape'])}, {nf(c[3]['params'])} tham số", "yellow"),
         p.box(40, ys[3], W, H, f"Flatten, Linear + ReLU → {c[8]['shape'][0]} đặc trưng\n{nf(c[7]['params'])} tham số", "grey"),
         p.box(40, ys[4], W, H, f"Linear → {c[9]['shape'][0]} logit\n{nf(c[9]['params'])} tham số", "purple")]
    for a, b in zip(k, k[1:]):
        p.arrow(a, b)
    # Đường đo bên phải
    X, WW = 500, 630
    p.bar(X, 100, WW, 34, "Khoảng cách Fréchet giữa hai Gaussian khớp trên đặc trưng", 16, PAL["orange"][3])
    gsrc = p.box(X, ys[0], 290, H, "10 000 ảnh sinh\ncùng nhiễu, seed 777", "blue")
    rsrc = p.box(X + WW - 290, ys[0], 290, H, "10 000 ảnh test thật\n(E9: 5 000 ảnh kiểm định)", "blue")
    feat = p.box(X, ys[1], WW, H + 20, "bộ trích đặc trưng φ\nInception-v3 (torchvision): xám → 3 kênh, 299 × 299 → 2048 chiều\nhoặc bộ phân loại bên trái → 128 chiều", "grey")
    mg = p.box(X, ys[2] + 30, 290, H - 10, "μ_g, Σ_g", "blue")
    mr = p.box(X + WW - 290, ys[2] + 30, 290, H - 10, "μ_r, Σ_r (cache)", "blue")
    fd = p.box(X, ys[3] + 30, WW, H, "FD = ‖μ_r − μ_g‖² + Tr(Σ_r + Σ_g − 2 (Σ_r Σ_g)^½)", "yellow")
    o1 = p.box(X, ys[4] + 30, 290, H - 10, "FID (Inception)", "purple")
    o2 = p.box(X + WW - 290, ys[4] + 30, 290, H - 10, "FD-MNIST (bộ phân loại)", "purple")
    p.arrow(gsrc, feat, entry=(145 / WW, 0)); p.arrow(rsrc, feat, entry=(1 - 145 / WW, 0))
    p.arrow(feat, mg, exit=(145 / WW, 1)); p.arrow(feat, mr, exit=(1 - 145 / WW, 1))
    p.arrow(mg, fd, entry=(145 / WW, 0)); p.arrow(mr, fd, entry=(1 - 145 / WW, 0))
    p.arrow(fd, o1, exit=(145 / WW, 1)); p.arrow(fd, o2, exit=(1 - 145 / WW, 1))
    p.arrow(k[3], feat, "", [(470, ys[3] + H / 2), (470, ys[1] + (H + 20) * 0.75)], exit=(1, 0.5), entry=(0, 0.75), dashed=True)
    yb = ys[4] + H + 30 + 14
    cards(p, 40, yb, 1090, [("Bộ phân loại còn dùng để", "đếm phân bố nhãn của ảnh GAN (mode collapse), đo cond_acc của CVAE, CGAN và độ tin cậy dọc đường nội suy (E2). FID ở đây chỉ so sánh giữa các mô hình của bài, vì dùng Inception-v3 của torchvision chứ không phải bản TensorFlow.", "orange")], size=14)
    legend(p, LEG_MODEL)
    return p


# --------------------------------------------------------------------------------------------- H6 (UML lớp)
def uml(p, x, y, w, name, stereo, attrs, methods, role="yellow"):
    """Lớp UML: thanh tên (kèm «khuôn mẫu»), ngăn thuộc tính, ngăn phương thức. Trả về id khung bao để nối cạnh."""
    lh = round(12 * FS * 1.35)
    ha, hm = 10 + lh * max(1, len(attrs)), 10 + lh * max(1, len(methods))
    hb = 50
    box = p.add("", f"rounded=0;fillColor=none;strokeColor={PAL[role][1]};strokeWidth=1.8;", x, y, w, hb + ha + hm)
    p.add(f"«{stereo}»\n{name}" if stereo else name,
          f"rounded=0;whiteSpace=wrap;html=1;fillColor={PAL[role][3]};strokeColor={PAL[role][3]};fontColor=#ffffff;fontSize={round(15 * FS)};"
          f"fontStyle=1;fontFamily={FONT};align=center;verticalAlign=middle;", x, y, w, hb)
    mono(p, x, y + hb, w, ha, "\n".join(attrs) or " ", "white", 12)
    mono(p, x, y + hb + ha, w, hm, "\n".join(methods), "grey", 12)
    return box


def h6():
    p = Page("H6", "Sơ đồ 6. Sơ đồ lớp UML của các mô hình trong src/",
             "Mọi lớp mô hình kế thừa torch.nn.Module («nn.Module»). Hình thoi đặc: chứa (thành phần); tam giác rỗng: kế thừa.", w=1169).a4(True)
    COMP = "endArrow=none;startArrow=diamondThin;startFill=1;startSize=16;"
    INH = "endArrow=block;endFill=0;endSize=16;"
    enc = uml(p, 30, 250, 255, "Encoder", "nn.Module", ["conv: Sequential", "mu: Linear", "logvar: Linear | None"],
              ["forward(x) → (μ, logσ²)"], "yellow")
    ae = uml(p, 325, 100, 270, "AE", "nn.Module", ["encoder: Encoder", "decoder: Decoder"],
             ["encode(x) → z", "decode(z) → logit", "forward(x) → (logit, z)"], "blue")
    vae = uml(p, 325, 330, 270, "VAE", "nn.Module", ["encoder: Encoder", "decoder: Decoder"],
              ["encode(x) → (μ, logσ²)", "reparameterize(μ, logσ²)", "forward(x) → logit, μ, logσ²"], "purple")
    cvae = uml(p, 325, 590, 270, "CVAE", "", ["(encoder nhận 11 kênh)", "(decoder nhận z + 10)"],
               ["encode(x, y)", "decode(z, y)"], "purple")
    dec = uml(p, 630, 250, 240, "Decoder", "nn.Module", ["fc: Linear", "net: Sequential", "use_bn: bool"],
              ["forward(z) → logit"], "grey")
    gen = uml(p, 895, 100, 250, "Generator", "nn.Module", ["decoder: Decoder", "n_classes: int"],
              ["forward(z, y) → tanh(…)"], "red")
    dis = uml(p, 895, 330, 250, "Discriminator", "nn.Module", ["net: Sequential", "n_classes: int"],
              ["forward(x, y) → logit"], "red")
    clf = uml(p, 630, 540, 240, "Classifier", "nn.Module", ["conv, fc: Sequential", "out: Linear"],
              ["features(x) → 128 chiều", "forward(x) → 10 logit"], "green")
    inc = uml(p, 895, 560, 250, "InceptionFeatures", "", ["net: inception_v3"], ["__call__(x) → 2048 chiều"], "green")
    p.arrow(ae, enc, "", [(307, 160), (307, 280)], exit=(0, 0.35), entry=(1, 0.2), extra=COMP)
    p.arrow(vae, enc, "", [(307, 390), (307, 330)], exit=(0, 0.25), entry=(1, 0.75), extra=COMP)
    p.arrow(ae, dec, "", [(607, 160), (607, 280)], exit=(1, 0.35), entry=(0, 0.2), extra=COMP)
    p.arrow(vae, dec, "", [(607, 390), (607, 330)], exit=(1, 0.25), entry=(0, 0.75), extra=COMP)
    p.arrow(gen, dec, "", [(882, 140), (882, 300)], exit=(0, 0.3), entry=(1, 0.3), extra=COMP)
    p.arrow(cvae, vae, extra=INH)
    p.text(30, 470, 255, 120, "build_model(kind, z)\ntạo AE, VAE hoặc CVAE;\ninit_weights() khởi tạo\nG và D theo DCGAN", 13, "#4B5563", "left")
    legend(p, LEG_CODE)
    return p


# --------------------------------------------------------------------------------------------- H7 (luồng chạy)
def h7():
    p = Page("H7", "Sơ đồ 7. Luồng chạy: từ kế hoạch tới bảng trong báo cáo",
             "Mỗi lượt chạy là một dòng trong kế hoạch; mọi số trong báo cáo và slide đọc lại từ nhật ký, không gõ tay.", w=1169).a4(True)
    cols = [(40, "1. Huấn luyện (GPU Kaggle)", "yellow"), (420, "2. Đo", "green"), (800, "3. Tổng hợp", "purple")]
    for x0, t, role in cols:
        p.bar(x0, 100, 330, 34, t, 16, PAL[role][3])
    W, H, gap = 330, 80, 20
    ys = [152 + i * (H + gap) for i in range(5)]
    import csv
    plan = list(csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ke_hoach_lan_chay.csv"), encoding="utf-8")))
    n9 = sum(r["experiment"] == "E9" for r in plan)
    n18 = sum(r["experiment"] in [f"E{i}" for i in range(1, 9)] for r in plan)
    a = [p.box(40, ys[0], W, H, f"ke_hoach_lan_chay.csv: {len(plan)} dòng\n({n18} theo đề, {len(plan) - n18} làm thêm)", "blue"),
         p.box(40, ys[1], W, H, "python -m src.runner train\n--ids … hoặc --nguoi Tên", "purple"),
         p.box(40, ys[2], W, H, "load_dataset: chia tập\n55 000 / 5 000 / 10 000\nset_seed, chế độ tất định", "yellow"),
         p.box(40, ys[3], W, H, "train_ae_vae | train_dcgan\nhparams: biến thể E9", "yellow"),
         p.box(40, ys[4], W, H, "model.pt + log_run\n→ một dòng nhật ký", "green")]
    b = [p.box(420, ys[0], W, H, "python -m src.runner eval\n(e2, fidn cho E2, E9)", "purple"),
         p.box(420, ys[1], W, H, "generate: 10 000 ảnh\nseed 777", "yellow"),
         p.box(420, ys[2], W, H, "evaluate_checkpoint\nFID, FD-MNIST, nhãn, cond_acc", "yellow"),
         p.box(420, ys[3], W, H, "log_run → thêm dòng\nrun_id-eval", "green"),
         p.box(420, ys[4], W, H, "nhat_ky_thi_nghiem.csv\n(mỗi người một bản ở logs/)", "blue")]
    c = [p.box(800, ys[0], W, H, "tools/merge_logs.py\nchỉ thêm dòng; lệch số thì từ chối", "yellow"),
         p.box(800, ys[1], W, H, "tools/make_tables.py\ntrung bình ± độ lệch chuẩn, 3 seed", "yellow"),
         p.box(800, ys[2], W, H, "results/tong_hop/\nbảng .md, .csv và hình .png", "green"),
         p.box(800, ys[3], W, H, "gen_assets.py: bảng, \\num{…}\ncho báo cáo; slide đọc cùng nguồn", "yellow"),
         p.box(800, ys[4], W, H, "Bao_cao_DeTai9.pdf\nSlide_bao_ve.pdf", "purple")]
    for col in (a, b, c):
        for u, v in zip(col, col[1:]):
            p.arrow(u, v)
    p.arrow(a[4], b[0], "", [(395, ys[4] + H / 2), (395, ys[0] + H / 2)], exit=(1, 0.5), entry=(0, 0.5))
    p.arrow(b[4], c[0], "", [(775, ys[4] + H / 2), (775, ys[0] + H / 2)], exit=(1, 0.5), entry=(0, 0.5))
    yb = ys[4] + H + 26
    cards(p, 40, yb, 1090, [("Tái lập", "Cùng mã, cùng seed trên tài khoản Kaggle khác cho cùng số; merge_logs ghi lượt chạy lại là \"xác nhận\" và không ghi gì nếu hai lần chạy cùng run_id cho số khác nhau.", "orange")], size=14)
    legend(p, LEG_CODE)
    return p


PAGES = {"H1_ba_ho_mot_decoder": h1, "H2_encoder_decoder": h2, "H3_dcgan": h3, "H4_cvae_cgan": h4,
         "H5_do_chat_luong": h5, "H6_uml_lop": h6, "H7_luong_chay": h7}

if __name__ == "__main__":
    for name, fn in PAGES.items():
        write(fn(), os.path.join(OUT, f"{name}.drawio"))
        print("ghi", name)
