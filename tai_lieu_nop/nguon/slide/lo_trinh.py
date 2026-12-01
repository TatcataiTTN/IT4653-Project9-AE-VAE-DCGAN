# -*- coding: utf-8 -*-
"""Lộ trình phát triển của ba họ mô hình (AE, VAE, GAN/DCGAN) và hậu duệ: timeline 4 làn bằng SVG thuần.

Phỏng mẫu slide 31 bộ Hadoop IT4931 (07_Mau-tham-khao/Mau-slide) và skill self-study-hust-deck-theme
(references/12-multi-lane-tech-timeline.md): mỗi làn một họ, mốc tròn theo năm, nhãn trên/dưới xen kẽ,
nét đứt xám = ý tưởng kế thừa giữa các làn. Thêm so với mẫu: sơ đồ kiến trúc thu nhỏ ở đầu mỗi làn,
mốc nhóm đã cài đặt hoặc dùng tô đỏ có dấu ✓ (như mẫu "nhóm dùng" của slide nghiên cứu liên quan).

Mọi mốc là bài báo thật: tác giả, hội nghị, năm công bố chính thức (bản arXiv có thể sớm hơn vài tháng).
Thang năm không đều: giãn ở 2013 đến 2019, nén trước 2013; có ghi chú ở dòng nguồn của slide.
"""
import math

W, H = 1180, 446
X0 = 250                                   # mép trái vùng thời gian (bên trái là tên làn và sơ đồ thu nhỏ)
SEG = [(2005.6, X0), (2013.0, 360), (2018.5, 880), (2024.6, W - 10)]   # năm -> x, nội suy từng đoạn (giãn 2013 đến 2018)
RED, GRAY, TEXT, MUTED, GRID = "#ce1628", "#7a8499", "#1b2433", "#5b6576", "#e3e7ee"
FN, FS = 19, 16                            # cỡ chữ tên mốc, dòng phụ

LANES = [  # tên, màu, công thức luồng dữ liệu, y
    ("Autoencoder", "#2b6cb0", "x → z → x̂", 56),
    ("VAE", "#7557b0", "x → (μ, σ) → z → x̂", 160),
    ("Đo, hậu duệ", "#1f8a70", "FID; nhiễu → ảnh", 264),
    ("GAN, DCGAN", "#c0443f", "z → G → D: thật/giả", 368),
]

# key: (làn, năm, tên, phụ đề, nhóm dùng, phía 'u'|'d', căn 'c'|'l'|'r')
NODES = {
    "ae06": (0, 2006.0, "Deep AE", "Hinton · Science 2006", True, "u", "l"),
    "dae08": (0, 2008.5, "Denoising AE", "Vincent · ICML 2008", False, "d", "l"),
    "aae16": (0, 2016.0, "Adversarial AE", "Makhzani 2016 · AE + D", False, "u", "c"),
    "mae22": (0, 2022.0, "Masked AE", "He · CVPR 2022", False, "u", "c"),

    "vae14": (1, 2014.0, "VAE: ELBO", "Kingma, Welling · ICLR 2014", True, "u", "r"),
    "cvae14": (1, 2014.9, "CVAE", "Kingma · NeurIPS 2014", True, "d", "c"),
    "pc16": (1, 2016.3, "Posterior collapse", "Bowman · CoNLL 2016", False, "u", "c"),
    "b17": (1, 2017.2, "β-VAE", "Higgins · ICLR 2017", False, "d", "c"),
    "vq17": (1, 2017.9, "VQ-VAE", "van den Oord · NeurIPS 2017", False, "u", "l"),
    "nvae20": (1, 2020.9, "NVAE", "Vahdat · NeurIPS 2020", False, "d", "c"),

    "gan14": (3, 2014.4, "GAN: minimax", "Goodfellow · NeurIPS 2014", True, "u", "r"),
    "cgan14": (3, 2014.8, "CGAN", "Mirza · arXiv 2014", True, "d", "c"),
    "dcgan16": (3, 2016.0, "DCGAN", "Radford · ICLR 2016", True, "u", "c"),
    "imp16": (3, 2016.9, "Nhãn thật 0,9", "Salimans · NeurIPS 2016", True, "d", "c"),
    "wgan17": (3, 2017.5, "WGAN", "Arjovsky · ICML 2017", False, "u", "l"),
    "sty19": (3, 2019.5, "StyleGAN", "Karras · CVPR 2019", False, "d", "c"),
    "r3gan24": (3, 2024.0, "R3GAN", "Huang · NeurIPS 2024", False, "u", "r"),

    "fid17": (2, 2017.9, "FID", "Heusel · NeurIPS 2017", True, "u", "c"),
    "ddpm20": (2, 2019.9, "Diffusion", "Ho · NeurIPS 2020", False, "d", "r"),
    "ldm22": (2, 2022.5, "Latent diffusion", "Rombach · CVPR 2022", False, "d", "c"),
    "rf23": (2, 2023.0, "Rectified flow", "Liu · ICLR 2023", False, "u", "r"),
}

# (từ, đến, chữ trên đường hoặc "", vị trí nhãn dọc đường 0..1, lệch nhãn x): nét đứt xám = ý tưởng kế thừa
LINKS = [
    ("ae06", "vae14", "", .5, 0),
    ("vae14", "ddpm20", "", .5, 0),
    ("vq17", "ldm22", "", .5, 0),
]
TICKS = [2006, 2009, 2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2022, 2024]


def X(y):
    for (y0, x0), (y1, x1) in zip(SEG, SEG[1:]):
        if y <= y1:
            return x0 + (y - y0) / (y1 - y0) * (x1 - x0)
    return SEG[-1][1]


def _t(x, y, s, fs, color=TEXT, anchor="middle", bold=False, halo=True):
    h = ' stroke="#fff" stroke-width="5" stroke-linejoin="round" paint-order="stroke"' if halo else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{fs}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{700 if bold else 400}"{h}>{s}</text>')


def _icon(kind, cx, cy, c):
    """Sơ đồ kiến trúc thu nhỏ (rộng khoảng 70 px) cho đầu làn."""
    f = f'fill="{c}" fill-opacity=".18" stroke="{c}" stroke-width="2"'
    if kind == 0:      # AE: encoder thu hẹp, mã z, decoder mở rộng
        return (f'<polygon points="{cx-34},{cy-18} {cx-8},{cy-7} {cx-8},{cy+7} {cx-34},{cy+18}" {f}/>'
                f'<rect x="{cx-6}" y="{cy-7}" width="12" height="14" fill="{c}"/>'
                f'<polygon points="{cx+8},{cy-7} {cx+34},{cy-18} {cx+34},{cy+18} {cx+8},{cy+7}" {f}/>')
    if kind == 1:      # VAE: encoder ra hai nhánh μ, σ rồi lấy mẫu z
        return (f'<polygon points="{cx-36},{cy-18} {cx-14},{cy-8} {cx-14},{cy+8} {cx-36},{cy+18}" {f}/>'
                f'<rect x="{cx-11}" y="{cy-13}" width="8" height="10" fill="{c}"/><rect x="{cx-11}" y="{cy+3}" width="8" height="10" fill="{c}"/>'
                f'<circle cx="{cx+4}" cy="{cy}" r="6" fill="#fff" stroke="{c}" stroke-width="2"/>'
                f'<polygon points="{cx+13},{cy-8} {cx+36},{cy-18} {cx+36},{cy+18} {cx+13},{cy+8}" {f}/>')
    if kind == 2:      # GAN: G sinh ảnh, D chấm
        return (f'<polygon points="{cx-36},{cy-6} {cx-14},{cy-16} {cx-14},{cy+16} {cx-36},{cy+6}" {f}/>'
                f'<rect x="{cx-10}" y="{cy-9}" width="18" height="18" fill="#fff" stroke="{c}" stroke-width="2"/>'
                f'<polygon points="{cx+12},{cy-16} {cx+34},{cy-6} {cx+34},{cy+6} {cx+12},{cy+16}" {f}/>')
    # Hậu duệ: chuỗi ô từ nhiễu tới ảnh
    return "".join(f'<rect x="{cx-36+i*19}" y="{cy-9}" width="15" height="18" fill="{c}" fill-opacity="{0.15+i*0.25:.2f}" '
                   f'stroke="{c}" stroke-width="1.5"/>' for i in range(4))


def svg():
    s = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" style="display:block;margin:0 auto;font-family:inherit">',
         f'<defs><marker id="ltg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
         f'<path d="M0,0 L10,5 L0,10 z" fill="{GRAY}"/></marker></defs>']
    # lưới năm
    for yr in TICKS:
        x = X(yr)
        s.append(f'<line x1="{x:.1f}" y1="10" x2="{x:.1f}" y2="{H - 28}" stroke="{GRID}" stroke-width="1.5"/>')
        s.append(_t(x, H - 8, str(yr), 16, MUTED, halo=False))
    s.append(_t(X(2011), H - 8, "⋯", 16, MUTED, halo=False))
    # làn: đường ngang, tên, công thức, sơ đồ thu nhỏ
    for i, (name, c, flow, y) in enumerate(LANES):
        s.append(f'<line x1="{X0 - 14}" y1="{y}" x2="{W - 6}" y2="{y}" stroke="{c}" stroke-width="3" opacity=".55"/>')
        s.append(_icon((0, 1, 3, 2)[i], 40, y - 2, c))
        s.append(_t(X0 - 20, y - 5, name, 20, c, "end", True, False))
        s.append(_t(X0 - 20, y + 18, flow, 16, MUTED, "end", False, False))

    def pos(k):
        n = NODES[k]
        return X(n[1]), LANES[n[0]][3]
    # đường ý tưởng (vẽ trước để nhãn đè lên)
    for a, b, lab, t, ox in LINKS:
        (x1, y1), (x2, y2) = pos(a), pos(b)
        d = math.hypot(x2 - x1, y2 - y1)
        ux, uy = (x2 - x1) / d, (y2 - y1) / d
        s.append(f'<line x1="{x1 + ux * 11:.1f}" y1="{y1 + uy * 11:.1f}" x2="{x2 - ux * 13:.1f}" y2="{y2 - uy * 13:.1f}" '
                 f'stroke="{GRAY}" stroke-width="2" stroke-dasharray="7,5" marker-end="url(#ltg)"/>')
        if lab:
            s.append(_t(x1 + (x2 - x1) * t + 8 + ox, y1 + (y2 - y1) * t + 5, lab, FS, GRAY, "start", True))
    # mốc
    for k, (li, yr, name, sub, used, side, al) in NODES.items():
        c = LANES[li][1]
        x, y = X(yr), LANES[li][3]
        if used:
            s.append(f'<circle cx="{x:.1f}" cy="{y}" r="10" fill="{RED}" stroke="#fff" stroke-width="2.5"/>')
            name = "✓ " + name
        else:
            s.append(f'<circle cx="{x:.1f}" cy="{y}" r="7.5" fill="{c}" stroke="#fff" stroke-width="2"/>')
        anchor, dx = {"c": ("middle", 0), "l": ("start", -8), "r": ("end", 8)}[al]
        y_name, y_sub = (y - 33, y - 14) if side == "u" else (y + 31, y + 49)
        s.append(_t(x + dx, y_name, name, FN, RED if used else TEXT, anchor, True))
        s.append(_t(x + dx, y_sub, sub, FS, MUTED, anchor))
    s.append("</svg>")
    return "".join(s)


def kiem_tra():
    """Ước lượng khung chữ bằng font Arial (gần với font của deck) và in các cặp nhãn đè nhau hoặc tràn khung."""
    from PIL import ImageFont
    fb = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", FN)
    fr = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", FS)
    box = {}
    for k, (li, yr, name, sub, used, side, al) in NODES.items():
        x, y = X(yr), LANES[li][3]
        w = max(fb.getlength(("✓ " if used else "") + name), fr.getlength(sub)) * 1.06
        ax = {"c": x - w / 2, "l": x - 8, "r": x + 8 - w}[al]
        y0, y1 = (y - 50, y - 8) if side == "u" else (y + 14, y + 54)
        box[k] = (ax, y0, ax + w, y1)
    bad = 0
    ks = list(box)
    for i, a in enumerate(ks):
        A = box[a]
        if A[0] < X0 - 10 or A[2] > W:
            print("tràn:", a, [round(v) for v in A]); bad += 1
        for b in ks[i + 1:]:
            B = box[b]
            if A[0] < B[2] + 6 and B[0] < A[2] + 6 and A[1] < B[3] and B[1] < A[3]:
                print("đè:", a, b); bad += 1
    print("số lỗi:", bad)


if __name__ == "__main__":
    import sys
    if "--kiem" in sys.argv:
        kiem_tra(); sys.exit()       # xem thử: python3 lo_trinh.py > lo_trinh.html
    print(f'<!doctype html><meta charset="utf-8"><body style="margin:0;font-family:Helvetica,Arial,sans-serif">{svg()}</body>')
