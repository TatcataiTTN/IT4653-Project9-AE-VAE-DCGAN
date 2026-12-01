# -*- coding: utf-8 -*-
"""Bố cục slide bảo vệ bám đúng dàn ý báo cáo (tai_lieu_nop/nguon/bao_cao/sections/):
  Chương 1 Giới thiệu và mục tiêu đo được (1.1 Bối cảnh và động lực, 1.2 Đóng góp và phân công, 1.3 Mục tiêu đo được)
  Chương 2 Cơ sở lý thuyết, dữ liệu và phương pháp (2.1 Cơ sở lý thuyết, 2.2 Dữ liệu, 2.3 Phương pháp)
  Chương 3 Thí nghiệm, phân tích và thảo luận (3.1 Thí nghiệm và kết quả: E1, E2, E3, E4, mở rộng; 3.2 Phân tích và thảo luận)
  Chương 4 Kết luận và hướng phát triển
  Tài liệu tham khảo; Phụ lục (kết quả chi tiết, sơ đồ, hướng phát triển chi tiết), như Phụ lục D, E của báo cáo.

Các hàm cũ (tien_do_26_11.py, bao_ve_them.py, ket_qua_them.py) vẫn sinh nội dung slide. Module này:
  1. nhận các slide đã sinh, tra theo tiêu đề cũ (câu kết luận) trong BO_CUC / PHU_LUC;
  2. đặt tiêu đề mới = số mục + chủ đề (bám báo cáo), câu kết luận cũ chuyển xuống dòng dẫn ngay dưới tiêu đề;
  3. thêm bìa, mục lục, tổng quan, slide mở mỗi chương, slide phân công, hạn chế, phụ lục;
  4. ghi out/bo_cuc.json (số slide mới, người nói) để sinh lại kịch bản.
Tiêu đề cũ đổi (do số liệu đổi) mà không còn khớp thì dừng và báo, không lặng lẽ bỏ slide."""
import html
import json
import os
import re

from deck_kit import callout, cols, img, src, tbl

# Người trình bày (khớp Kich_ban_bao_ve.md)
NG, LO, TA, TU = "em Nghĩa", "anh Long", "anh Tân", "chị Tươi"
# Trên slide ghi họ tên đầy đủ; cách xưng hô (anh, chị, em) chỉ dùng trong kịch bản nói
HO_TEN = {NG: "Trương Tuấn Nghĩa", LO: "Trần Hoàng Long", TA: "Đào Duy Tân", TU: "Nguyễn Thu Tươi"}

CHUONG = {
    1: ("Giới thiệu và mục tiêu đo được", "Chương 1 · Giới thiệu"),
    2: ("Cơ sở lý thuyết, dữ liệu và phương pháp", "Chương 2 · Cơ sở và phương pháp"),
    3: ("Thí nghiệm, phân tích và thảo luận", "Chương 3 · Thí nghiệm và thảo luận"),
    4: ("Kết luận và hướng phát triển", "Chương 4 · Kết luận"),
}
MUC = {  # mục con của từng chương, đúng tên trong báo cáo
    1: [("1.1", "Bối cảnh và động lực"), ("1.2", "Đóng góp và phân công"), ("1.3", "Mục tiêu đo được")],
    2: [("2.1", "Cơ sở lý thuyết"), ("2.2", "Dữ liệu"), ("2.3", "Phương pháp")],
    3: [("3.1", "Thí nghiệm và kết quả (E1 đến E8)"), ("3.2", "Phân tích và thảo luận")],
    4: [("4", "Kết luận: đối chiếu năm mục tiêu"), ("4", "Hướng phát triển")],
}

# (chương, mục, tiêu đề cũ hoặc "@tên slide gộp", tiêu đề mới, người nói[, dòng dẫn thay câu cũ]).
# Bản rút gọn 30/11/2026: khoảng 30 slide chính; slide nào không có ở BO_CUC hay PHU_LUC thì bỏ (in danh sách khi dựng).
BO_CUC = [
    (1, "1.1", "@boi_canh", "1.1 Bối cảnh và động lực", NG),
    (1, "1.1", "@lo_trinh", "1.1 Lộ trình phát triển của AE, VAE, GAN", NG),
    (1, "1.2", "@phan_cong", "1.2 Đóng góp và phân công", NG),
    (1, "1.3", "Năm mục tiêu đo được đặt trước khi chạy", "1.3 Mục tiêu đo được M1 đến M5", NG),

    (2, "2.1", "@ae_vae", "2.1 Autoencoder và VAE", LO),
    (2, "2.1", "@gan", "2.1 GAN và DCGAN", TA),
    (2, "2.1", "FID và FD-MNIST khác nhau ở bộ đặc trưng", "2.1 Chỉ số đánh giá: FID và FD-MNIST", TU,
     "FID và FD-MNIST cùng công thức Fréchet, chỉ khác bộ trích đặc trưng"),
    (2, "2.2", "Hai bộ dữ liệu cùng khổ 28 × 28, mười lớp, ảnh xám", "2.2 Dữ liệu: MNIST và Fashion-MNIST", LO),
    (2, "2.3", "Encoder nén 28×28 về 7×7, decoder dựng ngược lại", "2.3 Kiến trúc AE, VAE: encoder và decoder", LO,
     "Decoder dùng chung cho cả ba họ và làm luôn generator của DCGAN"),
    (2, "2.3", "G là decoder cộng tanh; D chấm thật hay giả bằng một logit", "2.3 Kiến trúc DCGAN: generator và discriminator", TA),
    (2, "2.3", "Nhãn vào CVAE và CGAN bằng one-hot và 10 kênh ảnh", "2.3 Kiến trúc CVAE và CGAN: thêm nhãn", TU),
    (2, "2.3", "Phụ lục: sơ đồ lớp UML của mã mô hình", "2.3 Mã nguồn: sơ đồ lớp các module", NG,
     "AE, VAE ghép từ Encoder và Decoder; Generator dùng lại Decoder; CVAE kế thừa VAE"),
    (2, "2.3", "@ke_hoach", "2.3 Luồng chạy, kế hoạch và tái lập", NG),

    (3, "3.1", "VAE dừng giảm sai số tái tạo từ z = 32", "3.1 Chiều ẩn (E1): sai số tái tạo", LO),
    (3, "3.1", "VAE z = 128 chỉ dùng khoảng 31 trên 128 chiều", "3.1 Chiều ẩn (E1): KL và số chiều hoạt động", LO),
    (3, "3.1", "Nội suy của VAE chưa mượt hơn AE", "3.1 Bản đồ ẩn và nội suy (E2)", LO),
    (3, "3.1", "GAN cho FID thấp nhất ở z = 32", "3.1 FID của ba họ (E3) và biến thể GAN (E4)", TU),
    (3, "3.1", "GAN sinh ảnh nét hơn VAE và AE", "3.1 So sánh ba họ (E3): ảnh sinh", TU),
    (3, "3.1", "@e4", "3.1 Bốn biến thể GAN (E4): độ ổn định", TA),
    (3, "3.1", "Fashion-MNIST: GAN giữ chi tiết, VAE đúng dáng nhưng mờ", "3.1 Mở rộng (E5): Fashion-MNIST", TU),
    (3, "3.1", "@e7_e8", "3.1 Mở rộng (E7, E8): bất thường và sinh theo nhãn", TU),
    (3, "3.2", "@vi_sao", "3.2 Phân tích: vì sao có các kết quả trên", TA),
    (3, "3.2", "@han_che", "3.2 Lỗi và hạn chế", NG),

    (4, "4", "4 trên 5 mục tiêu đo được đạt", "4. Kết luận: đối chiếu năm mục tiêu", NG),
    (4, "4", "Năm hướng nối tiếp từ chính kết quả của nhóm", "4. Hướng phát triển", NG),
]

# Phụ lục: (nhóm, tiêu đề cũ, tiêu đề mới). Mở khi trả lời câu hỏi.
PHU_LUC = [
    ("A. Kết quả bổ sung", "Ảnh sinh theo z: AE xấu đi khi z lớn, VAE giữ ổn định", "PL E1: ảnh sinh theo chiều ẩn"),
    ("A. Kết quả bổ sung", "Ở z = 2, mã VAE gọn quanh gốc hơn mã AE", "PL E2: bản đồ ẩn ở z = 2"),
    ("A. Kết quả bổ sung", "CelebA 64 × 64: VAE mờ mà mượt, DCGAN nét nhưng méo", "PL E6: ảnh sinh CelebA"),
    ("B. Siêu tham số", "Siêu tham số đặt trước theo bài gốc", "PL: siêu tham số đặt trước"),
    ("B. Siêu tham số", "Khảo sát 104 lượt, chọn theo tập kiểm định", "PL E9: kế hoạch khảo sát siêu tham số"),
]
TAI_LIEU = re.compile(r"^Tài liệu tham khảo \(\d+/\d+\)$")


def _title(h):
    m = re.search(r"<h2>(.*?)</h2>", h, re.S)
    return html.unescape(re.sub(r"<.*?>", "", m.group(1))) if m else ""


def _retitle(h, new, lead):
    """Tiêu đề mới (số mục + chủ đề) trên băng navy; câu kết luận cũ làm dòng dẫn ngay dưới."""
    return re.sub(r"<h2>.*?</h2>", lambda _: f'<h2>{new}</h2><p class="lead">{lead}</p>', h, count=1, flags=re.S)


def _go(n, text):
    return f'<a class="go" data-go="{n}">{text}</a>'


# ------------------------------------------------------------------ slide mới (gộp, viết ngắn)
from bao_ve_them import REFS, cite, formula     # noqa: E402

LEAD = {
    "@boi_canh": "Ý tưởng của ba họ vẫn nằm trong mô hình sinh hiện nay",
    "@lo_trinh": "Nhóm cài đặt các mốc gốc (đỏ, ✓); các mốc sau là hướng phát triển tiếp",
    "@phan_cong": "Mỗi người phụ trách một họ mô hình hoặc một khâu và trình bày đúng phần mình làm",
    "@ae_vae": "AE chỉ học tái tạo; VAE thêm số hạng KL để lấy mẫu được từ 𝒩(0, I)",
    "@gan": "G và D học ngược chiều nhau; DCGAN thêm các lựa chọn giữ huấn luyện ổn định",
    "@ke_hoach": None,          # dùng tiêu đề cũ của slide các lượt chạy
    "@e4": "Không lượt GAN nào hỏng trong 12 lượt; bỏ BatchNorm làm GAN chậm ra chữ số",
    "@e7_e8": "Chữ số lạ vẫn có thể được tái tạo tốt; mô hình có nhãn sinh đúng chữ số yêu cầu",
    "@vi_sao": "Bốn giải thích khớp với số đo, nhưng chưa được kiểm bằng thí nghiệm riêng",
    "@han_che": "Ba seed và FID của torchvision giới hạn độ chắc của một số kết luận",
}


def _cells(h, k=0):
    """Các hàng (danh sách ô) của bảng thứ k trong một slide cũ."""
    t = re.findall(r"<table.*?</table>", h, re.S)[k]
    return [[html.unescape(re.sub(r"<.*?>", "", c)) for c in re.findall(r"<td>(.*?)</td>", r, re.S)] for r in re.findall(r"<tr>(.*?)</tr>", t, re.S)][1:]


def _boi_canh(old, so):
    y = old["Ý tưởng năm 2014 vẫn nằm trong mô hình sinh 2026"][2]
    m = old["MNIST giúp tách riêng tác động của hàm mục tiêu"][2]
    giu = "; ".join(b[0].lower() + b[1:] if a != "Dữ liệu" else b for a, b in _cells(m))
    return (re.findall(r"<table.*?</table>", y, re.S)[0]
            + callout("info", "Câu hỏi của nhóm", "Cùng decoder, cùng dữ liệu, cùng ngân sách: hàm mục tiêu nào cho ảnh tốt hơn, và vì sao.")
            + callout("good", "Giữ cố định", giu[0].upper() + giu[1:] + "."))


def _lo_trinh(old, so):
    """Timeline 4 làn (lo_trinh.py): AE, VAE, đo lường và hậu duệ, GAN; mốc nhóm dùng tô đỏ."""
    import lo_trinh
    return (lo_trinh.svg()
            + src(f"Nét đứt: ý tưởng kế thừa (AE → VAE: encoder, decoder; VAE → diffusion: ELBO {cite('kingma21')}; VQ-VAE → latent diffusion: nén ảnh vào z). "
                  "Năm theo hội nghị; trục năm giãn ở 2013 đến 2018."))


def _ae_vae(old, so):
    return (formula("AE: &nbsp; x̂ = g<sub>θ</sub>(f<sub>φ</sub>(x)), &nbsp; L<sub>AE</sub> = BCE(x̂, x)", 30)
            + formula("VAE: &nbsp; L<sub>VAE</sub> = BCE(x̂, x) + KL(q<sub>φ</sub>(z|x) ‖ 𝒩(0, I)) = −ELBO, &nbsp; ELBO ≤ log p(x)", 30)
            + formula("Đổi biến: &nbsp; z = μ + σ ⊙ ε, &nbsp; ε ∼ 𝒩(0, I)", 30)
            + cols(callout("info", "AE", "Không có prior trên z: sinh ảnh bằng cách lấy mẫu từ Gaussian khớp lên mã huấn luyện."),
                   callout("warn", "VAE", "Đổi biến cho gradient đi qua phép lấy mẫu; cái giá là KL giới hạn thông tin mã giữ về ảnh."))
            + src(f"Nguồn: Hinton 2006 {cite('hinton06')}; Kingma, Welling 2014, 2019 {cite('kingma14', 'kingma19')}; Rezende 2014 {cite('rezende14')}."))


def _gan(old, so):
    return (formula("min<sub>G</sub> max<sub>D</sub> &nbsp; 𝔼<sub>x</sub>[log D(x)] + 𝔼<sub>z</sub>[log(1 − D(G(z)))]", 30)
            + formula("D*(x) = p<sub>data</sub> / (p<sub>data</sub> + p<sub>g</sub>) &nbsp; ⇒ &nbsp; G tối ưu khi p<sub>g</sub> = p<sub>data</sub>", 28)
            + formula("G dùng loss không bão hòa: &nbsp; min<sub>G</sub> − 𝔼<sub>z</sub>[log D(G(z))]", 28)
            + cols(callout("info", "DCGAN", "BatchNorm ở G và D, LeakyReLU 0,2 ở D, Adam lr 2·10⁻⁴, β₁ = 0,5."),
                   callout("warn", "Khó khăn", "Hai mạng học ngược chiều nên dễ dao động; D thắng thế thì gradient của G tắt dần."))
            + src(f"Nguồn: Goodfellow 2014 {cite('goodfellow14')}; Radford 2016 {cite('radford16')}; Arjovsky 2017 {cite('arjovsky17')}; "
                  f"Ioffe 2015 {cite('ioffe15')}; Maas 2013 {cite('maas13')}; Kingma, Ba 2015 {cite('adam15')}."))


def _ke_hoach(old, so):
    """Sơ đồ luồng chạy (H7) thay bảng số lượt; số lượt nằm ở dòng dẫn."""
    r = old.get("Cùng mã, cùng seed cho đúng cùng số", (None, None, ""))[2]
    good = re.findall(r'<div class="callout good"><div class="lbl">.*?</div>(.*?)</div>', r, re.S)
    return (img("H7_luong_chay.png", 880)
            + src(("Đã kiểm: " + html.unescape(re.sub(r"<.*?>", "", good[0])).strip() + " " if good else "") + "Mỗi lượt đặt seed, bật chế độ tất định và ghi một dòng nhật ký; lượt hỏng vẫn được ghi. Nguồn: docs/so-do/, docs/bien-ban-hop.md (CP-003, CP-005)."))


def _e4(old, so):
    return (img("F10_gan_bn_theo_epoch.png", 1000)
            + cols(callout("good", "Không mode collapse", "12 lượt (4 biến thể × 3 seed) đều sinh đủ 10 chữ số; loss của D và G không phân kỳ."),
                   callout("warn", "Bỏ BatchNorm", f"Epoch 1 có sọc ngang, epoch 5 còn méo; FID cuối gấp {so['nobn']} lần baseline."))
            + src("Cùng nhiễu, seed 0, z = 32; trên là baseline, dưới là bỏ BatchNorm. Nguồn: results/E4-DCGAN-z32-*."))


def _e7_e8(old, so):
    e = so["ext"]
    return (cols(img("auroc_nho.png", 600), img("cond_grids_gon.png", 560), "600px 1fr")
            + cols(callout("warn", "E7: AE làm bộ phát hiện bất thường", f"AUROC trung bình {e['au']}; chữ số 1 chỉ {e['au1']}, dưới mức ngẫu nhiên 0,5."),
                   callout("good", "E8: sinh theo nhãn, 1 seed", f"cond_acc: CGAN {e['cg']}, CVAE {e['cv']}; mỗi hàng một chữ số yêu cầu."), "600px 1fr")
            + src(f"E7: AE z = 32 học trên chín chữ số, điểm bất thường là sai số tái tạo; hiện tượng tương tự ở Nalisnick 2019 {cite('nalisnick19')}. "
                  f"E8: Kingma 2014 {cite('kingma14b')}, Mirza 2014 {cite('mirza14')}."))


def _vi_sao(old, so):
    rows = [["AE tái tạo tốt hơn VAE từ z = 32", f"KL dừng quanh {so['kl']} nat; VAE dùng {so['au']} trên 128 chiều",
             "KL giới hạn thông tin mã giữ về ảnh"],
            ["Nội suy VAE không tốt hơn AE", f"Độ tin cậy thấp nhất: VAE {so['mv']}, AE {so['ma']}",
             "Decoder trả về nét trung bình; điểm giữa đường lệch khỏi vùng prior"],
            ["GAN có FID thấp nhất", "Ảnh VAE mờ, nhiều ảnh AE đứt nét", "BCE từng pixel cho ảnh trung bình; D phạt ảnh mờ"],
            ["Bỏ BatchNorm làm FID tăng", f"FID gấp {so['nobn']} lần; ảnh epoch 1 có sọc", "Mất cơ chế giữ thang kích hoạt theo batch"]]
    return (tbl(["Kết quả", "Bằng chứng đo được", "Giải thích [suy luận]"], rows, "dense")
            + src(f"Kiểm bằng β-VAE {cite('higgins17')}, nội suy cầu {cite('white16')}, tách BatchNorm ở G và D: hướng phát triển ở chương 4. "
                  f"Posterior collapse: Bowman 2016 {cite('bowman16')}; Burda 2016 {cite('burda16')}."))


def _phan_cong(old, so):
    rows = [["Trần Hoàng Long", "AE, VAE; E1, E2", "AE, VAE, dữ liệu, kiến trúc, E1, E2"],
            ["Đào Duy Tân", "DCGAN; E4", "GAN, siêu tham số, E4, phân tích"],
            ["Nguyễn Thu Tươi", "Đo chất lượng; E6 đến E8", "Thước đo, E3, phần mở rộng"],
            ["Trương Tuấn Nghĩa", "Bộ chạy, nhật ký, E5; biên tập", "Chương 1, kế hoạch, hạn chế, chương 4"]]
    return (tbl(["Thành viên", "Phụ trách", "Trình bày"], rows, "dense")
            + callout("info", "Đóng góp chung", "Bộ mã PyTorch cho AE, VAE, DCGAN, CVAE, CGAN chạy lại bằng một lệnh; mọi bảng, hình, số đọc từ nhật ký.")
            + src("Báo cáo mục 1.2 và Phụ lục B. Công cụ AI Claude Code hỗ trợ viết mã, đã khai trong README và báo cáo."))


def _han_che(old, so):
    rows = [["Ba seed mỗi cấu hình", "Chênh lệch cỡ một độ lệch chuẩn không đủ để kết luận"],
            ["FID của torchvision", "Chỉ so sánh trong bài; FID gộp độ nét và độ phủ làm một số"],
            ["Ngân sách cố định 30 epoch", "Siêu tham số không chọn lại cho từng mô hình"],
            ["Bộ phân loại có sai số", "Histogram nhãn và cond_acc lệch cỡ sai số đó"]]
    return tbl(["Hạn chế", "Ảnh hưởng tới kết luận"], rows, "dense") + src("Báo cáo mục 3.2, đoạn Lỗi và hạn chế.")


BUILDERS = {"@boi_canh": _boi_canh, "@lo_trinh": _lo_trinh, "@phan_cong": _phan_cong, "@ae_vae": _ae_vae, "@gan": _gan,
            "@ke_hoach": _ke_hoach, "@e4": _e4, "@e7_e8": _e7_e8, "@vi_sao": _vi_sao, "@han_che": _han_che}


def _tai_lieu(n_part=2):
    """Danh mục tài liệu gọn: mỗi dòng một bài, chia n_part slide."""
    size = (len(REFS) + n_part - 1) // n_part
    out = []
    for k in range(n_part):
        part = REFS[k * size:(k + 1) * size]
        li = "".join(f'<li><span class="rn">[{k * size + i + 1}]</span> {r}</li>' for i, (_, r) in enumerate(part))
        out.append(("slide", "Tài liệu tham khảo", f'<div class="mdeck-slide th0" data-smax="1"><h2>Tài liệu tham khảo ({k + 1}/{n_part})</h2><ul class="reflist">{li}</ul></div>'))
    return out


def _tong_quan(so, n_of):
    """Một slide tổng quát: ba câu hỏi của báo cáo, thí nghiệm trả lời, câu trả lời có số đo."""
    rows = [["1. Chiều ẩn ảnh hưởng tới tái tạo và không gian ẩn của AE, VAE thế nào",
             _go(n_of("3.1 Chiều ẩn (E1): sai số tái tạo"), "E1, E2"),
             f"AE tái tạo tốt hơn rõ từ z = 32; VAE dừng giảm, chỉ dùng {so['au']} trên 128 chiều; nội suy VAE không mượt hơn AE"],
            ["2. Ba họ xếp hạng ra sao về chất lượng ảnh sinh",
             _go(n_of("3.1 FID của ba họ (E3) và biến thể GAN (E4)"), "E3, E5"),
             f"FID: GAN {so['gan']} &lt; VAE {so['vae']} &lt; AE {so['ae']}" + ("; giữ nguyên trên Fashion-MNIST" if so["e5"] else "")],
            ["3. Thành phần nào của DCGAN quyết định chất lượng và độ ổn định",
             _go(n_of("3.1 Bốn biến thể GAN (E4): độ ổn định"), "E4"),
             f"Chỉ bỏ BatchNorm làm FID tăng rõ ({so['nobn']} lần); không lượt nào hỏng"]]
    return (tbl(["Câu hỏi của báo cáo", "Thí nghiệm", "Câu trả lời"], rows, "dense")
            + callout("good", "Cách làm", f"Ba họ dùng chung một decoder, cùng dữ liệu, cùng 30 epoch, ba seed: {so['runs']} lượt chạy theo kế hoạch. "
                      f"Kết quả: {so['ok']} trên {so['goals']} mục tiêu đo được đạt."))


def _muc_luc(chap_ranges, pl_start, ref_start):
    li = "".join(f'<li>{_go(a, f"<b>{k}.</b> {CHUONG[k][0]}")}<span class="rng">slide {a} đến {b}</span>'
                 f'<div class="sub">{" · ".join(n for _, n in MUC[k])}</div></li>' for k, (a, b) in chap_ranges.items())
    li += (f'<li>{_go(ref_start, "Tài liệu tham khảo")}<span class="rng">slide {ref_start}, {ref_start + 1}</span></li>'
           f'<li>{_go(pl_start, "Phụ lục: ảnh và kết quả bổ sung, khảo sát siêu tham số")}<span class="rng">từ slide {pl_start}</span></li>')
    return f'<ol class="agenda">{li}</ol>'


def _divider(k, items, speakers):
    sub = "".join(f'<li>{_go(n, f"{m} {name}")}</li>' for m, name, n in items)
    return (f'<div class="mdeck-slide divider"><div class="dv"><div class="kicker">Chương {k}</div><h2>{CHUONG[k][0]}</h2>'
            f'<ul>{sub}</ul><p class="who">Trình bày: {", ".join(HO_TEN[x] for x in speakers)}</p></div></div>')


def _pl_index(groups):
    li = "".join(f'<li><b>{g}</b><div class="sub">' + " · ".join(_go(n, t.replace("PL ", "")) for t, n in its) + "</div></li>"
                 for g, its in groups.items())
    return f'<ul class="agenda pl">{li}</ul>'


# ------------------------------------------------------------------ dựng lại
def sap_xep(d, so, out_json):
    """d: Deck đã có đủ slide theo thứ tự cũ. Sắp lại theo dàn ý báo cáo; so: số cho slide tổng quan (chuỗi đã định dạng)."""
    old = {}
    cover = end = None
    refs = []
    for kind, sect, h in d.items:
        if kind == "cover":
            cover = (kind, sect, h)
        elif kind == "end":
            end = (kind, sect, h)
        else:
            t = _title(h)
            if not TAI_LIEU.match(t):
                old[t] = (kind, sect, h)
    need = {e[2] for e in BO_CUC if not e[2].startswith("@")} | {t for _, t, _n in PHU_LUC}
    missing = sorted(need - set(old))
    if missing:
        raise SystemExit("bo_cuc_bao_ve: không tìm thấy slide có tiêu đề:\n  " + "\n  ".join(missing))
    used = need | {"Ý tưởng năm 2014 vẫn nằm trong mô hình sinh 2026", "MNIST giúp tách riêng tác động của hàm mục tiêu",
                   "Cùng mã, cùng seed cho đúng cùng số"}
    print(f"bo_cuc_bao_ve: bỏ {len(set(old) - used)} slide cũ (đã gộp hoặc không trình bày):", "; ".join(sorted(set(old) - used)))
    new_html = {k: f(old, so) for k, f in BUILDERS.items()}
    refs = _tai_lieu()

    # 1) xếp thứ tự, tính số slide (cần cho mục lục và slide mở chương)
    seq = [("cover", None), ("agenda", None), ("overview", None)]
    for k in CHUONG:
        seq.append(("divider", k))
        seq += [("main", e) for e in BO_CUC if e[0] == k]
    seq += [("ref", r) for r in refs] + [("end", None), ("plindex", None)] + [("pl", e) for e in PHU_LUC]
    num = {}
    for i, (kind, e) in enumerate(seq, 1):
        if kind == "main":
            num[e[3]] = i
        elif kind == "pl":
            num[e[2]] = i
        elif kind == "divider":
            num[f"div{e}"] = i
        elif kind in ("plindex", "agenda", "overview"):
            num[kind] = i
        elif kind == "ref" and "ref" not in num:
            num["ref"] = i
    chap_ranges = {}
    for k in CHUONG:
        idx = [i for i, (kind, e) in enumerate(seq, 1) if (kind == "divider" and e == k) or (kind == "main" and e[0] == k)]
        chap_ranges[k] = (min(idx), max(idx))

    # 2) dựng HTML
    items, plan = [], []
    for i, (kind, e) in enumerate(seq, 1):
        if kind == "cover":
            items.append(cover)
            plan.append({"so": i, "loai": "bìa", "nguoi": NG})
        elif kind == "agenda":
            body = _muc_luc(chap_ranges, num["plindex"], num["ref"])
            items.append(("slide", "Nội dung", f'<div class="mdeck-slide th0" id="muc-luc"><h2>Nội dung trình bày</h2>{body}</div>'))
            plan.append({"so": i, "loai": "mục lục", "tieu_de": "Nội dung trình bày", "nguoi": NG})
        elif kind == "overview":
            body = _tong_quan(so, lambda t: num[t])
            items.append(("slide", "Tổng quan", f'<div class="mdeck-slide th0"><h2>Tổng quan: ba câu hỏi và câu trả lời</h2>'
                                                f'<p class="lead">Ba họ cùng decoder, cùng ngân sách: khác biệt đến từ hàm mục tiêu</p>{body}</div>'))
            plan.append({"so": i, "loai": "tổng quan", "tieu_de": "Tổng quan: ba câu hỏi và câu trả lời", "nguoi": NG})
        elif kind == "divider":
            sub = []
            ch = [x for x in BO_CUC if x[0] == e]
            for j, (m, name) in enumerate(MUC[e]):
                first = ch[j] if e == 4 else next(x for x in ch if x[1] == m)     # chương 4 không chia mục con có số
                sub.append(("" if e == 4 else m, name, num[first[3]]))
            speakers = []
            for x in BO_CUC:
                if x[0] == e and x[4] not in speakers:
                    speakers.append(x[4])
            items.append(("divider", CHUONG[e][1], _divider(e, sub, speakers)))
            plan.append({"so": i, "loai": "mở chương", "chuong": e, "tieu_de": f"Chương {e}. {CHUONG[e][0]}", "nguoi": BO_CUC[[x[0] for x in BO_CUC].index(e)][4]})
        elif kind == "main":
            k, m, t_old, t_new, who = e[:5]
            if t_old.startswith("@"):
                lead = LEAD[t_old] or f"Đủ {so['runs']} lượt theo kế hoạch, không lượt nào hỏng; chạy lại cho đúng cùng số"
                h = f'<div class="mdeck-slide th0"><h2>{t_new}</h2><p class="lead">{lead}</p>{new_html[t_old]}</div>'
            else:
                _, _, h0 = old[t_old]
                lead = e[5] if len(e) > 5 else t_old
                h = _retitle(h0, t_new, lead)
            items.append(("slide", CHUONG[k][1], h))
            plan.append({"so": i, "loai": "nội dung", "chuong": k, "muc": m, "tieu_de": t_new, "dan": lead, "tieu_de_cu": t_old, "nguoi": who})
        elif kind == "ref":
            items.append(e)
            plan.append({"so": i, "loai": "tài liệu", "tieu_de": _title(e[2]), "nguoi": NG})
        elif kind == "end":
            items.append(end)
            plan.append({"so": i, "loai": "kết", "nguoi": NG})
        elif kind == "plindex":
            groups = {}
            for g, _t, tn in PHU_LUC:
                groups.setdefault(g, []).append((tn, num[tn]))
            items.append(("slide", "Phụ lục", f'<div class="mdeck-slide th0" id="phu-luc"><h2>Phụ lục: mở khi trả lời câu hỏi</h2>'
                                              f'<p class="lead">Ảnh và kết quả bổ sung, khảo sát siêu tham số; bấm để tới slide</p>{_pl_index(groups)}</div>'))
            plan.append({"so": i, "loai": "mục lục phụ lục", "tieu_de": "Phụ lục", "nguoi": "khi được hỏi"})
        elif kind == "pl":
            g, t_old, t_new = e
            _, _, h0 = old[t_old]
            lead = t_old.replace("Phụ lục: ", "")
            items.append(("slide", "Phụ lục " + g.split(".")[0], _retitle(h0, t_new, lead[0].upper() + lead[1:])))
            plan.append({"so": i, "loai": "phụ lục", "nhom": g, "tieu_de": t_new, "dan": lead, "tieu_de_cu": t_old, "nguoi": "khi được hỏi"})
    d.items = items
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump({"slide": plan, "chuong": {k: list(v) for k, v in chap_ranges.items()}, "phu_luc": num["plindex"], "tai_lieu": num["ref"]},
              open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return plan
