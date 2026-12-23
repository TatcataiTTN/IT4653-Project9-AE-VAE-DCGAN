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
    3: [("3.1", "Kết quả E1 đến E8"), ("3.2", "Phân tích và thảo luận"), ("3.3", "Kiểm chứng: E10 đến E15"),
        ("3.4", "Đo trực tiếp: E16 đến E18, E9")],
    4: [("4", "Đối chiếu năm mục tiêu"), ("4", "Độ vững và sự cố của GAN"), ("4", "Độ mờ, nội suy, siêu tham số"), ("4", "Hướng phát triển")],
}

# (chương, mục, tiêu đề cũ hoặc "@tên slide gộp", tiêu đề mới, người nói[, dòng dẫn thay câu cũ]).
# Bản rút gọn 30/11/2026: khoảng 30 slide chính; slide nào không có ở BO_CUC hay PHU_LUC thì bỏ (in danh sách khi dựng).
BO_CUC = [
    (1, "1.1", "@boi_canh", "1.1 Bối cảnh và động lực", NG),
    (1, "1.1", "@lo_trinh", "1.1 Lộ trình phát triển của AE, VAE, GAN", NG),
    (1, "1.2", "@phan_cong", "1.2 Đóng góp và phân công", NG),
    (1, "1.3", "Năm mục tiêu đo được đặt trước khi chạy", "1.3 Mục tiêu đo được M1 đến M5", NG),

    # Chia khối nói liền (01/12/2026): Tân nói 2.1 đến 2.3 (đến tối ưu), Long nói CVAE/CGAN, mã nguồn, nhật ký và E1, E2,
    # Tươi nói phần so sánh, mở rộng, phân tích. Slide nào người nói không phải người làm: ghi người làm ở LAM bên dưới.
    (2, "2.1", "@ae_vae", "2.1 Autoencoder và VAE", TA),
    (2, "2.1", "@gan", "2.1 GAN và DCGAN", TA),
    (2, "2.1", "@ham_mat_mat", "2.1 Hàm mất mát của ba họ", TA),
    (2, "2.1", "FID và FD-MNIST khác nhau ở bộ đặc trưng", "2.1 Chỉ số đánh giá: FID và FD-MNIST", TA,
     "FID và FD-MNIST cùng công thức Fréchet, chỉ khác bộ trích đặc trưng; càng thấp, ảnh sinh càng gần ảnh thật"),
    (2, "2.2", "@du_lieu", "2.2 Dữ liệu: MNIST, Fashion-MNIST, CelebA", TA),
    (2, "2.3", "@io", "2.3 Đầu vào và đầu ra của từng mô hình", TA),
    (2, "2.3", "Encoder nén 28×28 về 7×7, decoder dựng ngược lại", "2.3 Kiến trúc AE, VAE: encoder và decoder", TA,
     "Một decoder dùng chung: AE, VAE dùng để giải mã, GAN dùng làm bộ sinh"),
    (2, "2.3", "G là decoder cộng tanh; D chấm thật hay giả bằng một logit", "2.3 Kiến trúc DCGAN: generator và discriminator", TA),
    (2, "2.3", "@toi_uu", "2.3 Tối ưu: Adam, learning rate, β₁", TA),
    (2, "2.3", "Nhãn vào CVAE và CGAN bằng one-hot và 10 kênh ảnh", "2.3 Kiến trúc CVAE và CGAN: thêm nhãn", LO),
    (2, "2.3", "@ke_hoach", "2.3 Luồng chạy, kế hoạch và tái lập", LO),
    (2, "2.3", "@nhat_ky", "2.3 Nhật ký chạy và thời gian huấn luyện", LO),
    (2, "2.3", "@danh_muc", "2.3 Danh mục thí nghiệm", LO),

    (3, "3.1", "VAE dừng giảm sai số tái tạo từ z = 32", "3.1 Chiều ẩn (E1): sai số tái tạo", LO),
    (3, "3.1", "VAE z = 128 chỉ dùng khoảng 31 trên 128 chiều", "3.1 Chiều ẩn (E1): KL và số chiều hoạt động", LO,
     "Ở z = 128, VAE chỉ dùng khoảng 31 chiều; các chiều còn lại không mang thông tin về ảnh"),
    (3, "3.1", "Nội suy của VAE chưa mượt hơn AE", "3.1 Nội suy giữa hai ảnh (E2)", LO,
     "Với tám cặp ảnh, ảnh giữa đường của VAE không dễ nhận ra hơn của AE"),
    (3, "3.1", "GAN cho FID thấp nhất ở z = 32", "3.1 FID của ba họ (E3) và biến thể GAN (E4)", TU),
    (3, "3.1", "GAN sinh ảnh nét hơn VAE và AE", "3.1 So sánh ba họ (E3): ảnh sinh", TU),
    (3, "3.1", "@e4", "3.1 Baseline và ba biến thể GAN (E4)", TU),
    (3, "3.1", "Fashion-MNIST: GAN giữ chi tiết, VAE đúng dáng nhưng mờ", "3.1 Mở rộng (E5): Fashion-MNIST", TU),
    (3, "3.1", "@e7_e8", "3.1 Mở rộng (E7, E8): bất thường và sinh theo nhãn", TU),
    (3, "3.2", "@vi_sao", "3.2 Phân tích: vì sao có các kết quả trên", TU),
    (3, "3.2", "@han_che", "3.2 Lỗi và hạn chế", TU),

    # Mục 3.3 (đợt 2, 16/12/2026): Nghĩa thiết kế, chạy và trình bày; nội dung ở dot2_slides.py
    (3, "3.3", "@d2_tong", "3.3 Kiểm chứng: năm câu hỏi, sáu thí nghiệm", NG),
    (3, "3.3", "@d2_e10", "3.3 Đánh đổi nén và tái tạo của VAE (E10)", NG),
    (3, "3.3", "@d2_e11a", "3.3 Ba sự cố của GAN (E11): gradient biến mất", NG),
    (3, "3.3", "@d2_e11b", "3.3 Ba sự cố của GAN (E11): mode collapse và R1", NG),
    (3, "3.3", "@d2_e12", "3.3 So sánh chính với năm seed (E12)", NG),
    (3, "3.3", "@d2_e13", "3.3 Tiến trình sụp đổ (E13)", NG),
    (3, "3.3", "@d2_e14", "3.3 Cùng chi phí tính toán (E14)", NG),
    (3, "3.3", "@d2_e15", "3.3 Bản đồ tốc độ học (E15)", NG),

    # Mục 3.4 (đợt 3, 18/12/2026): E16 anh Long, E17 anh Tân, E18 chị Tươi giải thích và trình bày; Nghĩa mở đầu và nói E9.
    # Mã và toàn bộ lượt chạy do Nghĩa làm (ghi ở slide tổng quan 3.4 và Phụ lục B của báo cáo). Nội dung ở dot3_slides.py.
    (3, "3.4", "@d3_tong", "3.4 Đo trực tiếp: nội suy, cân bằng G và D, độ mờ, siêu tham số", NG),
    (3, "3.4", "@d3_e16", "3.4 Nội suy tuyến tính và nội suy cầu (E16)", LO),
    (3, "3.4", "@d3_e17", "3.4 Cân bằng G và D (E17)", TA),
    (3, "3.4", "@d3_e18a", "3.4 Ảnh VAE mờ vì đâu (E18): độ nét và FID", TU),
    (3, "3.4", "@d3_e18b", "3.4 Ảnh VAE mờ vì đâu (E18): hai cơ chế", TU),
    (3, "3.4", "@d3_e9a", "3.4 Khảo sát siêu tham số (E9): VAE và GAN", NG),
    (3, "3.4", "@d3_e9b", "3.4 Khảo sát siêu tham số (E9): bất thường theo chiều ẩn", NG),

    (4, "4", "4 trên 5 mục tiêu đo được đạt", "4. Kết luận: đối chiếu năm mục tiêu", NG),
    (4, "4", "@d2_ket_luan", "4. Kết luận: độ vững và các sự cố của GAN", NG),
    (4, "4", "@d3_ket_luan", "4. Kết luận: độ mờ, nội suy và siêu tham số", NG),
    (4, "4", "@huong_moi", "4. Hướng phát triển", NG),
]

# Người làm (khi khác người nói): người làm kiểm tra chéo lời nói trước buổi bảo vệ và trả lời câu hỏi về slide đó.
LAM = {
    "2.1 Autoencoder và VAE": LO, "2.1 Chỉ số đánh giá: FID và FD-MNIST": TU, "2.2 Dữ liệu: MNIST, Fashion-MNIST, CelebA": LO,
    "2.3 Đầu vào và đầu ra của từng mô hình": LO, "2.3 Kiến trúc AE, VAE: encoder và decoder": LO,
    "2.3 Kiến trúc CVAE và CGAN: thêm nhãn": TU, "2.3 Danh mục thí nghiệm": NG,
    "2.3 Luồng chạy, kế hoạch và tái lập": NG, "2.3 Nhật ký chạy và thời gian huấn luyện": NG,
    "3.1 Baseline và ba biến thể GAN (E4)": TA, "3.2 Phân tích: vì sao có các kết quả trên": TA, "3.2 Lỗi và hạn chế": NG,
}

# Phụ lục: (nhóm, tiêu đề cũ, tiêu đề mới). Mở khi trả lời câu hỏi.
PHU_LUC = [
    ("A. Kết quả bổ sung", "Ảnh sinh theo z: AE xấu đi khi z lớn, VAE giữ ổn định", "PL E1: ảnh sinh theo chiều ẩn"),
    ("A. Kết quả bổ sung", "Ở z = 2, mã VAE gọn quanh gốc hơn mã AE", "PL E2: bản đồ ẩn ở z = 2"),
    ("A. Kết quả bổ sung", "CelebA 64 × 64: VAE mờ mà mượt, DCGAN nét nhưng méo", "PL E6: ảnh sinh CelebA"),
    ("A. Kết quả bổ sung", "@d3_pl_e16", "PL E16: ví dụ đường nội suy"),
    ("A. Kết quả bổ sung", "@d3_pl_e17", "PL E17: ảnh sinh ở epoch 30"),
    ("B. Siêu tham số và mã nguồn", "Khảo sát 104 lượt, chọn theo tập kiểm định", "PL E9: phân công khảo sát siêu tham số"),
    ("B. Siêu tham số và mã nguồn", "Phụ lục: một lệnh chạy đi tới bảng trong báo cáo thế nào", "PL: luồng chạy từ kế hoạch tới báo cáo"),
    ("B. Siêu tham số và mã nguồn", "Phụ lục: sơ đồ lớp UML của mã mô hình", "PL: sơ đồ lớp các module"),
]
# Bộ chính 12 slide (đề bài: slide bảo vệ 8–12 slide). Bìa + 11 slide nội dung theo thứ tự nói; bộ đầy đủ là slide dự phòng.
GON = [
    ("1.2 Đóng góp và phân công", "1. Đóng góp và phân công"),
    ("2.1 Hàm mất mát của ba họ", "2. Hàm mất mát của AE, VAE, GAN"),
    ("3.1 Chiều ẩn (E1): sai số tái tạo", "3. Chiều ẩn và tái tạo (E1)"),
    ("3.1 Nội suy giữa hai ảnh (E2)", "4. Nội suy AE và VAE (E2)"),
    ("3.1 FID của ba họ (E3) và biến thể GAN (E4)", "5. FID của ba họ (E3) và biến thể GAN (E4)"),
    ("3.1 So sánh ba họ (E3): ảnh sinh", "6. Ảnh sinh của ba họ ở cùng epoch (E3)"),
    ("3.3 Ba sự cố của GAN (E11): mode collapse và R1", "7. GAN hỏng khi nào (E11)"),
    ("3.4 Nội suy tuyến tính và nội suy cầu (E16)", "8. Nội suy cầu (E16)"),
    ("3.4 Cân bằng G và D (E17)", "9. Cân bằng G và D (E17)"),
    ("3.4 Ảnh VAE mờ vì đâu (E18): độ nét và FID", "10. Ảnh VAE mờ vì đâu (E18)"),
    ("@ket_luan_gon", "11. Kết luận: năm câu hỏi và câu trả lời"),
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
import dot2_slides as D2S                       # noqa: E402
import dot3_slides as D3S                       # noqa: E402
D2S.BUILDERS.update(D3S.BUILDERS)               # slide mục 3.4 dựng cùng cơ chế với mục 3.3
D2S.LEAD.update(D3S.LEAD)

LEAD = {
    "@boi_canh": "Ý tưởng của ba họ vẫn nằm trong mô hình sinh hiện nay",
    "@lo_trinh": "Nhóm cài đặt các mốc gốc (đỏ, ✓); các mốc sau là hướng phát triển tiếp",
    "@ham_mat_mat": "AE, VAE học tái tạo từng pixel; GAN học qua phán xét của D",
    "@du_lieu": "Ba bộ dữ liệu ảnh nhỏ; tập test chỉ mở để báo cáo",
    "@io": "AE, VAE nhận ảnh; G của GAN nhận nhiễu; cả ba trả ra ảnh 28 × 28",
    "@toi_uu": "AE, VAE dùng Adam mặc định; GAN dùng tốc độ học (lr) 2 · 10⁻⁴, β₁ = 0,5 theo DCGAN",
    "@nhat_ky": "Mỗi lượt huấn luyện hoặc đo ghi một dòng; GAN tốn gấp đôi thời gian AE, VAE",
    "@danh_muc": "E1 đến E8 theo đề bài; E10 đến E15 kiểm chứng; E16 đến E18 và E9 đo thêm",
    "@phan_cong": "Bốn người, mỗi người một phần đề bài và một thí nghiệm bổ sung",
    "@ae_vae": "AE chỉ học tái tạo; VAE thêm số hạng KL để lấy mẫu được từ 𝒩(0, I)",
    "@gan": "G và D học ngược chiều nhau; DCGAN thêm các lựa chọn giữ huấn luyện ổn định",
    "@ke_hoach": None,          # dùng tiêu đề cũ của slide các lượt chạy
    "@e4": "Không lượt GAN nào hỏng trong 12 lượt; bỏ BatchNorm làm GAN chậm ra chữ số",
    "@e7_e8": "AE phát hiện chữ số lạ ở mức vừa phải, thất bại với chữ số 1; CVAE, CGAN sinh đúng chữ số yêu cầu",
    "@vi_sao": "KL giới hạn thông tin của VAE; BCE từng pixel làm ảnh mờ; BatchNorm giữ GAN ổn định",
    "@han_che": "Ba hạn chế đầu đã được đo lại; sai số của bộ phân loại vẫn còn",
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


REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))


def _kpis(items, ncol):
    return f'<div class="kpis" style="grid-template-columns:repeat({ncol},1fr)">' + "".join(
        f'<div class="kpi"><b>{a}</b><span>{b}</span></div>' for a, b in items) + "</div>"


def _du_lieu(old, so):
    return (cols(img("F01_du_lieu.png", 600),
                 _kpis([("55 000 / 5 000", "ảnh MNIST huấn luyện / kiểm định, chia cố định"),
                        ("10 000", "ảnh test: chỉ mở một lần để báo cáo"),
                        ("1 × 28 × 28", "ảnh xám, giá trị [0, 1]; mười lớp"),
                        ("Fashion-MNIST", "cùng khổ, có vân vải: kiểm lại ở E5"),
                        ("CelebA 64 × 64", "ảnh mặt người màu, 3 kênh: E6, một seed"),
                        ("seed 0, 1, 2", "ba seed cho mọi cấu hình MNIST")], 2), "600px 1fr")
            + src(f"Hình: 8 ảnh đầu mỗi lớp trong tập test. Nguồn: LeCun 1998 {cite('lecun98')}; Xiao 2017 {cite('xiao17')}; Liu 2015 {cite('liu15')}."))


def _io(old, so):
    def row(lab, name):
        return f'<div class="iorow"><span>{lab}</span><img src="img/{name}" style="width:calc(300px*var(--ik,1))"></div>'
    chips = "".join(f'<div class="chip" style="background:{c}">{t}</div>' for t, c in
                    (("AE", "#2b6cb0"), ("VAE", "#7557b0"), ("DCGAN", "#c0443f")))
    flow = (f'<div class="io"><div class="iob"><div class="h">Đầu vào</div>'
            f'<img src="img/io_that.png" style="width:calc(300px*var(--ik,1))">'
            f'<p>ảnh x: 1 × 28 × 28 trong [0, 1] (GAN: [−1, 1])</p><p>z ∼ 𝒩(0, I), 32 chiều; nhãn y one-hot</p></div>'
            f'<div class="iomid"><div class="ar">huấn luyện 30 epoch →</div>{chips}<div class="ar">→ sinh 10 000 ảnh</div></div>'
            f'<div class="iob"><div class="h">Đầu ra: ảnh sinh (epoch 30, seed 0)</div>{row("AE", "io_ae.png")}{row("VAE", "io_vae.png")}{row("GAN", "io_gan.png")}</div></div>')
    rows = [["AE", "ảnh x", "mã z (32), ảnh x̂", "473 281"],
            ["VAE", "ảnh x", "μ, log σ², mẫu z, ảnh x̂", "573 665"],
            ["DCGAN", "G: nhiễu z; D: ảnh", "G: ảnh trong [−1, 1]; D: một logit", "339 521 + 138 817"],
            ["CVAE, CGAN", "thêm nhãn y", "ảnh đúng chữ số yêu cầu", "641 505; 402 241 + 149 057"]]
    return (flow + tbl(["Mô hình", "Đầu vào", "Đầu ra", "Số tham số (z = 32)"], rows, "dense")
            + src("Mỗi lượt ghi ra: trọng số mô hình, lịch sử loss theo epoch, ảnh mẫu theo epoch và một dòng nhật ký."))


def _ham_mat_mat(old, so):
    rows = [["AE", "BCE(x̂, x), cộng trên 784 pixel", "Tái tạo đúng từng pixel", "không"],
            ["VAE", "BCE + KL(q(z|x) ‖ 𝒩(0, I)) = −ELBO", "Thêm prior để lấy mẫu được", "trọng số KL β = 1"],
            ["GAN: D", "BCE(D(x), 1) + BCE(D(G(z)), 0)", "Phân biệt ảnh thật, ảnh giả", "nhãn thật 1"],
            ["GAN: G", "BCE(D(G(z)), 1) = −log D(G(z))", "Không bão hòa khi D thắng", "không"]]
    return (tbl(["Mô hình", "Hàm mất mát", "Ý tưởng", "Tham số"], rows, "dense")
            + img("loss_thuc_te.png", 1080)
            + src(f"Trung bình 3 seed, z = 32; nét chấm: mức cân bằng 2 log 2 (D), log 2 (G). CVAE, CGAN ghép thêm nhãn y. Nguồn: Kingma 2014 {cite('kingma14')}; Goodfellow 2014 {cite('goodfellow14')}."))


def _toi_uu(old, so):
    rows = [["AE, VAE", "Adam", "10⁻³", "0,9", "Mặc định của Adam"],
            ["GAN: G và D", "Adam", "2 · 10⁻⁴", "0,5", "lr 10⁻³ quá lớn; β₁ = 0,9 dao động (DCGAN)"],
            ["Một biến thể GAN", "Adam", "D: 10⁻³", "0,5", "Kiểm khi D học nhanh hơn G"]]
    return (tbl(["Mô hình", "Tối ưu", "lr", "β₁", "Vì sao"], rows, "dense")
            + img("lr_thuc_te.png", 1080)
            + src("Hình: E4 (slide sau), trung bình 3 seed, dải mờ là khoảng giữa các seed; chấm đen là FID từng seed. Chung: batch 128, 30 epoch, β₂ = 0,999. "
                  f"Nguồn: Kingma, Ba 2015 {cite('adam15')}; Radford 2016 {cite('radford16')}."))


def _nhat_ky(old, so):
    import csv as _csv
    rows = list(_csv.DictReader(open(os.path.join(REPO, "nhat_ky_thi_nghiem.csv"), encoding="utf-8")))
    hrs = sum(float(r["train_time_s"]) for r in rows if r["train_time_s"]) / 3600
    ok = sum(r["status"] == "ok" for r in rows)
    vn = lambda x, d=1: f"{x:.{d}f}".replace(".", ",")
    pick = ["E1-AE-z32-s0", "E1-VAE-z32-s0", "E4-DCGAN-z32-baseline-s0", "E4-DCGAN-z32-baseline-s0-eval", "E4-DCGAN-z32-no_bn-s0-eval"]
    by = {r["run_id"]: r for r in rows}
    lines = ["run_id                          giây    FID"] + [
        f"{k:<30}{vn(float(by[k]['train_time_s'])):>6}  {vn(float(by[k]['fid'])) if by[k]['fid'] else '–':>5}" for k in pick if k in by]
    code = '<pre class="code" style="font-size:calc(20px*var(--s,1))">' + "\n".join(lines) + "</pre>"
    del code
    return (_kpis([(str(len(rows)), "dòng nhật ký, 26 cột"), (f"{so['runs']}", "lượt theo kế hoạch, đều chạy xong"),
                   (str(len(rows) - ok), "lượt hỏng: E9 dùng SGD lr 10⁻²"), (f"{vn(hrs)} giờ", "GPU T4, mọi dòng nhật ký (huấn luyện, đo, chạy lại)")], 4)
            + cols(img("thoi_gian.png", 600),
                   callout("info", "Một dòng nhật ký ghi gì", "Cấu hình, seed, commit git, thiết bị, thời gian huấn luyện, sai số tái tạo, KL, FID, AUROC.")
                   + callout("warn", "Lượt hỏng vẫn được ghi", "Ba lượt SGD phân kỳ ngay epoch đầu; nhóm giữ chúng như một kết quả của khảo sát."), "600px 1fr")
            + src("Mỗi chấm là một lượt huấn luyện (không tính lượt đo)."))


def _ae_vae(old, so):
    return (formula("AE: &nbsp; x̂ = g<sub>θ</sub>(f<sub>φ</sub>(x)), &nbsp; L<sub>AE</sub> = BCE(x̂, x)", 30)
            + formula("VAE: &nbsp; L<sub>VAE</sub> = BCE(x̂, x) + KL(q<sub>φ</sub>(z|x) ‖ 𝒩(0, I)) = −ELBO, &nbsp; ELBO ≤ log p(x)", 30)
            + formula("Đổi biến: &nbsp; z = μ + σ ⊙ ε, &nbsp; ε ∼ 𝒩(0, I)", 30)
            + cols(callout("info", "AE", "AE không có prior trên z, nên nhóm lấy mẫu từ một Gaussian khớp lên mã của tập huấn luyện."),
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
    import csv as _csv
    plan = list(_csv.DictReader(open(os.path.join(REPO, "ke_hoach_lan_chay.csv"), encoding="utf-8")))
    buoc = [("1. Kế hoạch", f"{len(plan)} lượt viết trước khi chạy: cấu hình, seed, số epoch"),
            ("2. Huấn luyện trên GPU Kaggle", "đặt seed, chế độ tất định; mỗi lượt ghi một dòng nhật ký"),
            ("3. Đo", "sinh 10 000 ảnh với cùng nhiễu; FID, FD-MNIST, nhãn ảnh sinh"),
            ("4. Tổng hợp", "gộp nhật ký thành bảng, hình; báo cáo và slide đọc cùng nguồn")]
    flow = '<div class="kpis" style="grid-template-columns:repeat(4,1fr)">' + "".join(
        f'<div class="kpi"><b style="font-size:calc(24px*var(--s,1))">{a}</b><span>{b}</span></div>' for a, b in buoc) + "</div>"
    return (flow
            + callout("good", "Chạy lại cho cùng số", html.unescape(re.sub(r"<.*?>", "", good[0])).strip() if good else "Cùng mã, cùng seed cho cùng con số.")
            + src("Sơ đồ chi tiết các lệnh và tệp ở phụ lục."))


def _e4(old, so):
    return (img("F10_gan_bn_theo_epoch.png", 1000)
            + cols(callout("good", "Không mode collapse", "12 lượt (4 biến thể × 3 seed) đều sinh đủ 10 chữ số; loss của D và G không phân kỳ."),
                   callout("warn", "Bỏ BatchNorm", f"Epoch 1 có sọc ngang, epoch 5 còn méo; FID cuối gấp {so['nobn']} lần baseline."))
            + src("Cùng nhiễu, seed 0, z = 32; trên là baseline, dưới là bỏ BatchNorm. Nguồn: results/E4-DCGAN-z32-*."))


def _e7_e8(old, so):
    e = so["ext"]
    return (cols(img("auroc_nho.png", 600), img("cond_grids_gon.png", 560), "600px 1fr")
            + cols(callout("warn", "E7: AE làm bộ phát hiện bất thường", f"AUROC trung bình {e['au']}; chữ số 1 chỉ {e['au1']}. AUROC 1 là tách hoàn toàn, 0,5 là đoán bừa."),
                   callout("good", "E8: sinh theo nhãn, 1 seed", f"Tỉ lệ ảnh sinh đúng chữ số yêu cầu: CGAN {e['cg']}, CVAE {e['cv']}; mỗi hàng một chữ số."), "600px 1fr")
            + src(f"E7: AE z = 32 học trên chín chữ số, điểm bất thường là sai số tái tạo; hiện tượng tương tự ở Nalisnick 2019 {cite('nalisnick19')}. "
                  f"E8: Kingma 2014 {cite('kingma14b')}, Mirza 2014 {cite('mirza14')}."))


def _vi_sao(old, so):
    rows = [["AE tái tạo tốt hơn VAE từ z = 32", f"KL dừng quanh {so['kl']} nat; VAE dùng {so['au']} trên 128 chiều",
             "KL giới hạn thông tin mã giữ về ảnh"],
            ["Nội suy VAE chưa tốt hơn AE (8 cặp)", f"Độ tin cậy thấp nhất: VAE {so['mv']}, AE {so['ma']}",
             "Decoder trả về nét trung bình; điểm giữa đường lệch khỏi vùng prior"],
            ["GAN có FID thấp nhất", "Ảnh VAE mờ, nhiều ảnh AE đứt nét", "BCE từng pixel cho ảnh trung bình; D phạt ảnh mờ"],
            ["Bỏ BatchNorm làm FID tăng", f"FID gấp {so['nobn']} lần; ảnh epoch 1 có sọc", "Mất cơ chế giữ thang kích hoạt theo batch"]]
    return (tbl(["Kết quả", "Bằng chứng đo được", "Giải thích của nhóm"], rows, "dense")
            + src(f"Đã đo lại: KL bằng β-VAE {cite('higgins17')} ở E10; nội suy cầu {cite('white16')} ở E16; hàm tái tạo ở E18. Tách BatchNorm ở G và D: hướng phát triển. "
                  f"Posterior collapse: Bowman 2016 {cite('bowman16')}; Burda 2016 {cite('burda16')}."))


def _phan_cong(old, so):
    """Khớp Bảng B.1 của báo cáo: phần phụ trách, thí nghiệm bổ sung, kiểm tra chéo, tỉ lệ đóng góp."""
    rows = [["Trần Hoàng Long", "AE, VAE: chiều ẩn (E1), nội suy (E2)", "E16 nội suy cầu", "Nguyễn Thu Tươi", "25%"],
            ["Đào Duy Tân", "DCGAN, bốn biến thể, mode collapse (E4)", "E17 cân bằng G và D", "Trần Hoàng Long", "25%"],
            ["Nguyễn Thu Tươi", "Đo chất lượng (FID), mở rộng E6 đến E8", "E18 độ mờ của VAE", "Trương Tuấn Nghĩa", "25%"],
            ["Trương Tuấn Nghĩa", "Bộ chạy, nhật ký, Fashion-MNIST (E5); mã và lượt chạy E9 đến E18", "E10 đến E15", "Đào Duy Tân", "25%"]]
    return (tbl(["Thành viên", "Phụ trách", "Thí nghiệm bổ sung", "Kiểm tra chéo bài của", "Tỉ lệ"], rows, "dense")
            + callout("info", "Đóng góp chung", "Bộ mã PyTorch cho năm mô hình, chạy lại bằng một lệnh; mọi số đọc từ nhật ký.")
            + src("Claude Code hỗ trợ viết mã và soạn nháp, đã khai trong README và Phụ lục B của báo cáo."))


def _han_che(old, so):
    rows = [["Ba seed mỗi cấu hình", "Chênh lệch cỡ một độ lệch chuẩn không đủ để kết luận", "E12: so sánh chính với 5 seed"],
            ["FID của torchvision", "Chỉ so sánh trong bài; FID gộp độ nét và độ phủ", "E12: thêm precision, recall"],
            ["Ngân sách cố định 30 epoch", "Siêu tham số không chọn lại cho từng mô hình", "E14: cùng giây GPU; E15: lưới lr; E9: chọn lại trên tập kiểm định"],
            ["Bộ phân loại có sai số", "Histogram nhãn và tỉ lệ sinh đúng nhãn lệch cỡ sai số đó", "Chưa xử lý"]]
    return tbl(["Hạn chế", "Ảnh hưởng tới kết luận", "Đã xử lý ở"], rows, "dense")


def _danh_muc(old, so):
    """Bảng tra mã thí nghiệm, ba nhóm; số lượt đếm từ ke_hoach_lan_chay.csv."""
    import csv as _csv
    plan = list(_csv.DictReader(open(os.path.join(REPO, "ke_hoach_lan_chay.csv"), encoding="utf-8")))
    cnt = lambda ids: sum(r["experiment"] in ids for r in plan)
    nhom = [("Theo đề bài", ["E1", "E2", "E3", "E4"],
             [("E1", "chiều ẩn"), ("E2", "bản đồ ẩn, nội suy"), ("E3", "so ba họ bằng FID"), ("E4", "baseline và ba biến thể GAN")]),
            ("Mở rộng", ["E5", "E6", "E7", "E8"],
             [("E5", "Fashion-MNIST"), ("E6", "CelebA 64 × 64"), ("E7", "phát hiện chữ số lạ"), ("E8", "sinh theo nhãn")]),
            ("Kiểm chứng, mục 3.3, Phụ lục F", [f"E{i}" for i in range(10, 16)],
             [("E10", "trọng số KL β"), ("E11", "ba sự cố của GAN"), ("E12", "năm seed"), ("E13", "sụp đổ theo thời gian"),
              ("E14", "cùng giây GPU"), ("E15", "lưới tốc độ học")]),
            ("Đo trực tiếp, mục 3.3, Phụ lục F", ["E16", "E17", "E18", "E9"],
             [("E16", "nội suy cầu"), ("E17", "cân bằng G và D"), ("E18", "hàm tái tạo, độ mờ"), ("E9", "khảo sát siêu tham số")])]
    ma = '<span style="color:#ce1628;font-weight:700">{}</span> {}'
    box = "".join(f'<div class="kpi" style="text-align:left"><b style="font-size:calc(24px*var(--s,1))">{t} · {cnt(ids)} lượt</b>'
                  + "<span>" + "<br>".join(ma.format(m, x) for m, x in its) + "</span></div>"
                  for t, ids, its in nhom)
    return (f'<div class="kpis" style="grid-template-columns:repeat(4,1fr)">{box}</div>'
            + src("E2, E3 đo trên mô hình có sẵn. E9 có trong kế hoạch từ đầu, chạy cùng E16 đến E18."))


BUILDERS = {"@danh_muc": _danh_muc, "@boi_canh": _boi_canh, "@lo_trinh": _lo_trinh, "@du_lieu": _du_lieu, "@io": _io, "@ham_mat_mat": _ham_mat_mat,
            "@toi_uu": _toi_uu, "@nhat_ky": _nhat_ky, "@phan_cong": _phan_cong, "@ae_vae": _ae_vae, "@gan": _gan,
            "@ke_hoach": _ke_hoach, "@e4": _e4, "@e7_e8": _e7_e8, "@vi_sao": _vi_sao, "@han_che": _han_che}


def _tai_lieu(n_part=3):
    """Danh mục tài liệu gọn: mỗi dòng một bài, chia n_part slide."""
    size = (len(REFS) + n_part - 1) // n_part
    out = []
    for k in range(n_part):
        part = REFS[k * size:(k + 1) * size]
        li = "".join(f'<li><span class="rn">[{k * size + i + 1}]</span> {r}</li>' for i, (_, r) in enumerate(part))
        out.append(("slide", "Tài liệu tham khảo", f'<div class="mdeck-slide th0" data-smax="{1 if n_part < 3 else 1.3}"><h2>Tài liệu tham khảo ({k + 1}/{n_part})</h2><ul class="reflist">{li}</ul></div>'))
    return out


def _tong_quan(so, n_of):
    """Một slide tổng quát: ba câu hỏi của báo cáo, thí nghiệm trả lời, câu trả lời có số đo."""
    rows = [["1. Chiều ẩn ảnh hưởng thế nào tới AE, VAE",
             _go(n_of("3.1 Chiều ẩn (E1): sai số tái tạo"), "E1, E2"),
             f"AE tái tạo tốt hơn VAE từ z = 32; VAE chỉ dùng {so['au']}/128 chiều"],
            ["2. Ba họ xếp hạng ra sao về ảnh sinh",
             _go(n_of("3.1 FID của ba họ (E3) và biến thể GAN (E4)"), "E3, E5"),
             f"FID: GAN {so['gan']} &lt; VAE {so['vae']} &lt; AE {so['ae']}" + ("; giữ nguyên trên Fashion-MNIST" if so["e5"] else "")],
            ["3. Thành phần nào của DCGAN quan trọng",
             _go(n_of("3.1 Baseline và ba biến thể GAN (E4)"), "E4"),
             f"Chỉ bỏ BatchNorm làm FID tăng rõ ({so['nobn']} lần)"],
            ["4. Kết luận có vững, GAN hỏng khi nào",
             _go(n_of("3.3 Kiểm chứng: năm câu hỏi, sáu thí nghiệm"), "E10 đến E15"),
             "Vững; GAN hỏng khi loss bão hòa, bỏ mẹo DCGAN"],
            ["5. Độ mờ, nội suy, siêu tham số",
             _go(n_of("3.4 Đo trực tiếp: nội suy, cân bằng G và D, độ mờ, siêu tham số"), "E16 đến E18, E9"),
             f"Độ mờ do hàm tái tạo (L1: FID {D3S.n('e18.vae.l1.fid.m')}); nội suy cầu giúp VAE"]]
    return (tbl(["Câu hỏi của báo cáo", "Thí nghiệm", "Câu trả lời"], rows, "dense")
            + src(f"Cách làm: chung decoder, cùng dữ liệu, 30 epoch, ba seed; {so['runs']} lượt theo kế hoạch qua ba đợt và "
                  f"{D3S.n('e9.n')} lượt khảo sát E9 (tổng {so['runs'] + int(D3S.n('e9.n'))}); {so['ok']}/{so['goals']} mục tiêu đạt."))


def _muc_luc(chap_ranges, pl_start, ref_start):
    li = "".join(f'<li>{_go(a, f"<b>{k}.</b> {CHUONG[k][0]}")}<span class="rng">slide {a} đến {b}</span>'
                 f'<div class="sub">{" · ".join(n for _, n in MUC[k])}</div></li>' for k, (a, b) in chap_ranges.items())
    li += (f'<li>{_go(ref_start, "Tài liệu tham khảo")}<span class="rng">slide {ref_start} đến {ref_start + 2}</span></li>'
           f'<li>{_go(pl_start, "Phụ lục: ảnh và kết quả bổ sung, siêu tham số, mã nguồn")}<span class="rng">từ slide {pl_start}</span></li>')
    return f'<ol class="agenda">{li}</ol>'


def _divider(k, items, speakers):
    sub = "".join(f'<li>{_go(n, f"{m} {name}")}</li>' for m, name, n in items)
    return (f'<div class="mdeck-slide divider"><div class="dv"><div class="kicker">Chương {k}</div><h2>{CHUONG[k][0]}</h2>'
            f'<ul>{sub}</ul><p class="who">Trình bày: {", ".join(HO_TEN[x] for x in speakers)}</p></div></div>')


def _pl_index(groups):
    li = "".join(f'<li><b>{g}</b><div class="sub">' + "<br>".join(_go(n, t.replace("PL ", "")) + f" (slide {n})" for t, n in its) + "</div></li>"
                 for g, its in groups.items())
    return f'<ul class="agenda pl">{li}</ul>'


_PATH = re.compile(r"docs/|results/|src/|tools/|logs/|draw\.io|\w\.(csv|json|md|py|pt|png)\b|bộ tự học", re.I)


def _bo_duong_dan(h):
    """Bỏ khỏi dòng nguồn (p.src) mọi câu nhắc đường dẫn, tên file trong repo; giữ trích dẫn bài báo."""
    def fix(m):
        parts = re.split(r"(?<=[.;])\s+", m.group(2))
        keep = [x for x in parts if not _PATH.search(html.unescape(re.sub(r"<.*?>", "", x)))]
        txt = " ".join(keep).strip().rstrip(";")
        return f"{m.group(1)}{txt}</p>" if txt else ""
    return re.sub(r'(<p class="src"[^>]*>)(.*?)</p>', fix, h, flags=re.S)


# ------------------------------------------------------------------ dựng lại
def sap_xep(d, so, out_json, gon=False):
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
    need = {e[2] for e in BO_CUC if not e[2].startswith("@")} | {t for _, t, _n in PHU_LUC if not t.startswith("@")}
    missing = sorted(need - set(old))
    if missing:
        raise SystemExit("bo_cuc_bao_ve: không tìm thấy slide có tiêu đề:\n  " + "\n  ".join(missing))
    used = need | {"Ý tưởng năm 2014 vẫn nằm trong mô hình sinh 2026", "MNIST giúp tách riêng tác động của hàm mục tiêu",
                   "Cùng mã, cùng seed cho đúng cùng số"}
    print(f"bo_cuc_bao_ve: bỏ {len(set(old) - used)} slide cũ (đã gộp hoặc không trình bày):", "; ".join(sorted(set(old) - used)))
    import glob
    import shutil
    imgdir = os.path.join(os.path.dirname(out_json), "img")
    os.makedirs(imgdir, exist_ok=True)
    for f in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "bao_ve", "*.png")):
        shutil.copy(f, imgdir)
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
            items.append(("slide", "Tổng quan", f'<div class="mdeck-slide th0"><h2>Tổng quan: năm câu hỏi và câu trả lời</h2>'
                                                f'<p class="lead">Giữ decoder, dữ liệu và số epoch như nhau, chỉ đổi hàm mục tiêu</p>{body}</div>'))
            plan.append({"so": i, "loai": "tổng quan", "tieu_de": "Tổng quan: năm câu hỏi và câu trả lời", "nguoi": NG})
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
            if t_old in D2S.BUILDERS:
                body = D2S.BUILDERS[t_old](old, so, lambda t, text: _go(num[t], text))
                h = f'<div class="mdeck-slide th0"><h2>{t_new}</h2><p class="lead">{D2S.LEAD[t_old]}</p>{body}</div>'
                lead = D2S.LEAD[t_old]
            elif t_old.startswith("@"):
                lead = LEAD[t_old] or f"{so['runs']} lượt theo kế hoạch đều chạy xong; chạy lại trên notebook khác cho cùng số"
                h = f'<div class="mdeck-slide th0"><h2>{t_new}</h2><p class="lead">{lead}</p>{new_html[t_old]}</div>'
            else:
                _, _, h0 = old[t_old]
                lead = e[5] if len(e) > 5 else t_old
                h = _retitle(h0, t_new, lead)
            items.append(("slide", CHUONG[k][1], h))
            plan.append({"so": i, "loai": "nội dung", "chuong": k, "muc": m, "tieu_de": t_new, "dan": lead, "tieu_de_cu": t_old, "nguoi": who, "nguoi_lam": LAM.get(t_new, who)})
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
            items.append(("slide", "Phụ lục", f'<div class="mdeck-slide th0" id="phu-luc" data-smax="2"><h2>Phụ lục</h2>'
                                              f'<p class="lead">Ảnh và kết quả bổ sung, khảo sát siêu tham số, mã nguồn</p>{_pl_index(groups)}</div>'))
            plan.append({"so": i, "loai": "mục lục phụ lục", "tieu_de": "Phụ lục", "nguoi": "khi được hỏi"})
        elif kind == "pl":
            g, t_old, t_new = e
            if t_old.startswith("@"):                    # slide phụ lục mới (mục 3.4), dựng như slide chính
                lead = D3S.LEAD[t_old]
                body = D3S.BUILDERS[t_old](old, so, lambda t, text: _go(num[t], text))
                items.append(("slide", "Phụ lục " + g.split(".")[0], f'<div class="mdeck-slide th0"><h2>{t_new}</h2><p class="lead">{lead}</p>{body}</div>'))
                plan.append({"so": i, "loai": "phụ lục", "nhom": g, "tieu_de": t_new, "dan": lead, "tieu_de_cu": t_old, "nguoi": "khi được hỏi"})
                continue
            _, _, h0 = old[t_old]
            lead = t_old.replace("Phụ lục: ", "")
            items.append(("slide", "Phụ lục " + g.split(".")[0], _retitle(h0, t_new, lead[0].upper() + lead[1:])))
            plan.append({"so": i, "loai": "phụ lục", "nhom": g, "tieu_de": t_new, "dan": lead, "tieu_de_cu": t_old, "nguoi": "khi được hỏi"})
    if gon:                                     # bộ chính 12 slide: bìa + GON, bỏ liên kết tới slide không còn trong bộ
        by = {p_.get("tieu_de"): k_ for k_, p_ in enumerate(plan)}
        by["@ket_luan_gon"] = next(k_ for k_, p_ in enumerate(plan) if p_["loai"] == "tổng quan")
        unlink = lambda h: re.sub(r'<a class="go" data-go="\d+">(.*?)</a>', r"\1", h, flags=re.S)      # noqa: E731
        new_items, new_plan = [items[0]], [dict(plan[0])]
        for t_full, t_new in GON:
            k_ = by[t_full]
            kind, sec, h = items[k_]
            h = re.sub(r"<h2>.*?</h2>", lambda _: f"<h2>{t_new}</h2>", unlink(h), count=1, flags=re.S)
            new_items.append((kind, "Kết luận" if t_full.startswith("@") else sec, h))
            pp = dict(plan[k_]); pp["tieu_de"] = t_new
            if t_full.startswith("@"):
                pp["loai"], pp["nguoi"] = "kết luận", NG
            new_plan.append(pp)
        for i_, pp in enumerate(new_plan, 1):
            pp["so"] = i_
        items, plan = new_items, new_plan
        d.items = [(k, sec, h) for k, sec, h in items]
        os.makedirs(os.path.dirname(out_json), exist_ok=True)
        json.dump({"slide": plan}, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        return plan
    d.items = [(k, sec, _bo_duong_dan(h)) for k, sec, h in items]
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    json.dump({"slide": plan, "chuong": {k: list(v) for k, v in chap_ranges.items()}, "phu_luc": num["plindex"], "tai_lieu": num["ref"]},
              open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return plan
