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

from deck_kit import callout, tbl, src

# Người trình bày (khớp Kich_ban_bao_ve.md)
NG, LO, TA, TU = "em Nghĩa", "anh Long", "anh Tân", "chị Tươi"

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

# (chương, mục, tiêu đề cũ hoặc "@tên slide mới", tiêu đề mới, người nói)
BO_CUC = [
    (1, "1.1", "Ý tưởng năm 2014 vẫn nằm trong mô hình sinh 2026", "1.1 Bối cảnh: ba họ mô hình sinh", NG),
    (1, "1.1", "MNIST giúp tách riêng tác động của hàm mục tiêu", "1.1 Động lực: so sánh trong cùng điều kiện", NG),
    (1, "1.2", "@phan_cong", "1.2 Đóng góp và phân công", NG),
    (1, "1.3", "Năm mục tiêu đo được đặt trước khi chạy", "1.3 Mục tiêu đo được M1 đến M5", NG),

    (2, "2.1", "Autoencoder nén ảnh rồi dựng lại, không có prior", "2.1 Autoencoder (AE)", LO),
    (2, "2.1", "VAE cực đại một cận dưới của log-likelihood", "2.1 VAE: cận dưới ELBO", LO),
    (2, "2.1", "Đổi biến giúp gradient đi qua phép lấy mẫu", "2.1 VAE: phép đổi biến", LO),
    (2, "2.1", "GAN tối ưu khi phân phối sinh trùng dữ liệu", "2.1 GAN: trò chơi giữa G và D", TA),
    (2, "2.1", "BatchNorm và LeakyReLU giữ gradient ổn định", "2.1 DCGAN: BatchNorm và LeakyReLU", TA),
    (2, "2.1", "FID so hai đám mây đặc trưng bằng Gaussian", "2.1 Chỉ số đánh giá: FID", TU),
    (2, "2.2", "Hai bộ dữ liệu cùng khổ 28 × 28, mười lớp, ảnh xám", "2.2 Dữ liệu: MNIST và Fashion-MNIST", LO),
    (2, "2.3", "Ba mô hình dùng chung một decoder", "2.3 Kiến trúc: decoder dùng chung", LO),
    (2, "2.3", "G là decoder cộng tanh; D chấm thật hay giả bằng một logit", "2.3 Kiến trúc: G và D của DCGAN", TA),
    (2, "2.3", "Mỗi bước VAE một cập nhật, GAN hai cập nhật", "2.3 Huấn luyện: thuật toán", TA),
    (2, "2.3", "Siêu tham số đặt trước theo bài gốc", "2.3 Huấn luyện: siêu tham số", NG),
    (2, "2.3", "Khảo sát 104 lượt, chọn theo tập kiểm định", "2.3 Huấn luyện: khảo sát siêu tham số (E9)", NG),
    (2, "2.3", "Năm thước đo phụ đi cùng FID", "2.3 Quy trình đo: FID và năm thước đo phụ", TU),
    (2, "2.3", "Đủ 59 lượt theo kế hoạch, không lượt nào hỏng", "2.3 Kế hoạch thí nghiệm E1 đến E8", NG),
    (2, "2.3", "Cùng mã, cùng seed cho đúng cùng số", "2.3 Tái lập", NG),

    (3, "3.1", "VAE dừng giảm sai số tái tạo từ z = 32", "3.1 Chiều ẩn (E1): sai số tái tạo", LO),
    (3, "3.1", "Ảnh sinh theo z: AE xấu đi khi z lớn, VAE giữ ổn định", "3.1 Chiều ẩn (E1): ảnh sinh theo z", LO),
    (3, "3.1", "Ở z = 2, mã VAE gọn quanh gốc hơn mã AE", "3.1 Bản đồ ẩn và nội suy (E2): bản đồ ẩn", LO),
    (3, "3.1", "Nội suy của VAE chưa mượt hơn AE", "3.1 Bản đồ ẩn và nội suy (E2): nội suy", LO),
    (3, "3.1", "GAN cho FID thấp nhất ở z = 32", "3.1 So sánh ba họ (E3): FID", TU),
    (3, "3.1", "GAN sinh ảnh nét hơn VAE và AE", "3.1 So sánh ba họ (E3): ảnh sinh", TU),
    (3, "3.1", "Không lượt GAN nào hỏng trong 12 lượt", "3.1 Bốn biến thể GAN (E4): độ ổn định", TA),
    (3, "3.1", "Cả bốn biến thể GAN sinh đủ 10 chữ số", "3.1 Bốn biến thể GAN (E4): mode collapse", TA),
    (3, "3.1", "GAN vẫn có FID thấp nhất khi đổi bộ dữ liệu", "3.1 Phần mở rộng: Fashion-MNIST, CelebA", TU),
    (3, "3.1", "CelebA 64 × 64: VAE mờ mà mượt, DCGAN nét nhưng méo", "3.1 Phần mở rộng: ảnh sinh CelebA (E6)", TU),
    (3, "3.1", "Chữ số 1 có AUROC 0,109, dưới mức ngẫu nhiên", "3.1 Phần mở rộng: phát hiện bất thường (E7)", TU),
    (3, "3.1", "CGAN sinh đúng chữ số yêu cầu ở 99,25% ảnh", "3.1 Phần mở rộng: sinh theo nhãn (E8)", TU),
    (3, "3.2", "KL của VAE dừng quanh 26 nat khi z từ 32 trở lên", "3.2 Vì sao AE tái tạo tốt hơn VAE từ z = 32", LO),
    (3, "3.2", "VAE z = 128 chỉ dùng khoảng 31 trên 128 chiều", "3.2 Vì sao AE tái tạo tốt hơn VAE (tiếp)", LO),
    (3, "3.2", "Độ tin cậy tụt ở giữa đường nội suy với cả hai mô hình", "3.2 Vì sao nội suy của VAE không tốt hơn AE", LO),
    (3, "3.2", "@vi_sao_gan", "3.2 Vì sao GAN có FID thấp nhất", TU),
    (3, "3.2", "Bỏ BatchNorm làm GAN chậm ra chữ số", "3.2 Vì sao bỏ BatchNorm làm FID tăng", TA),
    (3, "3.2", "@han_che", "3.2 Lỗi và hạn chế", NG),

    (4, "4", "4 trên 5 mục tiêu đo được đạt", "4. Kết luận: đối chiếu năm mục tiêu", NG),
    (4, "4", "Năm hướng nối tiếp từ chính kết quả của nhóm", "4. Hướng phát triển", NG),
]

# Phụ lục: (nhóm, tiêu đề cũ, tiêu đề mới). Mở khi trả lời câu hỏi.
PHU_LUC = [
    ("A. Kết quả chi tiết E1, E2", "AE còn giảm sai số đến epoch 30, VAE gần như phẳng", "PL E1: đường học theo epoch"),
    ("A. Kết quả chi tiết E1, E2", "Nội suy: AE đi qua nét lai, VAE chuyển mờ dần", "PL E2: ảnh nội suy từng bước"),
    ("B. Kết quả chi tiết E3, E4", "GAN cần khoảng 5 epoch, AE và VAE gần như chỉ cần 1", "PL E3: ảnh sinh theo epoch"),
    ("B. Kết quả chi tiết E3, E4", "Loss của D không về mức cân bằng 2 log 2 ở cả bốn biến thể", "PL E4: loss theo epoch"),
    ("B. Kết quả chi tiết E3, E4", "Bốn biến thể GAN: bằng mắt khó phân biệt, FID mới tách được", "PL E4: ảnh của bốn biến thể"),
    ("C. Kết quả chi tiết phần mở rộng", "Fashion-MNIST: GAN giữ chi tiết, VAE đúng dáng nhưng mờ", "PL E5: ảnh sinh Fashion-MNIST"),
    ("C. Kết quả chi tiết phần mở rộng", "Trên Fashion-MNIST, FID và FD xếp AE, VAE ngược nhau", "PL E5: FID và FD xếp ngược nhau"),
    ("C. Kết quả chi tiết phần mở rộng", "AE bỏ chữ số 1 khi huấn luyện có sai số kiểm định cao nhất", "PL E7: đường học khi bỏ một chữ số"),
    ("C. Kết quả chi tiết phần mở rộng", "Mô hình có nhãn học đúng lớp từ rất sớm", "PL E8: CVAE và CGAN theo epoch"),
    ("D. Lý thuyết và sơ đồ bổ sung", "Gradient của G tắt dần khi D thắng thế", "PL Lý thuyết: loss không bão hòa của G"),
    ("D. Lý thuyết và sơ đồ bổ sung", "Encoder nén 28×28 về 7×7, decoder dựng ngược lại", "PL Sơ đồ: encoder và decoder từng lớp"),
    ("D. Lý thuyết và sơ đồ bổ sung", "FID và FD-MNIST khác nhau ở bộ đặc trưng", "PL Sơ đồ: đường đo FID và FD-MNIST"),
    ("D. Lý thuyết và sơ đồ bổ sung", "Nhãn vào CVAE và CGAN bằng one-hot và 10 kênh ảnh", "PL Sơ đồ: đưa nhãn vào CVAE và CGAN"),
    ("D. Lý thuyết và sơ đồ bổ sung", "Phụ lục: sơ đồ lớp UML của mã mô hình", "PL Sơ đồ: UML lớp của mã mô hình"),
    ("D. Lý thuyết và sơ đồ bổ sung", "Phụ lục: một lệnh chạy đi tới bảng trong báo cáo thế nào", "PL Sơ đồ: luồng chạy tới bảng báo cáo"),
    ("E. Hướng phát triển chi tiết", "Kiểm giả thuyết KL bằng β-VAE và nội suy cầu", "PL Hướng 1: β-VAE và nội suy cầu"),
    ("E. Hướng phát triển chi tiết", "So ba họ với diffusion trên cùng một decoder", "PL Hướng 2: so với diffusion"),
    ("E. Hướng phát triển chi tiết", "Đo lại bằng precision, recall và tỉ số likelihood", "PL Hướng 3: precision, recall, likelihood"),
]
LEAD = {"@phan_cong": "Mỗi người phụ trách một họ mô hình hoặc một khâu và trình bày đúng phần mình làm",
        "@vi_sao_gan": "Hàm tái tạo từng pixel làm ảnh AE, VAE mờ; GAN không có hàm này",
        "@han_che": "Ba seed và FID của torchvision giới hạn độ chắc của một số kết luận"}
TAI_LIEU = re.compile(r"^Tài liệu tham khảo \(\d+/\d+\)$")


def _title(h):
    m = re.search(r"<h2>(.*?)</h2>", h, re.S)
    return html.unescape(re.sub(r"<.*?>", "", m.group(1))) if m else ""


def _retitle(h, new, lead):
    """Tiêu đề mới (số mục + chủ đề) trên băng navy; câu kết luận cũ làm dòng dẫn ngay dưới."""
    return re.sub(r"<h2>.*?</h2>", lambda _: f'<h2>{new}</h2><p class="lead">{lead}</p>', h, count=1, flags=re.S)


def _go(n, text):
    return f'<a class="go" data-go="{n}">{text}</a>'


# ------------------------------------------------------------------ slide mới
def _phan_cong():
    rows = [["Trần Hoàng Long", "AE, VAE; thí nghiệm E1, E2", "2.1 AE, VAE; 2.2; kiến trúc; E1, E2; 3.2"],
            ["Đào Duy Tân", "DCGAN; thí nghiệm E4", "2.1 GAN; G và D; huấn luyện; E4; 3.2"],
            ["Nguyễn Thu Tươi", "Đo chất lượng (FID, FD); mở rộng E6 đến E8", "2.1 FID; quy trình đo; E3; mở rộng; 3.2"],
            ["Trương Tuấn Nghĩa", "Bộ chạy, nhật ký, E5; biên tập báo cáo", "Chương 1; siêu tham số; kế hoạch; tái lập; chương 4"]]
    return (tbl(["Thành viên", "Phụ trách", "Trình bày"], rows, "dense")
            + callout("info", "Đóng góp chung", "Bộ mã PyTorch cho AE, VAE, DCGAN, CVAE, CGAN chạy lại bằng một lệnh; mọi bảng, hình, số "
                      "trong báo cáo và slide đọc từ nhật ký, không gõ tay.")
            + src("Báo cáo mục 1.2 và Phụ lục B. Công cụ AI Claude Code hỗ trợ viết mã, đã khai trong README và báo cáo."))


def _vi_sao_gan():
    return (tbl(["Mô hình", "Cơ chế", "Hệ quả trên ảnh"],
                [["AE, VAE", "Decoder học bằng BCE từng pixel: với mỗi mã cho ra ảnh trung bình có điều kiện", "Mã chưa xác định hết nét thì ảnh trung bình bị mờ"],
                 ["GAN", "Không có hàm tái tạo; D phân biệt được ảnh mờ với ảnh thật nên phạt ảnh mờ", "G buộc phải chọn một nét cụ thể, ảnh rõ"],
                 ["AE", "Mã lấy từ Gaussian khớp mã huấn luyện, nhưng mã của AE có cụm rời, đuôi dài", "Nhiều điểm lấy mẫu rơi ra ngoài vùng decoder đã thấy"]], "dense")
            + callout("warn", "[suy luận]", "Hai cơ chế phù hợp với thứ tự FID GAN &lt; VAE &lt; AE; nhóm chưa kiểm riêng từng cơ chế.")
            + src("Báo cáo mục 3.2. Bằng chứng: ảnh sinh của ba họ (mục 3.1, E3) và bản đồ ẩn ở z = 2 (mục 3.1, E2)."))


def _han_che():
    rows = [["Ba seed mỗi cấu hình", "Chênh lệch cỡ một độ lệch chuẩn không đủ để kết luận (AE và VAE ở z = 2, độ tin cậy nội suy, lr D, nhãn 0,9)"],
            ["FID dùng Inception-v3 của torchvision", "Chỉ so sánh trong bài; FD-MNIST là chỉ số riêng; FID gộp độ nét và độ phủ"],
            ["Ngân sách cố định 30 epoch", "Siêu tham số không chọn lại cho từng mô hình; thứ tự có thể đổi với ngân sách khác"],
            ["Bộ phân loại có sai số", "Histogram nhãn và cond_acc sai lệch cỡ sai số của bộ phân loại"]]
    return (tbl(["Hạn chế", "Ảnh hưởng tới kết luận"], rows, "dense")
            + src("Báo cáo mục 3.2, đoạn Lỗi và hạn chế. Hướng khắc phục ở chương 4."))


def _tong_quan(so, n_of):
    """Một slide tổng quát: ba câu hỏi của báo cáo, thí nghiệm trả lời, câu trả lời có số đo."""
    rows = [["1. Chiều ẩn ảnh hưởng tới tái tạo và không gian ẩn của AE, VAE thế nào",
             _go(n_of("3.1 Chiều ẩn (E1): sai số tái tạo"), "E1, E2"),
             f"AE tái tạo tốt hơn rõ từ z = 32; VAE dừng giảm, chỉ dùng {so['au']} trên 128 chiều; nội suy VAE không mượt hơn AE"],
            ["2. Ba họ xếp hạng ra sao về chất lượng ảnh sinh",
             _go(n_of("3.1 So sánh ba họ (E3): FID"), "E3, E5"),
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
    li += (f'<li>{_go(ref_start, "Tài liệu tham khảo")}<span class="rng">slide {ref_start}</span></li>'
           f'<li>{_go(pl_start, "Phụ lục: kết quả chi tiết, sơ đồ, hướng phát triển chi tiết")}<span class="rng">từ slide {pl_start}</span></li>')
    return f'<ol class="agenda">{li}</ol>'


def _divider(k, items, speakers):
    sub = "".join(f'<li>{_go(n, f"{m} {name}")}</li>' for m, name, n in items)
    return (f'<div class="mdeck-slide divider"><div class="dv"><div class="kicker">Chương {k}</div><h2>{CHUONG[k][0]}</h2>'
            f'<ul>{sub}</ul><p class="who">Trình bày: {", ".join(speakers)}</p></div></div>')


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
            if TAI_LIEU.match(t):
                refs.append((kind, "Tài liệu tham khảo", h))
            else:
                old[t] = (kind, sect, h)
    need = {t for *_, t, _n, _s in BO_CUC if not t.startswith("@")} | {t for _, t, _n in PHU_LUC}
    missing = sorted(need - set(old))
    extra = sorted(set(old) - need)
    if missing or extra:
        raise SystemExit("bo_cuc_bao_ve: tiêu đề không khớp.\n  thiếu: " + "\n  thiếu: ".join(missing)
                         + "\n  thừa (chưa xếp chỗ): " + "\n  thừa: ".join(extra))
    new_html = {"@phan_cong": _phan_cong(), "@vi_sao_gan": _vi_sao_gan(), "@han_che": _han_che()}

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
            k, m, t_old, t_new, who = e
            if t_old.startswith("@"):
                lead = LEAD[t_old]
                h = f'<div class="mdeck-slide th0"><h2>{t_new}</h2><p class="lead">{lead}</p>{new_html[t_old]}</div>'
            else:
                _, _, h0 = old[t_old]
                h, lead = _retitle(h0, t_new, t_old), t_old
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
                                              f'<p class="lead">Kết quả chi tiết, sơ đồ và hướng phát triển chi tiết; bấm để tới slide</p>{_pl_index(groups)}</div>'))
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
