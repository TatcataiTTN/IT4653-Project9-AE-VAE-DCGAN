# -*- coding: utf-8 -*-
"""Slide mục 3.4 (đợt 3: E16, E17, E18 và khảo sát siêu tham số E9) cho deck bảo vệ. Số đọc từ
../bao_cao/generated/so_lieu_dot3.tex (cùng nguồn với báo cáo, do gen_dot3.py sinh từ nhật ký); hình d3_*.png do hinh_dot3.py vẽ
đúng cỡ slide. Không gõ số tay. Các hàm trả về phần thân slide (HTML); bo_cuc_bao_ve.py đặt tiêu đề, dòng dẫn và thứ tự."""
import os
import re

from deck_kit import callout, cols, img, src, tbl
from bao_ve_them import cite
from dot2_slides import _html

HERE = os.path.dirname(os.path.abspath(__file__))
_TEX = os.path.join(HERE, "..", "bao_cao", "generated", "so_lieu_dot3.tex")


def _load():
    d = {}
    for line in open(_TEX, encoding="utf-8"):
        m = re.match(r"\\expandafter\\def\\csname num@(.+?)\\endcsname\{(.*)\}\s*$", line)
        if m:
            d[m.group(1)] = _html(m.group(2))
    return d


D3 = _load()


def n(key):
    """Số của báo cáo, mục 3.4 (khóa không có tiền tố d3.)."""
    return D3["d3." + key]


LEAD = {
    "@d3_tong": "Đo trực tiếp ba điều mục 3.2 mới suy luận: nội suy, cân bằng G và D, độ mờ của VAE",
    "@d3_e16": "Nội suy tuyến tính kéo mã về gần gốc; nội suy cầu giữ chuẩn và giúp VAE",
    "@d3_e17": "Không cách cân bằng nào vượt cấu hình gốc; loss ổn định chưa chắc ảnh tốt",
    "@d3_e18a": f"Chỉ đổi hàm tái tạo, FID của VAE giảm từ {n('e18.vae.bce.fid.m')} xuống {n('e18.vae.l1.fid.m')}",
    "@d3_e18b": "Hàm tái tạo quyết định decoder trả về gì, và KL nặng hay nhẹ",
    "@d3_e9a": "Chọn trên tập kiểm định: 60 epoch tốt nhất cho cả VAE và GAN; thứ tự ba họ không đổi",
    "@d3_e9b": "Chiều ẩn càng nhỏ, sai số tái tạo càng phân biệt được chữ số lạ",
    "@d3_ket_luan": "Độ mờ của VAE phụ thuộc hàm tái tạo; VAE nội suy chỉ nhỉnh hơn AE một chút",
    "@d3_pl_e16": "Cặp cùng chữ số và cặp khác chữ số, ba mô hình, hai cách nội suy (seed 0)",
    "@d3_pl_e17": "Cùng nhiễu, seed 0: chuẩn hóa phổ đủ dạng chữ số nhưng nét méo hơn",
}


def d3_tong(old, so, go):
    rows = [["Nội suy VAE có kém AE?", go("3.4 Nội suy tuyến tính và nội suy cầu (E16)", "E16"), "Long",
             "VAE nhỉnh hơn chút; nội suy cầu giúp VAE"],
            ["Cân bằng G, D cách khác?", go("3.4 Cân bằng G và D (E17)", "E17"), "Tân",
             "Không; loss ổn định chưa chắc ảnh đẹp"],
            ["Ảnh VAE mờ vì đâu?", go("3.4 Ảnh VAE mờ vì đâu (E18): độ nét và FID", "E18"), "Tươi",
             f"Hàm tái tạo: L1 FID {n('e18.vae.l1.fid.m')}, BCE {n('e18.vae.bce.fid.m')}"],
            ["Chọn lại siêu tham số?", go("3.4 Khảo sát siêu tham số (E9): VAE và GAN", "E9"), "cả nhóm",
             "60 epoch tốt nhất; thứ tự giữ nguyên"]]
    return (tbl(["Câu hỏi", "Thí nghiệm", "Phụ trách", "Trả lời"], rows, "dense")
            + callout("info", "Tái lập", f"{n('done')}/{n('plan')} lượt chạy xong. Huấn luyện lại {n('rep.n')} mô hình trên notebook Kaggle khác cho đúng cùng số. "
                      "E9 là khảo sát siêu tham số, đánh số theo kế hoạch ban đầu.")
            + src("Mã và lượt chạy đợt ba: Trương Tuấn Nghĩa; người phụ trách giải thích và trả lời câu hỏi."))


def d3_e16(old, so, go):
    return (img("d3_e16.png", 1080)
            + cols(callout("good", "Nội suy cầu giúp VAE", f"Độ tin cậy thấp nhất tăng {n('e16.d.sl.vae.m')} (VAE), {n('e16.d.sl.bvae.m')} (β-VAE); "
                           f"AE không khác ({n('e16.d.sl.ae.m')})."),
                   callout("info", "VAE so với AE", f"Với 100 cặp, VAE nhỉnh hơn AE ({n('e16.d.va.lerp.m')} khi nội suy tuyến tính), ngược với E2 dựa trên 8 cặp; "
                           f"nhưng khoảng cách giữa các bước của VAE kém đều hơn."))
            + src(f"Lerp: nội suy tuyến tính; slerp: nội suy cầu. 100 cặp × 5 seed; trục phải: độ dài mã đã chuẩn hóa theo tiên nghiệm. Giữa đường, chuẩn hụt {n('e16.vae.lerp.dippct')}% (lerp), "
                  f"{n('e16.vae.slerp.dippct')}% (slerp). Nguồn: White 2016 {cite('white16')}."))


def d3_e17(old, so, go):
    return (img("d3_e17.png", 1080)
            + cols(callout("warn", "Chuẩn hóa phổ", f"Dao động loss D giảm khoảng {n('e17.sn.ratio')} lần ({n('e17.sn.std.m')} so với {n('e17.base.std.m')}), "
                           f"nhưng FID {n('e17.sn.fid.m')} so với {n('e17.base.fid.m')} của cấu hình gốc."),
                   callout("info", "Các biến thể khác", f"Ngang cấu hình gốc: D rộng ({n('e17.wide.fid.m')}), β₁ = 0 ({n('e17.bzero.fid.m')}). "
                           f"Kém hơn: D hẹp ({n('e17.narrow.fid.m')}), TTUR ({n('e17.ttur.fid.m')}), β₁ = 0,9 ({n('e17.bnine.fid.m')}). Không lượt nào hỏng."))
            + src(f"D hẹp, D rộng: D có một nửa, gấp đôi số kênh; TTUR: D học nhanh hơn G. 3 seed; dao động: độ lệch chuẩn loss D ở 10% số bước cuối. Chuẩn hóa phổ: W / σ_max(W) {cite('miyato18')}; TTUR {cite('heusel17')}."))


def d3_e18a(old, so, go):
    return (img("d3_e18.png", 1080)
            + cols(callout("good", "L1 tốt nhất cho VAE", f"FID {n('e18.vae.l1.fid.m')}, độ nét {n('e18.vae.l1.lap.m')}; BCE: FID {n('e18.vae.bce.fid.m')}, "
                           f"độ nét {n('e18.vae.bce.lap.m')}."),
                   callout("warn", "AE gần như không đổi", f"FID của AE từ {n('e18.ae.l1.fid.m')} đến {n('e18.ae.gauss.fid.m')} với mọi hàm: "
                           "lỗi của AE nằm ở bước lấy mẫu, không ở độ mờ."))
            + src(f"BCE: Bernoulli; MSE: Gauss σ² = ½; L1: Laplace; Gauss, σ học được {cite('rybkin21')}. Độ nét: phương sai Laplacian, càng cao ảnh càng sắc; "
                  f"ảnh thật {n('e18.real')}, DCGAN {n('e18.gan')}. 3 seed."))


def d3_e18b(old, so, go):
    rows = [[lab, n(f"e18.vae.{k}.kl.m"), n(f"e18.vae.{k}.au.m"), n(f"e18.vae.{k}.rlap.m"), n(f"e18.vae.{k}.fid.m")]
            for k, lab in (("bce", "BCE"), ("mse", "MSE"), ("l1", "L1"), ("gauss", "Gauss, σ học"))]
    return (tbl(["VAE", "KL (nat)", "Số chiều hoạt động", "Độ nét ảnh tái tạo", "FID"], rows, "dense")
            + cols(callout("info", "(1) Trung bình hay trung vị", "MSE, BCE trả về trung bình có điều kiện: nét pha trộn, xám. "
                           "L1 trả về trung vị: pixel gần 0 hoặc 1, ảnh nét hơn."),
                   callout("warn", "(2) Trọng số so với KL, như β", "MSE làm KL nhỏ như khi tăng β; σ tự học co rất nhỏ nên KL phình to, "
                           "mẫu lấy từ 𝒩(0, I) kém."))
            + src("Hai cơ chế là cách giải thích của nhóm, khớp với số đo nhưng chưa có thí nghiệm riêng. 3 seed."))


def d3_e9a(old, so, go):
    return (img("d3_e9.png", 1080)
            + cols(callout("good", "Tốt nhất: 60 epoch", f"VAE {n('e9.vae.ep60.fid.m')} (gốc {n('e9.vae.base.fid.m')}); GAN {n('e9.gan.ep60.fid.m')} "
                           f"(gốc {n('e9.gan.base.fid.m')}); AE {n('e9.ae.ep60.fid.m')}. Thứ tự ba họ giữ nguyên."),
                   callout("warn", "Kém hoặc hỏng", f"VAE với SGD lr 10⁻²: {n('e9.div')}/3 phân kỳ ở epoch 1. GAN kém nhất với β₁ = 0,9 (FID {n('e9.gan.b10p9.fid.m')}) "
                           f"và batch 256 ({n('e9.gan.bs256.fid.m')}, dao động lớn giữa seed)."))
            + src(f"Đổi một tham số mỗi lượt, 3 seed, {n('e9.n')} lượt; chọn trên tập kiểm định (VAE: −ELBO, GAN: FID); hình vẽ FID test để so với số gốc."))


def d3_e9b(old, so, go):
    return (cols(img("d3_e9_au.png", 620),
                 callout("good", "z nhỏ phát hiện tốt hơn", f"AUROC trung bình: z = 8: {n('e9.au.z8')}; z = 32: {n('e9.au.z32')}; z = 128: {n('e9.au.z128')}.")
                 + callout("warn", "Chữ số 1 vẫn dưới 0,5", f"{n('e9.au.z8.one')}, {n('e9.au.z32.one')}, {n('e9.au.z128.one')}: hiện tượng ở E7 không do chiều ẩn.")
                 + callout("info", "Cách giải thích của nhóm", "AE có mã lớn tái tạo tốt cả chữ số chưa từng thấy, nên sai số tái tạo kém phân biệt."),
                 "620px 1fr")
            + src(f"AE học trên 9 chữ số, chấm chữ số còn lại bằng sai số tái tạo; 1 seed mỗi chữ số; z = 32 lấy từ E7. Nguồn: Nalisnick 2019 {cite('nalisnick19')}."))


def d3_ket_luan(old, so, go):
    rows = [["Nội suy", f"VAE nhỉnh hơn AE một chút ({n('e16.d.va.lerp.m')}) nhưng bước kém đều; nội suy cầu giúp VAE"],
            ["Độ mờ của VAE", f"Phụ thuộc hàm tái tạo: L1 {n('e18.vae.l1.fid.m')} so với BCE {n('e18.vae.bce.fid.m')}; MSE mờ nhất"],
            ["Lỗi của AE", "Ở bước lấy mẫu: FID gần như không đổi theo hàm tái tạo"],
            ["Cân bằng G và D", f"Không vượt cấu hình gốc; chuẩn hóa phổ: loss phẳng, FID {n('e17.sn.fid.m')}"],
            ["Siêu tham số", f"60 epoch tốt nhất; GAN {n('e9.gan.ep60.fid.m')}, VAE {n('e9.vae.ep60.fid.m')}, AE {n('e9.ae.ep60.fid.m')}: thứ tự giữ nguyên"]]
    return tbl(["Vấn đề", "Kết luận"], rows, "dense")


def d3_pl_e16(old, so, go):
    return img("d3_e16_luoi_day_du.png", 1000) + src("Mỗi hàng 11 bước từ ảnh đầu tới ảnh cuối; cột trái cặp cùng chữ số, cột phải cặp khác chữ số.")


def d3_pl_e17(old, so, go):
    return img("d3_e17_luoi.png", 1120) + src("Ảnh epoch 30, 64 ảnh mỗi biến thể, cùng nhiễu cố định; 3 seed mỗi biến thể, ở đây seed 0.")


BUILDERS = {"@d3_tong": d3_tong, "@d3_e16": d3_e16, "@d3_e17": d3_e17, "@d3_e18a": d3_e18a, "@d3_e18b": d3_e18b,
            "@d3_e9a": d3_e9a, "@d3_e9b": d3_e9b, "@d3_ket_luan": d3_ket_luan, "@d3_pl_e16": d3_pl_e16, "@d3_pl_e17": d3_pl_e17}
