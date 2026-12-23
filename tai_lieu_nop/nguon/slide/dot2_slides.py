# -*- coding: utf-8 -*-
"""Slide mục 3.3 (đợt 2, E10–E15) cho deck bảo vệ. Số đọc từ ../bao_cao/generated/so_lieu_dot2.tex (cùng nguồn với báo cáo,
do gen_dot2.py sinh từ nhật ký), hình d2_*.png do hinh_dot2.py vẽ đúng cỡ slide. Không gõ số tay.
Các hàm trả về phần thân slide (HTML); bo_cuc_bao_ve.py đặt tiêu đề, dòng dẫn và thứ tự."""
import os
import re

from deck_kit import callout, cols, img, src, tbl
from bao_ve_them import cite

HERE = os.path.dirname(os.path.abspath(__file__))
_TEX = os.path.join(HERE, "..", "bao_cao", "generated", "so_lieu_dot2.tex")
_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _html(v):
    """Giá trị macro LaTeX sang chữ thường: $9{,}8\\cdot 10^{-5}$ -> 9,8 · 10⁻⁵."""
    v = v.replace("{,}", ",").replace("\\cdot", " · ").replace("$", "").replace("\\,", " ")
    v = re.sub(r"10\^\{(-?\d+)\}", lambda m: "10" + m.group(1).translate(_SUP), v)
    return re.sub(r"\s+", " ", v).strip()


def _load():
    d = {}
    for line in open(_TEX, encoding="utf-8"):
        m = re.match(r"\\expandafter\\def\\csname num@(.+?)\\endcsname\{(.*)\}\s*$", line)
        if m:
            d[m.group(1)] = _html(m.group(2))
    return d


D2 = _load()


def n(key):
    """Số của báo cáo (khóa không có tiền tố d2.)."""
    return D2["d2." + key]


LEAD = {
    "@d2_tong": "Kiểm lại bốn giải thích của mục 3.2, thêm lưới tốc độ học",
    "@d2_e10": "Tăng trọng số KL β thì VAE dùng ít chiều hơn, dù z = 32 hay 128; FID tốt nhất ở β = 1",
    "@d2_e11a": "Loss bão hòa làm gradient của G tắt dần và kết cục phụ thuộc seed",
    "@d2_e11b": "Bỏ BatchNorm, dùng lr 10⁻³ và β₁ = 0,9 thì GAN sụp còn một kiểu ảnh; phạt R1 cứu lại được",
    "@d2_e12": "Thứ tự GAN, VAE, AE vững với năm seed; GAN thắng nhờ độ phủ",
    "@d2_e13": "Có lượt sụp mãi, có lượt tự hồi phục; sinh đủ 10 chữ số chưa chắc ảnh đã đẹp",
    "@d2_e14": "Cùng 200 giây GPU, GAN vẫn tốt nhất dù chạy ít epoch hơn nhiều",
    "@d2_e15": "Không ô nào hỏng; lr của G quyết định chất lượng nhiều hơn lr của D",
    "@d2_ket_luan": "Thứ tự GAN, VAE, AE vững; GAN hỏng khi dùng loss bão hòa hoặc bỏ mẹo DCGAN",
    "@huong_moi": "Ưu tiên xác nhận ô tốt nhất của E15 và thử L1 cho VAE",
}


def d2_tong(old, so, go):
    rows = [["KL có giới hạn thông tin của VAE?", go("3.3 Đánh đổi nén và tái tạo của VAE (E10)", "E10"), n("e10.n"), "Có: chiều hoạt động đi theo β"],
            ["GAN hỏng khi nào, mẹo nào ngăn được?", go("3.3 Ba sự cố của GAN (E11): gradient biến mất", "E11, E13"),
             "21 + 12", "Loss bão hòa, bỏ mẹo DCGAN; R1 cứu được"],
            ["Ba seed có đủ cho so sánh chính?", go("3.3 So sánh chính với năm seed (E12)", "E12"), "15", "Vững: mọi seed giữ đúng thứ tự"],
            ["Cùng epoch có thiên vị GAN?", go("3.3 Cùng chi phí tính toán (E14)", "E14"), "15", "Không: cùng giây GPU vẫn vậy"],
            ["Tốc độ học (lr) của G và D?", go("3.3 Bản đồ tốc độ học (E15)", "E15"), n("e15.n"), "Vùng ổn định rộng; lr G quan trọng hơn"]]
    return (tbl(["Câu hỏi", "Thí nghiệm", "Lượt", "Trả lời"], rows, "dense")
            + callout("info", "Cách làm", f"Ngưỡng “hỏng” viết trước khi chạy; {n('done')}/{n('plan')} lượt chạy xong. "
                      f"Chạy lại E1, E4 bằng mã mới cho FID gần như trùng (lệch tối đa {n('e12.repro.max')})."))


def d2_e10(old, so, go):
    return (img("d2_e10.png", 1080)
            + cols(callout("good", "Chiều hoạt động theo β, không theo z",
                           f"β = 1: {n('e10.z32.beta1.au.m')} chiều (z = 32), {n('e10.z128.beta1.au.m')} chiều (z = 128); β = 4: {n('e10.z32.beta4.au.m')} và {n('e10.z128.beta4.au.m')}."),
                   callout("warn", "FID hình chữ U", f"β = 0,1: {n('e10.z32.beta0p1.fid.m')} (mã xa prior); β = 1: {n('e10.z32.beta1.fid.m')}; "
                           f"β = 4: {n('e10.z32.beta4.fid.m')} (ảnh mờ, ít đa dạng)."))
            + src(f"β: trọng số của KL trong hàm mất mát. 52 lượt: 5 seed ở z = 32, 3 seed ở z = 128. Rate = KL, distortion = BCE (nat/ảnh). Nguồn: Higgins 2017 {cite('higgins17')}; Alemi 2018 {cite('alemi18')}."))


def d2_e11a(old, so, go):
    return (cols(img("d2_e11_grad.png", 620),
                 callout("warn", "Gradient biến mất", f"Trung vị chuẩn gradient của G: baseline {n('e11.base.gn')}; loss bão hòa {n('e11.sat.gn')}; thêm lr D 10⁻³ còn {n('e11.satlrd.gn')}.")
                 + callout("warn", "Bất ổn định", f"Chỉ đổi sang loss bão hòa: FID ba seed là {n('e11.sat.fids')}; một seed học được, hai seed hỏng."), "620px 1fr")
            + src(f"Loss bão hòa: min log(1 − D(G(z))); với D = σ(a), đạo hàm theo logit a là −σ(a) → 0 khi D chắc chắn ảnh là giả. 3 seed. Nguồn: Goodfellow 2014 {cite('goodfellow14')}; Arjovsky 2017 {cite('arjovsky17')}."))


def d2_e11b(old, so, go):
    return (img("d2_e11_luoi.png", 1060)
            + cols(callout("warn", "Bỏ mẹo DCGAN: sụp", f"Không BatchNorm, lr 10⁻³, β₁ = 0,9: cả 3 seed còn {n('e11.nobn.cls')} lớp, FID {n('e11.nobn.fid.m')}; D(x) → 1, D(G(z)) → 0 sau vài trăm bước."),
                   callout("good", "Thêm R1 (phạt gradient của D trên ảnh thật), γ = 10", f"Đủ {n('e11.rone.cls')} lớp, không lượt nào hỏng; FID {n('e11.rone.fid.m')}, vẫn kém baseline {n('e11.base.fid.m')}."))
            + src(f"Ảnh epoch 30, seed 0, cùng nhiễu, 4 hàng đầu của lưới. Hỏng: FD cuối > 1,5 lần mức tốt nhất, entropy < 2,5 bit hoặc < 8 lớp. Nguồn: Mescheder 2018 {cite('mescheder18')}."))


def d2_e12(old, so, go):
    return (img("d2_e12.png", 1080)
            + cols(callout("good", "Năm seed, epoch 30", f"FID: GAN {n('e12.DCGAN.ep30.fid')}, VAE {n('e12.VAE.ep30.fid')}, AE {n('e12.AE.ep30.fid')}. "
                           f"Ở cả ba cặp, mọi seed của mô hình tốt hơn đều hơn mọi seed của mô hình kém hơn (p hoán vị chính xác {n('e12.pp.gv')})."),
                   callout("info", "Precision, recall", f"VAE giống thật nhất (precision {n('e12.VAE.ep30.precision.m')}); GAN phủ rộng nhất (recall {n('e12.DCGAN.ep30.recall.m')}). "
                           f"Ở epoch 1 GAN kém nhất ({n('e12.DCGAN.ep1.fid.m')})."))
            + src(f"Checkpoint ở epoch 1, 5, 10, 20, 30; 75 lần đo. Precision, recall trên đặc trưng Inception, k = 5. Nguồn: Kynkäänniemi 2019 {cite('kynk19')}; Naeem 2020 {cite('naeem20')}."))


def d2_e13(old, so, go):
    return (img("d2_e13.png", 1080)
            + cols(callout("warn", "Bỏ mẹo DCGAN", f"Sụp {n('e13.nobn.frac')}% thời gian sau epoch 1, không seed nào hồi phục; FID {n('e13.nobn.fid.m')}."),
                   callout("info", "Bão hòa + lr D 10⁻³", f"Sụp {n('e13.sat.frac')}% thời gian; cuối cùng đủ lớp nhưng chỉ 1 seed hồi phục thật (FD nhẹ từng seed {n('e13.sat.fdl')})."))
            + src("Entropy nhãn (bit): cao là đủ chữ số; dưới 2,5 bit là sụp. FD nhẹ: FD-MNIST trên 1 000 ảnh, chỉ để xem xu hướng. 60 epoch, 3 seed; đo mỗi 100 bước. Tiêu chí bỏ epoch đầu và thêm FD cuối được chỉnh sau khi xem dữ liệu. "
                  f"Baseline không sụp lần nào, FID {n('e13.base.fid.m')}."))


def d2_e14(old, so, go):
    return (cols(img("d2_e14.png", 640),
                 callout("good", "FID ở 25 và 200 giây", f"200 giây: GAN {n('e14.DCGAN.200.m')}, VAE {n('e14.VAE.200.m')}, AE {n('e14.AE.200.m')}. Ở 25 giây: GAN {n('e14.DCGAN.25.m')}, VAE {n('e14.VAE.25.m')}.")
                 + callout("info", "Dù ít epoch hơn", f"Trong 200 giây: GAN {n('e14.DCGAN.200.ep')} epoch, VAE {n('e14.VAE.200.ep')}, AE {n('e14.AE.200.ep')}.")
                 + callout("info", "AE bão hòa sớm", f"FID của AE gần như đứng yên từ 50 giây ({n('e14.AE.50.m')} rồi {n('e14.AE.200.m')})."), "640px 1fr")
            + src("Chỉ tính thời gian các bước cập nhật (đồng bộ CUDA trước khi bấm giờ), checkpoint ở 25, 50, 100, 200 giây; 5 seed, GPU T4."))


def d2_e15(old, so, go):
    return (cols(img("d2_e15.png", 660),
                 callout("good", "Không ô nào hỏng", f"{n('e15.bad')}/{n('e15.n')} lượt hỏng, kể cả khi lr D gấp 20 lần lr G.")
                 + callout("info", "lr của G quyết định", f"Hàng lr G = 5·10⁻⁵: FID {n('e15.low.min')} đến {n('e15.low.max')} ở cả bốn cột.")
                 + callout("warn", "Ô tốt nhất cần seed mới để xác nhận", f"lr G {n('e15.best.g')}, lr D {n('e15.best.d')}: FID {n('e15.best')} (mặc định {n('e15.def')}); chọn sau khi xem lưới, cần seed mới để xác nhận."), "660px 1fr")
            + src("Lưới 4 × 4, 3 seed mỗi ô, 30 epoch; chữ đậm là cấu hình mặc định của DCGAN."))


def d2_ket_luan(old, so, go):
    rows = [["Thứ tự FID GAN < VAE < AE", f"Vững với 5 seed và ở cùng giây GPU; đúng từ epoch 5 trở đi"],
            ["Vì sao AE tái tạo tốt hơn VAE", "Có bằng chứng: số chiều VAE dùng đi theo β, không theo z"],
            ["GAN hỏng", "Loss bão hòa kèm lr D cao: gradient G nhỏ đi khoảng " + n("e11.gn.orders") + " bậc độ lớn; bỏ mẹo DCGAN: sụp; R1 ngăn được"],
            ["Tốc độ học", "16 cặp lr đều không hỏng; lr của G quan trọng hơn"],
            ["Precision, recall", f"GAN thắng nhờ độ phủ (recall {n('e12.DCGAN.ep30.recall.m')}), VAE nhỉnh về độ giống (precision {n('e12.VAE.ep30.precision.m')})"]]
    return tbl(["Vấn đề", "Kết luận"], rows, "dense")


def huong_moi(old, so, go):
    rows = [["Xác nhận ô tốt nhất của E15 bằng seed mới", f"FID {n('e15.best')} được chọn sau khi xem cả lưới"],
            ["L1 kèm giữ KL vừa phải (đặt giới hạn dưới cho σ, hoặc prior học được)", "E18: hàm cho ảnh nét nhất lại làm mã xa tiên nghiệm"],
            ["Precision, recall trên đặc trưng khác Inception", "Nhận xét “GAN thắng nhờ độ phủ” mới đo trên Inception"],
            ["Diffusion, flow trên cùng decoder", "Xem họ mô hình mới có vượt GAN khi giữ cùng decoder"],
            ["Bất thường bằng tỉ số likelihood", "Chữ số 1 có AUROC dưới 0,5 (E7)"]]
    return (tbl(["Hướng tiếp theo", "Xuất phát từ kết quả đo"], rows, "dense")
            + src(f"Nguồn: Rybkin {cite('rybkin21')}; Kynkäänniemi {cite('kynk19', 'kynk23')}; Kingma {cite('kingma21')}; Nalisnick {cite('nalisnick19')}."))


BUILDERS = {"@d2_tong": d2_tong, "@d2_e10": d2_e10, "@d2_e11a": d2_e11a, "@d2_e11b": d2_e11b, "@d2_e12": d2_e12,
            "@d2_e13": d2_e13, "@d2_e14": d2_e14, "@d2_e15": d2_e15, "@d2_ket_luan": d2_ket_luan, "@huong_moi": huong_moi}
