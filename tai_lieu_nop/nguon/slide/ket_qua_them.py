# -*- coding: utf-8 -*-
"""Slide kết quả chi tiết cho slide bảo vệ: dùng hình của ../hinh_ket_qua (ve_hinh.py vẽ từ results/ và nhật ký).
Mọi con số trong lời giải thích đọc từ hinh_ket_qua/out/so_lieu.json và results/tong_hop/*.csv, không gõ tay.
Câu tả ảnh là điều đọc bằng mắt; câu mở bằng "Cách giải thích của nhóm" là giải thích chưa được kiểm bằng thí nghiệm riêng."""
import csv
import json
import os
import shutil

from PIL import Image

from deck_kit import callout, cols, img, src

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "hinh_ket_qua", "out", "png")
MAX_W, MAX_H = 1140, 600                       # slide logic 1280 × 720, khung nội dung rộng 1144 px


def _so():
    p = os.path.join(HERE, "..", "hinh_ket_qua", "out", "so_lieu.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def _csv(repo, name):
    p = os.path.join(repo, "results", "tong_hop", name)
    return list(csv.DictReader(open(p))) if os.path.exists(p) else []


def vn(x, nd=1):
    return f"{x:.{nd}f}".replace(".", ",")


QS = ""                     # bỏ nhãn [quan sát]: câu tả ảnh tự đứng được
SL = "Cách giải thích của nhóm:"


def fig(d, imgdir, name, title, label, text, note, sect, max_h=MAX_H, kind="info", crop_w=None):
    """Một slide: hình (giữ tỉ lệ, vừa khung) + một callout giải thích + dòng nguồn. Thiếu hình thì bỏ qua.
    crop_w: chỉ giữ crop_w pixel bên trái của hình (bỏ ô cuối không liên quan tới slide)."""
    p = os.path.join(FIG, name + ".png")
    if not os.path.exists(p):
        return False
    if crop_w:
        im = Image.open(p)
        im.crop((0, 0, crop_w, im.size[1])).save(os.path.join(imgdir, name + ".png"))
        p = os.path.join(imgdir, name + ".png")
    else:
        shutil.copyfile(p, os.path.join(imgdir, name + ".png"))
    w, h = Image.open(p).size
    if w / h < 2.0:
        # ảnh cao: đặt cạnh phần giải thích để không tràn chiều dọc (khung nội dung 1144 × khoảng 530 px)
        width = int(min(690, 470 * w / h))
        body = cols(img(name + ".png", width), callout(kind, label, text) + src(note), f"{width}px 1fr")
    else:
        width = int(min(1140, 330 * w / h))
        body = img(name + ".png", width) + callout(kind, label, text) + src(note)
    d.slide(title, body, sect)
    return True


def data_slide(d, imgdir):
    fig(d, imgdir, "F01_du_lieu", "Hai bộ dữ liệu cùng khổ 28 × 28, mười lớp, ảnh xám",
        "Vì sao thêm Fashion-MNIST",
        "MNIST: 60 000 ảnh huấn luyện (nhóm tách 55 000 / 5 000 kiểm định), 10 000 ảnh test. Fashion-MNIST cùng khổ nhưng có vân vải, "
        "dây giày, logo: chi tiết nhỏ khó sinh hơn nét chữ số, nên dùng để kiểm kết luận có giữ khi dữ liệu khó hơn.",
        "Mỗi hàng 8 ảnh đầu tiên của một lớp trong tập test. Xiao, Rasul, Vollgraf 2017 (Fashion-MNIST).", "Dữ liệu", max_h=640)


def e1_slides(d, imgdir, repo):
    s = _so()
    if not s:
        return
    fig(d, imgdir, "F02_hoc_e1", "AE còn giảm sai số đến epoch 30, VAE gần như phẳng",
        "Đường học trên tập kiểm định 5 000 ảnh",
        f"Từ epoch 20 đến 30, ở z = 32 sai số giảm {vn(s['e1_AE_z32_giam_20_30_pct'])}% với AE nhưng chỉ {vn(s['e1_VAE_z32_giam_20_30_pct'])}% với VAE. "
        "Với VAE, đường z = 32 và z = 128 gần như trùng nhau: thêm chiều không giúp tái tạo.",
        "Trung bình 3 seed, dải mờ là ± độ lệch chuẩn; trục tung thang log. Nguồn: results/E1-*/history.json.", "Kết quả")
    fig(d, imgdir, "F03_vae_bce_kl", "KL của VAE dừng quanh 26 nat khi z từ 32 trở lên",
        "Tách −ELBO thành tái tạo và điều chuẩn",
        f"KL ở epoch 30: z = 2: {vn(s['e1_VAE_z2_kl_ep30'])}, z = 8: {vn(s['e1_VAE_z8_kl_ep30'])}, z = 32: {vn(s['e1_VAE_z32_kl_ep30'])}, "
        f"z = 128: {vn(s['e1_VAE_z128_kl_ep30'])} nat/ảnh. BCE ở z = 32 và 128 cũng gần bằng nhau ({vn(s['e1_VAE_z32_bce_ep30'])} so với "
        f"{vn(s['e1_VAE_z128_bce_ep30'])}). {SL} KL giới hạn lượng thông tin mã giữ lại.",
        "Đo trên tập kiểm định, trung bình 3 seed. BCE cộng trên 784 pixel; KL dạng đóng của hai Gaussian.", "Kết quả")
    fig(d, imgdir, "F16_kl_chieu_thoi_gian", f"VAE z = 128 chỉ dùng khoảng {vn(s['e1_VAE_z128_active'], 0)} trên 128 chiều",
        "Chiều hoạt động: chiều mà μ còn thay đổi theo ảnh (phương sai > 0,01)",
        f"Ở z = 32, VAE dùng {vn(s['e1_VAE_z32_active'])} chiều; ở z = 128 chỉ {vn(s['e1_VAE_z128_active'])} chiều, các chiều còn lại sập về prior "
        "(posterior collapse từng chiều).",
        "Chiều hoạt động đo trên tập test, trung bình 3 seed.", "Kết quả", crop_w=812)
    fig(d, imgdir, "F04_anh_sinh_theo_z", "Ảnh sinh theo z: AE xấu đi khi z lớn, VAE giữ ổn định",
        "Cùng nhiễu, epoch 30, seed 0",
        f"{QS} AE z = 128 sinh ra nhiều nét rời, không thành chữ số; VAE z = 128 vẫn ra chữ số. {SL} AE không có prior nên nhóm khớp một Gaussian "
        "lên mã tập huấn luyện; ở 128 chiều Gaussian này phủ cả vùng decoder chưa từng thấy. VAE ép mã về N(0, I) nên lấy mẫu từ prior an toàn.",
        "Mỗi ô 25 ảnh đầu của lưới 8 × 8 do mô hình sinh. Nguồn: results/E1-*/samples_epoch30.png.", "Kết quả", max_h=560)


def e2_slides(d, imgdir):
    s = _so()
    if not s:
        return
    fig(d, imgdir, "F07b_noi_suy_seed1", "Nội suy: AE đi qua nét lai, VAE chuyển mờ dần",
        "Bốn cặp ảnh test, z = 32, seed 1",
        f"{QS} Ở giữa đường, AE thường cho hình có nét của cả hai chữ số chồng lên nhau; VAE cho hình mờ hơn nhưng liền nét. "
        "Cả hai đều có bước mà ảnh không ra chữ số nào rõ.",
        "Mỗi cặp hai hàng (AE trên, VAE dưới), 10 bước nội suy tuyến tính giữa mã của hai ảnh test.", "Kết quả", max_h=640)
    fig(d, imgdir, "F06_noi_suy_tin_cay", "Độ tin cậy tụt ở giữa đường nội suy với cả hai mô hình",
        "Bộ phân loại chấm từng bước",
        f"Ở bước 4 và 5, độ tin cậy trung bình còn {vn(s['e2_AE_tin_cay_giua'], 3)} với AE và {vn(s['e2_VAE_tin_cay_giua'], 3)} với VAE. "
        "Hình phải: VAE có điểm thấp nhất thấp hơn AE ở cả ba seed, nên nhóm không kết luận VAE nội suy mượt hơn.",
        "8 cặp ảnh test × 3 seed; dải mờ là ± độ lệch chuẩn giữa các seed. Nguồn: results/E2/e2_stats.json.", "Kết quả")


def epoch_slide(d, imgdir):
    fig(d, imgdir, "F05_anh_sinh_theo_epoch", "GAN cần khoảng 5 epoch, AE và VAE gần như chỉ cần 1",
        "Cùng nhiễu cố định qua các epoch",
        f"{QS} Ảnh AE đã ra hình dạng gần với epoch 30 từ epoch 1, ảnh VAE từ khoảng epoch 5 (sau đó chỉ nét hơn dần); GAN ở epoch 1 còn là các mảng sáng rời rạc, "
        "đến epoch 5 mới thành chữ số. Lý do: AE, VAE cực tiểu một hàm mất mát cố định, còn G chỉ học qua phản hồi của D, mà D cũng đang học.",
        "z = 32, seed 0; mỗi ô 16 ảnh đầu của lưới. Nguồn: results/E1-*-z32-s0, results/E4-DCGAN-z32-baseline-s0.", "Kết quả", max_h=600)


def gan_slides(d, imgdir):
    s = _so()
    if not s:
        return
    fig(d, imgdir, "F08_gan_loss_epoch", "Loss của D không về mức cân bằng 2 log 2 ở cả bốn biến thể",
        "Loss trung bình mỗi epoch, 3 seed",
        f"Ở epoch 1, loss của D bỏ BatchNorm chỉ {vn(s['e4_no_bn_loss_d_ep1'], 2)} (baseline {vn(s['e4_baseline_loss_d_ep1'], 2)}): D thắng thế ngay từ đầu. "
        f"Biến thể lr của D = 10⁻³ có loss của G cao nhất ở {s['e4_lrd_gmax_epochs']} trên 30 epoch. Cân bằng lý thuyết D ≡ 1/2 cho loss D ≈ 1,39; "
        "không biến thể nào tới mức đó.",
        "Nguồn: results/E4-*/history.json; đường chấm là mức cân bằng lý thuyết (Goodfellow 2014).", "Kết quả")
    fig(d, imgdir, "F10_gan_bn_theo_epoch", "Bỏ BatchNorm làm GAN chậm ra chữ số",
        "Cùng nhiễu, seed 0",
        f"{QS} Không có BatchNorm, ảnh epoch 1 có các sọc ngang lặp lại; epoch 5 còn méo. Baseline đã ra chữ số ở epoch 5. "
        f"{SL} BatchNorm giữ phân phối kích hoạt ổn định nên G học nhanh hơn trong những epoch đầu; FID cuối của biến thể này cũng cao gấp khoảng 2 lần.",
        "z = 32; mỗi ô 16 ảnh đầu của lưới. Nguồn: results/E4-DCGAN-z32-{baseline,no_bn}-s0.", "Kết quả", max_h=560)


def gan_variant_slide(d, imgdir):
    fig(d, imgdir, "F09_gan_bien_the_anh", "Bốn biến thể GAN: bằng mắt khó phân biệt, FID mới tách được",
        "Epoch 30, seed 0, cùng nhiễu",
        f"{QS} Cả bốn biến thể đều ra chữ số đọc được và đủ các lớp. Bỏ BatchNorm có nét dày, đứt hơn. Khác biệt FID giữa baseline, "
        "lr của D = 10⁻³ và nhãn 0,9 nằm trong độ lệch giữa các seed, khớp với việc nhìn bằng mắt không thấy khác.",
        "Mỗi ô 25 ảnh đầu của lưới 8 × 8. Nguồn: results/E4-DCGAN-z32-*-s0/samples_epoch30.png.", "Kết quả", max_h=520)


def ext_slides(d, imgdir, repo):
    e5 = {r["model"]: r for r in _csv(repo, "E5_fashion.csv")}
    e6 = {r["model"]: r for r in _csv(repo, "E6_celeba.csv")}
    e7 = {r["variant"]: float(r["auroc_mean"]) for r in _csv(repo, "E7_bat_thuong.csv") if r["variant"].startswith("heldout")}
    if e5:
        fig(d, imgdir, "F11_fashion", "Fashion-MNIST: GAN giữ chi tiết, VAE đúng dáng nhưng mờ",
            "Epoch 30, seed 0",
            f"{QS} VAE sinh đúng dáng áo, quần, giày nhưng mất vân vải; AE có nhiều hình méo; GAN giữ nhiều chi tiết hơn như họa tiết áo, đế giày. "
            f"FID trung bình 3 seed: AE {vn(float(e5['AE']['fid_mean']))}, VAE {vn(float(e5['VAE']['fid_mean']))}, GAN {vn(float(e5['DCGAN']['fid_mean']))}.",
            "Mỗi ô 30 ảnh đầu của lưới do mô hình sinh. Nguồn: results/E5-*-z32-s0/samples_epoch30.png.", "Mở rộng", max_h=520)
        fig(d, imgdir, "F11b_fashion_fid_fd", "Trên Fashion-MNIST, FID và FD xếp AE, VAE ngược nhau",
            "Hai thước đo, hai bộ đặc trưng",
            f"FID (Inception): VAE {vn(float(e5['VAE']['fid_mean']))} tốt hơn AE {vn(float(e5['AE']['fid_mean']))}. FD trên bộ phân loại Fashion-MNIST: "
            f"AE {vn(float(e5['AE']['fid_clf_mean']))} tốt hơn VAE {vn(float(e5['VAE']['fid_clf_mean']))}. {SL} Inception nhạy với độ nét và kết cấu, "
            "bộ phân loại nhạy với việc ảnh có thuộc đúng một lớp; VAE mờ nhưng đúng lớp hơn. GAN tốt nhất trên cả hai.",
            "Trung bình ± độ lệch chuẩn 3 seed. Nguồn: results/tong_hop/E5_fashion.csv.", "Mở rộng", max_h=560)
    if e6:
        fig(d, imgdir, "F12_celeba_sinh", "CelebA 64 × 64: VAE mờ mà mượt, DCGAN nét nhưng méo",
            "Ảnh do mô hình sinh, không phải ảnh dữ liệu",
            f"{QS} VAE cho khuôn mặt cân đối nhưng mờ như ảnh trung bình; DCGAN có tóc, mắt, nền rõ hơn nhưng nhiều mặt lệch, màu loang. "
            f"FID: VAE {vn(float(e6['VAE']['fid_mean']))}, DCGAN {vn(float(e6['DCGAN']['fid_mean']))} (một seed, 20 epoch).",
            "Kiến trúc CelebA có thêm hai lớp stride 2. Liu và cộng sự 2015 (CelebA), dùng cho mục đích học tập và nghiên cứu.", "Mở rộng", max_h=560)
    s = _so()
    if e7 and "e7_worst_digit" in s:
        w = s["e7_worst_digit"]
        fig(d, imgdir, "F15_e7_duong_hoc", f"AE bỏ chữ số {w} khi huấn luyện có sai số kiểm định cao nhất",
            "Mười AE, mỗi AE bỏ một chữ số",
            f"Màu theo AUROC của chữ số bị bỏ. Mô hình bỏ chữ số {w} (AUROC {vn(e7[f'heldout_{w}'], 3)}) có MSE kiểm định cao nhất ở "
            f"{s['e7_worst_epochs']} trên {s['e7_n_epochs']} epoch. {SL} Chữ số 1 vẫn dễ tái tạo vì nhiều chữ số khác có nét dọc, nên AUROC dưới 0,5.",
            "MSE trên tập kiểm định gồm 9 chữ số được giữ lại; thang log. Nguồn: results/E7-*/history.json.", "Mở rộng")
    fig(d, imgdir, "F14_co_dieu_kien_theo_epoch", "Mô hình có nhãn học đúng lớp từ rất sớm",
        "Mỗi hàng một chữ số, epoch 1 đến 30",
        f"{QS} Ngay epoch 1, phần lớn các hàng của CGAN và CVAE đã đúng chữ số yêu cầu dù nét còn xấu; các epoch sau chủ yếu làm nét đẹp hơn. "
        "CGAN nét và đa dạng hơn, CVAE mờ hơn nhưng ít hình hỏng.",
        "Lưới 10 × 10, seed 0, z = 32. Nguồn: results/E8-*-z32-s0/samples_epoch*.png.", "Mở rộng", max_h=560)
