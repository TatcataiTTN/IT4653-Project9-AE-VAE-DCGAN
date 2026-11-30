# Tài liệu nộp

| Tệp | Nội dung | Trạng thái |
|---|---|---|
| `Bao_cao_DeTai9.pdf` | Báo cáo theo mẫu của nhóm, chương 1 đến 4 dài 12 trang, sau đó 40 tài liệu tham khảo (mọi trích dẫn và URL bấm được); có công thức ELBO, BatchNorm, tích chập và hai thuật toán huấn luyện; Phụ lục D có 7 sơ đồ draw.io (kiến trúc từng lớp, DCGAN, CVAE và CGAN, đường đo FID, UML lớp, luồng chạy); Phụ lục E có 18 hình kết quả chi tiết kèm giải thích (dữ liệu thật, đường học theo epoch, BCE và KL, ảnh sinh theo z và theo epoch, bản đồ ẩn ba seed, nội suy, loss GAN theo epoch, BatchNorm, Fashion-MNIST, ảnh CelebA do mô hình sinh, E7, CVAE và CGAN); đủ phần bắt buộc và phần mở rộng; 4 trên 5 mục tiêu đo được đạt | Đủ nội dung, chờ nhóm duyệt và điền tỉ lệ đóng góp ở Phụ lục B |
| `Slide_bao_ve.pdf` | Slide bảo vệ cuối kỳ (70 slide: 46 slide chính khoảng 20 phút, 4 slide tài liệu, 19 slide phụ lục mở khi được hỏi). Đi đúng bốn chương của báo cáo: mục lục và tổng quan; mỗi chương mở bằng một slide liệt kê các mục; tiêu đề slide ghi số mục của báo cáo (1.1 đến 3.2, 4) và chủ đề, câu kết luận ngay dưới; kết quả chi tiết, sơ đồ và hướng phát triển chi tiết ở phụ lục | Đủ nội dung, chờ nhóm duyệt |
| `Kich_ban_bao_ve.md` | Lời nói theo từng slide bảo vệ, chia cho 4 người, kèm câu hỏi dự kiến | Chờ nhóm duyệt |
| `Slide_bao_cao_tien_do_26-11.pdf` | Slide báo cáo tiến độ 26/11/2026 (13 slide), tiến độ khoảng 72% theo thang điểm của đề | Dùng cho buổi báo cáo giữa kỳ |
| `Kich_ban_tien_do_26-11.md` | Lời nói theo từng slide tiến độ, chia cho 4 người, khoảng 10 phút, kèm câu hỏi dự kiến | Dùng cho buổi báo cáo giữa kỳ |

Câu hỏi tập bảo vệ theo phần của từng người: `docs/cau-hoi-bao-ve.md`. Mọi số trong các PDF đọc từ `nhat_ky_thi_nghiem.csv`. Biên tập báo cáo và slide: em Nghĩa. Ai muốn sửa thì sửa thẳng nguồn trong [`nguon/`](nguon/) rồi dựng lại (xem dưới).

## Sửa và dựng lại

| Thư mục | Nội dung | Lệnh dựng (chạy từ gốc repo) | Cần |
|---|---|---|---|
| [`nguon/bao_cao/`](nguon/bao_cao/) | Báo cáo LaTeX: `main.tex`, các chương ở `sections/` (`01_gioi_thieu.tex` đến `04_ket_luan.tex`, phụ lục `96_phu_luc_tai_lap.tex`, tài liệu tham khảo `97_tai_lieu_tham_khao.tex`) | `sh tai_lieu_nop/nguon/bao_cao/build.sh` | XeLaTeX (TeX Live), gói minted và `pygmentize`, python3 có numpy, matplotlib |
| [`nguon/hinh_ket_qua/`](nguon/hinh_ket_qua/) | `ve_hinh.py` vẽ 18 hình kết quả chi tiết (PDF cho báo cáo, PNG cho slide) và ghi số dùng trong lời giải thích (`out/so_lieu.tex`, `out/so_lieu.json`) | `python3 tai_lieu_nop/nguon/hinh_ket_qua/ve_hinh.py` (build.sh tự gọi); đặt `BTL_DATA_DIR` tới thư mục có `mnist/`, `fashion/` chứa `t10k-*-ubyte.gz` để vẽ lại hình dữ liệu thật | python3, numpy, matplotlib, pillow |
| [`nguon/slide/`](nguon/slide/) | Slide bảo vệ và slide tiến độ dạng HTML, sinh bằng Python | xem dưới | python3; xuất PDF cần `playwright` (Chromium) và `img2pdf` |

**Báo cáo.** `build.sh` chạy `gen_assets.py` (đọc `nhat_ky_thi_nghiem.csv`, `results/`, sinh bảng ở `generated/`, hình ở `figures/demo/`, số liệu `\num{...}` ở `generated/so_lieu.tex`) rồi XeLaTeX ba lần, ra `main.pdf` trong cùng thư mục. Đừng gõ số tay vào `sections/`: dùng `\num{khóa}` để số luôn khớp nhật ký. Sửa xong thì chép `main.pdf` thành `tai_lieu_nop/Bao_cao_DeTai9.pdf`. Thân bài (chương 1 đến 4) nên giữ trong 12 trang.

**Slide bảo vệ.** Nội dung ở `tien_do_26_11.py` (khung, phần kết quả), `bao_ve_them.py` (động lực, lý thuyết, siêu tham số, sơ đồ, hướng nghiên cứu) và `ket_qua_them.py` (slide kết quả chi tiết dùng hình của `hinh_ket_qua/`). Thứ tự, tiêu đề theo mục của báo cáo, slide mở chương, mục lục và phụ lục do `bo_cuc_bao_ve.py` quyết định (bảng `BO_CUC`, `PHU_LUC`): muốn chuyển một slide giữa phần chính và phụ lục, hay đổi tiêu đề, sửa ở đó. Sau khi dựng, `out_bv/bo_cuc.json` ghi số slide và người nói để sửa kịch bản:

```bash
cd tai_lieu_nop/nguon/slide
python3 tien_do_26_11.py --bao-ve --out out_bv/deck.html   # bỏ --bao-ve: slide tiến độ, ra out/deck.html
python3 fit_up.py out_bv/deck.html                          # co chữ cho vừa khung
python3 check_deck.py out_bv/deck.html                      # báo slide tràn (phải 0 flagged)
python3 render.py out_bv/deck.html out_bv/png out_bv/deck.pdf
```

Chép `out_bv/deck.pdf` thành `tai_lieu_nop/Slide_bao_ve.pdf`. Kịch bản nói nằm ngay ở `Kich_ban_*.md` trong thư mục này. Các thư mục `out/`, `out_bv/` và `main.pdf` trong `nguon/` không đưa lên git.
