# Tài liệu nộp

| Tệp | Nội dung | Trạng thái |
|---|---|---|
| `Bao_cao_DeTai9.pdf` | Báo cáo theo mẫu của nhóm, chương 1 đến 4 dài 30 trang (mục 2.3 có bảng danh mục thí nghiệm E1 đến E18; mục 3.3 kiểm chứng E10 đến E15; mục 3.4 đo trực tiếp E16 đến E18 và khảo sát siêu tham số E9, số và bảng sinh bằng `nguon/bao_cao/gen_dot3.py`; chương 4 kết luận theo năm câu hỏi), sau đó 46 tài liệu tham khảo (mọi trích dẫn và URL bấm được); có công thức ELBO, BatchNorm, tích chập và hai thuật toán huấn luyện; Phụ lục D có 7 sơ đồ draw.io (kiến trúc từng lớp, DCGAN, CVAE và CGAN, đường đo FID, UML lớp, luồng chạy); Phụ lục E có 18 hình kết quả chi tiết kèm giải thích (dữ liệu thật, đường học theo epoch, BCE và KL, ảnh sinh theo z và theo epoch, bản đồ ẩn ba seed, nội suy, loss GAN theo epoch, BatchNorm, Fashion-MNIST, ảnh CelebA do mô hình sinh, E7, CVAE và CGAN); đủ phần bắt buộc và phần mở rộng; 4 trên 5 mục tiêu đo được đạt | Đủ nội dung, chờ nhóm duyệt và điền tỉ lệ đóng góp ở Phụ lục B |
| `Slide_bao_ve.pdf` | Slide bảo vệ cuối kỳ, 66 slide: 57 slide chính (slide 22 là danh mục thí nghiệm; mục 3.3, slide 34 đến 41, là phần kiểm chứng E10 đến E15, hình vẽ bằng `nguon/slide/hinh_dot2.py`, nội dung ở `nguon/slide/dot2_slides.py`; mục 3.4, slide 42 đến 48, là E16 đến E18 và E9, hình vẽ bằng `nguon/slide/hinh_dot3.py`, nội dung ở `nguon/slide/dot3_slides.py`) đi đúng bốn chương của báo cáo (mục lục, tổng quan, slide mở mỗi chương, tiêu đề ghi số mục như 2.1, 3.2 và chủ đề, câu kết luận ngay dưới, 2 slide tài liệu) và 9 slide phụ lục mở khi được hỏi (gồm sơ đồ luồng chạy chi tiết và sơ đồ lớp các module). Slide 6 là lộ trình phát triển 4 làn (AE, VAE, đo lường và hậu duệ, GAN; mốc nhóm dùng tô đỏ, dựng bằng `nguon/slide/lo_trinh.py`). Chương 2 có thêm slide hàm mất mát, dữ liệu (ô số liệu), đầu vào và đầu ra từng mô hình (ảnh thật, ảnh sinh, số tham số), tối ưu (loss D, loss G và FID thật khi đổi lr của D), nhật ký chạy và thời gian huấn luyện; hình của các slide này sinh bằng `nguon/slide/hinh_bao_ve.py` vào `nguon/slide/assets/bao_ve/`. Chương 2 cũng có sơ đồ kiến trúc AE, VAE, DCGAN, CVAE, CGAN, sơ đồ đo FID và luồng chạy bốn bước; chương 3 có biểu đồ và ảnh sinh cho từng thí nghiệm | Đủ nội dung, chờ nhóm duyệt |
| `Slide_bao_ve.pptx` | Cùng 66 slide ở dạng PowerPoint sửa được: chữ là hộp chữ, bảng là bảng PowerPoint, sơ đồ draw.io H2 đến H7 vẽ lại thành khối, chữ, mũi tên của PowerPoint (một nhóm mỗi sơ đồ, bấm đúp để sửa từng khối), lộ trình slide 6 vẽ lại thành hình; biểu đồ và lưới ảnh sinh vẫn là ảnh. Lời trong kịch bản nằm ở phần ghi chú từng slide. Mở được bằng PowerPoint, Keynote, Google Slides | Sinh từ deck HTML |
| `Kich_ban_bao_ve.md` | Lời nói theo từng slide bảo vệ; mỗi người nói khối slide của mình (mục 3.4 đổi người theo thí nghiệm: anh Long E16, anh Tân E17, chị Tươi E18), slide do người khác làm có ghi người làm kiểm tra chéo; kèm câu hỏi dự kiến | Chờ nhóm duyệt |

Câu hỏi tập bảo vệ theo phần của từng người: `docs/cau-hoi-bao-ve.md`. Mọi số trong các PDF đọc từ `nhat_ky_thi_nghiem.csv`. Biên tập báo cáo và slide: em Nghĩa. Ai muốn sửa thì sửa thẳng nguồn trong [`nguon/`](nguon/) rồi dựng lại (xem dưới).

## Sửa và dựng lại

| Thư mục | Nội dung | Lệnh dựng (chạy từ gốc repo) | Cần |
|---|---|---|---|
| [`nguon/bao_cao/`](nguon/bao_cao/) | Báo cáo LaTeX: `main.tex`, các chương ở `sections/` (`01_gioi_thieu.tex` đến `04_ket_luan.tex`, phụ lục `96_phu_luc_tai_lap.tex`, tài liệu tham khảo `97_tai_lieu_tham_khao.tex`) | `sh tai_lieu_nop/nguon/bao_cao/build.sh` | XeLaTeX (TeX Live), gói minted và `pygmentize`, python3 có numpy, matplotlib |
| [`nguon/hinh_ket_qua/`](nguon/hinh_ket_qua/) | `ve_hinh.py` vẽ 18 hình kết quả chi tiết (PDF cho báo cáo, PNG cho slide) và ghi số dùng trong lời giải thích (`out/so_lieu.tex`, `out/so_lieu.json`) | `python3 tai_lieu_nop/nguon/hinh_ket_qua/ve_hinh.py` (build.sh tự gọi); đặt `BTL_DATA_DIR` tới thư mục có `mnist/`, `fashion/` chứa `t10k-*-ubyte.gz` để vẽ lại hình dữ liệu thật | python3, numpy, matplotlib, pillow |
| [`nguon/slide/`](nguon/slide/) | Slide bảo vệ dạng HTML, sinh bằng Python | xem dưới | python3; xuất PDF cần `playwright` (Chromium) và `img2pdf` |

**Báo cáo.** `build.sh` chạy `gen_assets.py` (đọc `nhat_ky_thi_nghiem.csv`, `results/`, sinh bảng ở `generated/`, hình ở `figures/demo/`, số liệu `\num{...}` ở `generated/so_lieu.tex`) rồi XeLaTeX ba lần, ra `main.pdf` trong cùng thư mục. Đừng gõ số tay vào `sections/`: dùng `\num{khóa}` để số luôn khớp nhật ký. Sửa xong thì chép `main.pdf` thành `tai_lieu_nop/Bao_cao_DeTai9.pdf`. Thân bài (chương 1 đến 4) nên giữ trong 12 trang.

**Slide bảo vệ.** Nội dung ở `tien_do_26_11.py` (khung, phần kết quả), `bao_ve_them.py` (động lực, lý thuyết, siêu tham số, sơ đồ, hướng nghiên cứu) và `ket_qua_them.py` (slide kết quả chi tiết dùng hình của `hinh_ket_qua/`). Thứ tự, tiêu đề theo mục của báo cáo, slide mở chương, mục lục và phụ lục do `bo_cuc_bao_ve.py` quyết định (bảng `BO_CUC`, `PHU_LUC`): muốn chuyển một slide giữa phần chính và phụ lục, hay đổi tiêu đề, sửa ở đó; slide gộp (lý thuyết, thước đo, kế hoạch, mở rộng, phân tích) viết trong các hàm `_boi_canh`, `_ae_vae`, `_gan`, `_do_luong`, `_ke_hoach`, `_mo_rong`, `_vi_sao`. Slide cũ không có trong hai bảng thì bị bỏ, danh sách in ra khi dựng. Sau khi dựng, `out_bv/bo_cuc.json` ghi số slide và người nói để sửa kịch bản:

```bash
cd tai_lieu_nop/nguon/slide
python3 hinh_dot2.py; python3 hinh_dot3.py              # hình cỡ slide của mục 3.3, 3.4
python3 tien_do_26_11.py --bao-ve --out out_bv/deck.html
python3 fit_up.py out_bv/deck.html                          # co chữ cho vừa khung
python3 check_deck.py out_bv/deck.html                      # báo slide tràn (phải 0 flagged)
python3 render.py out_bv/deck.html out_bv/png out_bv/deck.pdf
```

Chép `out_bv/deck.pdf` thành `tai_lieu_nop/Slide_bao_ve.pdf`. Bản PowerPoint sửa được: `python3 xuat_pptx.py out_bv/deck.html ../../Slide_bao_ve.pptx ../../Kich_ban_bao_ve.md` (cần Chrome và `python-pptx`). Kịch bản nói nằm ngay ở `Kich_ban_*.md` trong thư mục này. Các thư mục `out/`, `out_bv/` và `main.pdf` trong `nguon/` không đưa lên git.
