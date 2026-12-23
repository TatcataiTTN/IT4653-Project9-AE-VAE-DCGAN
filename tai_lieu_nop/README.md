# Tài liệu nộp

| Tệp | Nội dung | Trạng thái |
|---|---|---|
| `Bao_cao_DeTai9.pdf` | Báo cáo. Thân bài (chương 1 đến 4) 12 trang, đúng giới hạn 8 đến 12 trang của đề bài: giới thiệu và năm câu hỏi; mục 1.2 có bảng phân công chi tiết từng thành viên (phần đề bài, thí nghiệm theo đề và bổ sung, chạy và kiểm số, mã chịu trách nhiệm, nội dung báo cáo, slide, kiểm tra chéo, tỉ lệ 25% mỗi người); cơ sở lý thuyết (ELBO, phép đổi biến, GAN, FID, precision và recall), dữ liệu, kiến trúc, quy trình; kết quả E1 đến E8 và phân tích; mục 3.3 tóm tắt mười thí nghiệm kiểm chứng E9 đến E18 bằng một bảng; kết luận. Phụ lục A tái lập, B bảng B.1 (MSSV) và khai báo AI, C siêu tham số, D thuật toán và 7 sơ đồ draw.io, E kết quả chi tiết, F toàn văn E9 đến E18 (phương pháp, bảng, hình). 48 tài liệu tham khảo | Bản nộp |
| `Slide_bao_ve.pdf`, `Slide_bao_ve.pptx` | Bộ slide bảo vệ đầy đủ, 66 slide (57 slide chính và 9 slide phụ lục): mọi thí nghiệm E1 đến E18, sơ đồ, hàm mất mát, kết luận. Tiêu đề theo mục của báo cáo (E9 đến E18 nằm ở mục 3.3). Bản PPTX sửa được, lời nói nằm ở ghi chú từng slide | Bản nộp |
| `Kich_ban_bao_ve.md` | Lời nói cho 66 slide, khoảng 31 phút, theo người trình bày | Bản nộp |
| `Slide_rut_gon_12_slide.pdf`, `Kich_ban_rut_gon_12_slide.md` | Bản rút gọn 12 slide (đề bài quy định 8 đến 12 slide) và lời nói của nó, dùng khi chỉ có thời gian trình bày ngắn | Tùy chọn |

Câu hỏi tập bảo vệ theo phần của từng người: `docs/cau-hoi-bao-ve.md`. Mọi số trong các PDF đọc từ `nhat_ky_thi_nghiem.csv`. Biên tập báo cáo và slide: em Nghĩa. Ai muốn sửa thì sửa thẳng nguồn trong [`nguon/`](nguon/) rồi dựng lại (xem dưới).

## Sửa và dựng lại

| Thư mục | Nội dung | Lệnh dựng (chạy từ gốc repo) | Cần |
|---|---|---|---|
| [`nguon/bao_cao/`](nguon/bao_cao/) | Báo cáo LaTeX: `main.tex`, các chương ở `sections/` (`01_gioi_thieu.tex` đến `04_ket_luan.tex`, mục 3.3 `03d_tom_tat_kiem_chung.tex`, phụ lục `96_phu_luc_tai_lap.tex`, `98_phu_luc_ket_qua.tex`, `99_phu_luc_kiem_chung.tex`, tài liệu tham khảo `97_tai_lieu_tham_khao.tex`) | `sh tai_lieu_nop/nguon/bao_cao/build.sh` | XeLaTeX (TeX Live), gói minted và `pygmentize`, python3 có numpy, matplotlib |
| [`nguon/hinh_ket_qua/`](nguon/hinh_ket_qua/) | `ve_hinh.py` vẽ 18 hình kết quả chi tiết (PDF cho báo cáo, PNG cho slide) và ghi số dùng trong lời giải thích (`out/so_lieu.tex`, `out/so_lieu.json`) | `python3 tai_lieu_nop/nguon/hinh_ket_qua/ve_hinh.py` (build.sh tự gọi); đặt `BTL_DATA_DIR` tới thư mục có `mnist/`, `fashion/` chứa `t10k-*-ubyte.gz` để vẽ lại hình dữ liệu thật | python3, numpy, matplotlib, pillow |
| [`nguon/slide/`](nguon/slide/) | Slide bảo vệ dạng HTML, sinh bằng Python | xem dưới | python3; xuất PDF cần `playwright` (Chromium) và `img2pdf` |

**Báo cáo.** `build.sh` chạy `gen_assets.py` (đọc `nhat_ky_thi_nghiem.csv`, `results/`, sinh bảng ở `generated/`, hình ở `figures/demo/`, số liệu `\num{...}` ở `generated/so_lieu.tex`) rồi XeLaTeX ba lần, ra `main.pdf` trong cùng thư mục. Đừng gõ số tay vào `sections/`: dùng `\num{khóa}` để số luôn khớp nhật ký. Sửa xong thì chép `main.pdf` thành `tai_lieu_nop/Bao_cao_DeTai9.pdf`. Thân bài (chương 1 đến 4) phải giữ trong 12 trang; chi tiết mới đưa vào Phụ lục F. Luôn dựng bằng `build.sh`, không gọi xelatex trực tiếp.

**Slide bảo vệ.** Nội dung ở `tien_do_26_11.py` (khung, phần kết quả), `bao_ve_them.py` (động lực, lý thuyết, siêu tham số, sơ đồ, hướng nghiên cứu) và `ket_qua_them.py` (slide kết quả chi tiết dùng hình của `hinh_ket_qua/`). Thứ tự, tiêu đề theo mục của báo cáo, slide mở chương, mục lục và phụ lục do `bo_cuc_bao_ve.py` quyết định (bảng `BO_CUC`, `PHU_LUC`): muốn chuyển một slide giữa phần chính và phụ lục, hay đổi tiêu đề, sửa ở đó; slide gộp (lý thuyết, thước đo, kế hoạch, mở rộng, phân tích) viết trong các hàm `_boi_canh`, `_ae_vae`, `_gan`, `_do_luong`, `_ke_hoach`, `_mo_rong`, `_vi_sao`. Slide cũ không có trong hai bảng thì bị bỏ, danh sách in ra khi dựng. Sau khi dựng, `out_bv/bo_cuc.json` ghi số slide và người nói để sửa kịch bản:

```bash
cd tai_lieu_nop/nguon/slide
python3 hinh_dot2.py; python3 hinh_dot3.py              # hình cỡ slide của E10 đến E18
# bộ nộp 66 slide
python3 tien_do_26_11.py --bao-ve --out out_bv/deck.html && python3 fit_up.py out_bv/deck.html
python3 check_deck.py out_bv/deck.html                      # phải 0 flagged
python3 render.py out_bv/deck.html out_bv/png out_bv/deck.pdf
python3 xuat_pptx.py out_bv/deck.html ../../Slide_bao_ve.pptx ../../Kich_ban_bao_ve.md
# bản rút gọn 12 slide, tùy chọn (danh sách GON trong bo_cuc_bao_ve.py)
python3 tien_do_26_11.py --bao-ve --gon --out out_gon/deck.html && python3 fit_up.py out_gon/deck.html
python3 check_deck.py out_gon/deck.html
python3 render.py out_gon/deck.html out_gon/png out_gon/deck.pdf
python3 xuat_pptx.py out_gon/deck.html ../../Slide_rut_gon_12_slide.pptx ../../Kich_ban_rut_gon_12_slide.md
```

Chép `out_bv/deck.pdf` thành `tai_lieu_nop/Slide_bao_ve.pdf`; bản rút gọn thì chép `out_gon/deck.pdf` thành `tai_lieu_nop/Slide_rut_gon_12_slide.pdf`. Cần Chrome và các gói trong `requirements-docs.txt` ở gốc kho. Các thư mục `out/`, `out_bv/`, `out_gon/` và `main.pdf` trong `nguon/` không đưa lên git.
