# Sơ đồ draw.io về mô hình và mã

Bảy sơ đồ, mỗi sơ đồ một trang A4 ngang. Kích thước tensor và số tham số trong hình **không gõ tay**: `src/model_info.py` chạy thử chính các lớp trong `src/` của repo (CPU, đầu vào ngẫu nhiên) và ghi `src/model_info.json`; `src/gen_pages.py` đọc tệp đó để sinh các tệp `.drawio`.

| Sơ đồ | Tệp | Dùng ở |
|---|---|---|
| 1. Ba họ mô hình dùng chung một decoder | [`H1_ba_ho_mot_decoder`](png/H1_ba_ho_mot_decoder.png) | báo cáo (Phụ lục D), slide tự học của anh Long, anh Tân, em Nghĩa |
| 2. Encoder và decoder từng lớp, kích thước và số tham số | [`H2_encoder_decoder`](png/H2_encoder_decoder.png) | báo cáo, slide bảo vệ 13, slide của anh Long |
| 3. DCGAN: Generator, Discriminator, hàm mất mát | [`H3_dcgan`](png/H3_dcgan.png) | báo cáo, slide bảo vệ 14, slide của anh Tân |
| 4. CVAE và CGAN: hai cách đưa nhãn vào | [`H4_cvae_cgan`](png/H4_cvae_cgan.png) | báo cáo, slide bảo vệ 28, slide của anh Tân, chị Tươi |
| 5. Bộ phân loại, FID và FD-MNIST | [`H5_do_chat_luong`](png/H5_do_chat_luong.png) | báo cáo, slide bảo vệ 17, slide của chị Tươi |
| 6. UML lớp của các mô hình | [`H6_uml_lop`](png/H6_uml_lop.png) | báo cáo, slide bảo vệ 38 (phụ lục), slide của em Nghĩa |
| 7. Luồng chạy từ kế hoạch tới bảng trong báo cáo | [`H7_luong_chay`](png/H7_luong_chay.png) | báo cáo, slide bảo vệ 39 (phụ lục), slide của em Nghĩa |

Mỗi bộ slide tự học có phụ lục cuối chứa các sơ đồ còn lại, nên ai cũng xem được đủ bảy hình.

## Sửa

- **Sửa nhanh một hình:** mở tệp `.drawio` bằng [draw.io](https://www.drawio.com/) (bản desktop hoặc web), sửa, lưu, rồi chạy `sh src/export_all.sh` để xuất lại `png/` và `pdf/`. Lưu ý: lần chạy `gen_pages.py` sau sẽ ghi đè sửa tay, nên sửa lâu dài thì sửa trong `gen_pages.py`.
- **Sửa bằng mã (khuyên dùng):**

```bash
cd docs/so-do/src
python3 model_info.py ../../..   # chỉ cần khi đổi kiến trúc trong src/ (cần torch)
python3 gen_pages.py             # ghi lại 7 tệp .drawio
sh export_all.sh                 # cần lệnh drawio (draw.io desktop): ra png/ (2x) và pdf/ (vector)
```

Sau đó dựng lại báo cáo, slide bảo vệ và slide tự học (lệnh ở README của `tai_lieu_nop/` và `tai_lieu_tu_hoc/`): cả ba đọc thẳng `pdf/` hoặc `png/` ở đây.

**Quy ước màu** (giống nhau ở mọi hình): xanh dương là tensor, dữ liệu; vàng là lớp có tham số; xanh lá là phép không tham số (ghép, làm phẳng, lấy mẫu); tím là đầu ra; xanh ngọc là hàm mất mát, ghi chú; xám là phần dùng chung. `src/lib.py` giữ bảng màu và cỡ chữ cho cả bộ.
