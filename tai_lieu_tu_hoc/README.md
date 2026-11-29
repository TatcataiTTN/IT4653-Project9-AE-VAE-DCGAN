# Slide tự học của từng người

Mỗi bộ đi từ trực giác tới công thức suy ra từng bước, có ví dụ tính tay, hình vẽ từ kết quả thật của nhóm (`results/`), đoạn mã liên kết tới đúng dòng trên GitHub và slide tự kiểm tra cuối mỗi phần, và bảy sơ đồ draw.io về mô hình và mã ([`docs/so-do/`](../docs/so-do/)): sơ đồ liên quan nằm ngay trong phần, phần còn lại ở phụ lục cuối bộ. Mục lục, trích dẫn và nút "Mục lục", "Tài liệu", "Sơ đồ" ở mọi slide đều bấm được. Liên kết GitHub chỉ mở được khi đã đăng nhập tài khoản được mời vào repo.

| Bộ | Người học chính | Nội dung | Trạng thái |
|---|---|---|---|
| [Tu_hoc_anh_Long_AE_VAE.pdf](Tu_hoc_anh_Long_AE_VAE.pdf) | Anh Long | AE, VAE, ELBO, KL dạng đóng, reparameterization, E1, E2, nội suy, phần E9 của anh Long | Xong (73 trang) |
| [Tu_hoc_anh_Tan_GAN.pdf](Tu_hoc_anh_Tan_GAN.pdf) | Anh Tân | GAN minimax, D tối ưu, JSD, loss không bão hòa, DCGAN, BatchNorm, E4, CGAN, phần E9 của anh Tân | Xong (72 trang) |
| [Tu_hoc_chi_Tuoi_Danh_gia.pdf](Tu_hoc_chi_Tuoi_Danh_gia.pdf) | Chị Tươi | Khoảng cách Fréchet, FID, FD-MNIST, AUROC, E5 đến E8, FID theo số ảnh | Xong (73 trang) |
| [Tu_hoc_em_Nghia_Ha_tang.pdf](Tu_hoc_em_Nghia_Ha_tang.pdf) | Em Nghĩa | Chia dữ liệu, tái lập, nhật ký, SGD, momentum, RMSprop, Adam, AdamW, lịch cosine, thiết kế E9 | Xong (72 trang) |

## Sửa và dựng lại

Nguồn LaTeX Beamer ở [`nguon/`](nguon/): mỗi người một thư mục (`long/`, `tan/`, `tuoi/`, `nghia/`) gồm `<ten>.tex`, `fig.py` (vẽ hình vào `hinh/` từ nhật ký và `results/`, ghi số vào `hinh/so_lieu.tex` hoặc `hinh/so.tex`) và `hinh/`. Phần dùng chung ở `nguon/chung/`: theme HUST (`beamerthemeHUST.sty`, `images/`), `preamble.tex` (màu, macro `\ma{tệp\#Lx-Ly}{chữ}` tạo link tới đúng dòng mã trên GitHub, `\tukiem`, nút Mục lục và Tài liệu ở mọi slide) và `tai_lieu.bib` (40 tài liệu), `so_do.tex` (khung chèn bảy sơ đồ từ `docs/so-do/pdf/`).

```bash
sh tai_lieu_tu_hoc/nguon/make.sh long     # hoặc tan, tuoi, nghia; ra nguon/long/long.pdf
```

`make.sh` chạy `fig.py` (python3 có numpy, matplotlib; đặt biến `PYTHON` nếu dùng python khác), rồi XeLaTeX, bibtex, XeLaTeX hai lần, và in lỗi nếu có. Cần TeX Live có XeLaTeX, gói pgfplots; font Times New Roman và Arial nếu máy có, không có thì tự dùng TeX Gyre có sẵn trong TeX Live. Sửa xong thì chép PDF ra thư mục này theo tên trong bảng trên.
