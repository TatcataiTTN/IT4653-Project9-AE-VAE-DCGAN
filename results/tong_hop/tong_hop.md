# Bảng tổng hợp sinh tự động từ nhật ký

Nguồn: `nhat_ky_thi_nghiem.csv`; 60 dòng nhật ký, mã (git) c0576a8.

> **BẢN NHÁP: nhật ký chưa đủ kế hoạch** (E1 24/24, E4 12/12, E5 0/9, E6 0/2, E7 0/10, E8 0/2). Số liệu dưới đây chưa phải kết quả cuối của báo cáo.

Kernel đã chạy: nghiatruongtuan/btl-e1 (36 dòng), nghiatruongtuan/btl-e4-a (12 dòng), trngtunngha/btl-e4-b (12 dòng)

## E1: sai số tái tạo theo chiều ẩn z (tập test)

| Mô hình | z | n seed | đạt | recon_mse (MSE/pixel) | BCE/ảnh | KL/ảnh (VAE) | chiều hoạt động |
|---|---|---|---|---|---|---|---|
| AE | 2 | 3 | 3/3 | 0.0405 ± 0.0006 | 143 ± 2 | — | 2.00 ± 0.00 |
| AE | 8 | 3 | 3/3 | 0.0143 ± 0.0003 | 82.8 ± 0.6 | — | 8.00 ± 0.00 |
| AE | 32 | 3 | 3/3 | 0.00317 ± 0.00000 | 54.7 ± 0.0 | — | 32.0 ± 0.0 |
| AE | 128 | 3 | 3/3 | 0.000928 ± 0.000051 | 48.6 ± 0.1 | — | 128 ± 0 |
| VAE | 2 | 3 | 3/3 | 0.0405 ± 0.0007 | 144 ± 1 | 6.26 ± 0.36 | 2.00 ± 0.00 |
| VAE | 8 | 3 | 3/3 | 0.0146 ± 0.0001 | 87.4 ± 0.3 | 17.3 ± 0.2 | 8.00 ± 0.00 |
| VAE | 32 | 3 | 3/3 | 0.00618 ± 0.00010 | 71.8 ± 1.0 | 26.4 ± 0.8 | 31.7 ± 0.6 |
| VAE | 128 | 3 | 3/3 | 0.00609 ± 0.00008 | 72.7 ± 0.4 | 26.2 ± 0.5 | 30.7 ± 0.6 |

recon_mse đo khi giải mã từ z = mu nên so sánh được giữa AE và VAE. Chiều hoạt động: số chiều có Var_x[mu_j] > 0,01.

## E2: độ tin cậy của bộ phân loại dọc đường nội suy (z=32)

| Mô hình | n seed | đạt | độ tin cậy trung bình | độ tin cậy thấp nhất | step_cv (độ đều của bước) |
|---|---|---|---|---|---|
| AE | 3 | 3/3 | 0.948 ± 0.009 | 0.724 ± 0.064 | 0.170 ± 0.006 |
| VAE | 3 | 3/3 | 0.953 ± 0.003 | 0.631 ± 0.024 | 0.315 ± 0.018 |

Độ tin cậy cao và đều dọc đường nội suy nghĩa là ảnh trung gian vẫn giống một chữ số. step_cv nhỏ nghĩa là các bước đều nhau.

## E3: FID và FD-MNIST của AE, VAE, GAN ở z=32 (10 000 ảnh sinh so với tập test)

| Mô hình | n seed | đạt | FID | FD-MNIST | số lớp có mặt (nhỏ nhất) | entropy nhãn (bit, tối đa 3,32) |
|---|---|---|---|---|---|---|
| AE | 3 | 3/3 | 69.6 ± 1.0 | 182 ± 2 | 10 | 3.17 ± 0.01 |
| VAE | 3 | 3/3 | 38.2 ± 1.0 | 148 ± 5 | 10 | 3.28 ± 0.01 |
| DCGAN | 3 | 3/3 | 12.2 ± 0.8 | 33.0 ± 1.1 | 10 | 3.30 ± 0.00 |

FID dùng Inception-v3 của torchvision, không phải bản TensorFlow của FID gốc: chỉ so sánh tương đối trong bài. FD-MNIST là chỉ số riêng của nhóm (cùng công thức, đặc trưng của bộ phân loại MNIST tự huấn luyện). Nhỏ hơn là tốt hơn.

## E4: bốn biến thể DCGAN (z=32)

| Biến thể | n seed | đạt | FID | FD-MNIST | số lớp có mặt (nhỏ nhất) | entropy nhãn (bit) | loss D cuối | loss G cuối |
|---|---|---|---|---|---|---|---|---|
| baseline | 3 | 3/3 | 12.2 ± 0.8 | 33.0 ± 1.1 | 10 | 3.30 ± 0.00 | 0.833 ± 0.006 | 1.66 ± 0.02 |
| no_bn | 3 | 3/3 | 25.7 ± 2.1 | 64.1 ± 1.7 | 10 | 3.28 ± 0.00 | 0.949 ± 0.018 | 1.29 ± 0.03 |
| lr_d_1e-3 | 3 | 3/3 | 13.1 ± 0.9 | 31.1 ± 2.4 | 10 | 3.30 ± 0.00 | 0.632 ± 0.015 | 2.68 ± 0.06 |
| label_smooth_0.9 | 3 | 3/3 | 12.5 ± 1.2 | 34.5 ± 1.9 | 10 | 3.30 ± 0.00 | 0.953 ± 0.041 | 1.71 ± 0.06 |

Cột 'đạt' = số lượt hoàn thành trên tổng số lượt chạy của biến thể; lượt GAN hỏng (diverged) được đếm ở đây, không bị loại lặng lẽ. Ngưỡng 'GAN hỏng' do nhóm chốt; bảng chỉ ghi số đo.

## Hình

- `E1_tai_tao_theo_z.png`
- `E3_fid.png`
- `E4_fid_bien_the.png`
- `E4_phan_bo_nhan.png`
- `E4_duong_loss.png`

