# Bảng tổng hợp sinh tự động từ nhật ký

Nguồn: `nhat_ky_thi_nghiem.csv`; 132 dòng nhật ký, mã (git) 82fef1f, c0576a8, f942450.

Khảo sát siêu tham số (ngoài kế hoạch chính, `docs/sieu-tham-so.md`): E9 0/104.

Kernel đã chạy: nghiatruongtuan/btl-e1 (36 dòng), nghiatruongtuan/btl-e4-a (12 dòng), nghiatruongtuan/btl-ext2 (36 dòng), trngtunngha/btl-e4-b (12 dòng), trngtunngha/btl-ext (36 dòng)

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

## E5: Fashion-MNIST (z=32)

| Mô hình | n seed | đạt | recon_mse | FID | FD-phân loại | số lớp có mặt (nhỏ nhất) | entropy nhãn (bit) |
|---|---|---|---|---|---|---|---|
| AE | 3 | 3/3 | 0.00672 ± 0.00004 | 86.6 ± 1.3 | 72.0 ± 2.7 | 10 | 3.28 ± 0.00 |
| VAE | 3 | 3/3 | 0.0108 ± 0.0001 | 70.7 ± 1.0 | 124 ± 1 | 10 | 3.17 ± 0.02 |
| DCGAN | 3 | 3/3 | — | 22.6 ± 0.6 | 11.1 ± 0.7 | 10 | 3.29 ± 0.00 |

Hai thước đo (FID và FD-phân loại) có thể xếp mô hình ngược nhau; báo cáo cả hai.

## E6: CelebA 64×64 (chỉ FID; không có nhãn lớp)

| Mô hình | n seed | đạt | recon_mse | FID |
|---|---|---|---|---|
| VAE | 1 | 1/1 | 0.00706 (n=1) | 119 (n=1) |
| DCGAN | 1 | 1/1 | — | 92.5 (n=1) |

BCE trên ảnh màu liên tục chỉ là hàm mất mát tái tạo gần đúng. Ảnh CelebA không được đưa vào repo (giấy phép).

## E7: phát hiện bất thường bằng sai số tái tạo, theo chữ số bị loại (AE z=32)

| Biến thể | n seed | đạt | AUROC |
|---|---|---|---|
| heldout_0 | 1 | 1/1 | 0.827 (n=1) |
| heldout_1 | 1 | 1/1 | 0.109 (n=1) |
| heldout_2 | 1 | 1/1 | 0.899 (n=1) |
| heldout_3 | 1 | 1/1 | 0.800 (n=1) |
| heldout_4 | 1 | 1/1 | 0.725 (n=1) |
| heldout_5 | 1 | 1/1 | 0.838 (n=1) |
| heldout_6 | 1 | 1/1 | 0.846 (n=1) |
| heldout_7 | 1 | 1/1 | 0.530 (n=1) |
| heldout_8 | 1 | 1/1 | 0.904 (n=1) |
| heldout_9 | 1 | 1/1 | 0.559 (n=1) |
| trung bình các chữ số |  | 10/10 | 0.704 ± 0.246 |

AUROC dưới 0,5 nghĩa là chữ số 'bất thường' được tái tạo TỐT hơn chữ số bình thường (đã gặp ở chữ số 1). Dòng cuối là trung bình và độ lệch chuẩn GIỮA CÁC CHỮ SỐ (không phải giữa các seed).

## E8: mô hình có điều kiện nhãn (z=32, nhãn cân bằng)

| Mô hình | n seed | đạt | recon_mse | FID | FD-MNIST | cond_acc |
|---|---|---|---|---|---|---|
| CVAE | 1 | 1/1 | 0.00636 (n=1) | 29.4 (n=1) | 57.7 (n=1) | 0.967 (n=1) |
| CGAN | 1 | 1/1 | — | 6.47 (n=1) | 6.16 (n=1) | 0.992 (n=1) |

cond_acc = tỉ lệ ảnh sinh theo nhãn y mà bộ phân loại gán đúng y; không bị chặn cứng bởi độ chính xác test của bộ phân loại: ảnh sinh có thể rõ nét, điển hình hơn ảnh test; chỉ số chỉ cho biết bộ phân loại đồng ý với nhãn, không bảo đảm ảnh đúng.

## Hình

- `E1_tai_tao_theo_z.png`
- `E3_fid.png`
- `E4_fid_bien_the.png`
- `E4_phan_bo_nhan.png`
- `E7_auroc.png`
- `E4_duong_loss.png`

