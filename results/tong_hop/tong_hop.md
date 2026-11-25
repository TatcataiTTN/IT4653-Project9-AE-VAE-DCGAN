# Bảng tổng hợp sinh tự động từ nhật ký

Nguồn: `nhat_ky_thi_nghiem.csv`; 24 dòng nhật ký, mã (git) c0576a8.

> **BẢN NHÁP: nhật ký chưa đủ kế hoạch** (E1 0/24, E4 12/12, E5 0/9, E6 0/2, E7 0/10, E8 0/2). Số liệu dưới đây chưa phải kết quả cuối của báo cáo.

Kernel đã chạy: nghiatruongtuan/btl-e4-a (12 dòng), trngtunngha/btl-e4-b (12 dòng)

## E3: FID và FD-MNIST của AE, VAE, GAN ở z=32 (10 000 ảnh sinh so với tập test)

| Mô hình | n seed | đạt | FID | FD-MNIST | số lớp có mặt (nhỏ nhất) | entropy nhãn (bit, tối đa 3,32) |
|---|---|---|---|---|---|---|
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

- `E3_fid.png`
- `E4_fid_bien_the.png`
- `E4_phan_bo_nhan.png`
- `E4_duong_loss.png`

