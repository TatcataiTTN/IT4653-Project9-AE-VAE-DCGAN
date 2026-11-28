# Siêu tham số: giá trị, lý do chọn, cách khảo sát và phân công

Tài liệu này để trả lời câu hỏi kiểu "siêu tham số này là gì, nhóm đặt bao nhiêu, vì sao". Mọi giá trị dưới đây đọc từ mã (cột "Ở đâu"); số liệu dẫn chứng đọc từ `nhat_ky_thi_nghiem.csv` và `results/*/history.json`. Bài báo dẫn chứng đều nằm trong danh mục tài liệu của báo cáo.

## 1. Nhóm chọn siêu tham số theo nguyên tắc nào

1. **Đặt trước, không chỉnh trên tập test.** Cấu hình chính lấy từ bài gốc (VAE: Kingma và Welling 2014; DCGAN: Radford et al. 2016) và giá trị mặc định phổ biến, chốt trong kế hoạch ngày 22/11/2026 trước mọi lượt chạy. Tập test chỉ dùng để báo cáo.
2. **Một cấu hình chung cho cả ba họ.** AE, VAE và bộ sinh của GAN dùng chung decoder, batch, số epoch, cách chia dữ liệu. Khác biệt đo được vì thế đến từ hàm mục tiêu, không đến từ việc họ này được chỉnh kỹ hơn họ kia.
3. **Ba seed cho mọi cấu hình**, báo cáo trung bình ± độ lệch chuẩn. Kết quả GAN dao động theo seed (Lucic et al. 2018), nên chênh lệch nhỏ hơn độ lệch chuẩn thì không kết luận.
4. **Khảo sát độ nhạy riêng (thí nghiệm E9)**, chọn cấu hình theo **tập kiểm định** (5 000 ảnh), để trả lời "nếu đổi tham số thì kết quả có đổi không". E9 không dùng để sửa ngược cấu hình chính.

## 2. Bảng siêu tham số

### Dữ liệu và chia tập
| Tham số | Giá trị | Ở đâu | Vì sao |
|---|---|---|---|
| Chia train / val / test | 55 000 / 5 000 / 10 000 (MNIST, Fashion-MNIST) | `src/data.py` (`N_VAL`) | Giữ nguyên 10 000 ảnh test gốc; tách 5 000 ảnh từ tập huấn luyện làm tập kiểm định để theo dõi và chọn cấu hình mà không chạm tập test |
| `SPLIT_SEED` | 12345 | `src/data.py` | Hoán vị chia tập cố định, không phụ thuộc seed của lượt chạy, nên mọi mô hình ở mọi seed thấy đúng cùng dữ liệu |
| Chuẩn hóa ảnh | [0, 1] cho AE, VAE; [−1, 1] cho GAN | `data.py`, `gan/train.py` (`x*2-1`) | [0, 1] khớp BCE và sigmoid; [−1, 1] khớp tanh ở đầu ra của bộ sinh, như DCGAN |
| Tăng cường dữ liệu | không | | Mục tiêu là so hàm mục tiêu, không phải tối đa chất lượng; tăng cường làm sai phân phối mà mô hình sinh phải học |
| CelebA | 30 000 ảnh đầu, cắt giữa 140 × 140, thu về 64 × 64; 19 000 / 1 000 / 10 000 | `data.py` | Vừa thời gian GPU miễn phí; cắt 140 giữ khuôn mặt của ảnh đã căn chỉnh 178 × 218 |

### Kiến trúc
| Tham số | Giá trị | Ở đâu | Vì sao |
|---|---|---|---|
| Chiều ẩn z | 2, 8, 32, 128 (E1); 32 cho so sánh ba họ; 100 (GAN CelebA), 128 (VAE CelebA) | kế hoạch `ke_hoach_lan_chay.csv` | Đề bài yêu cầu 2, 8, 32, 128; z = 2 để vẽ bản đồ ẩn; 32 là mức tái tạo tốt mà vẫn sinh được ảnh; 100 theo bài DCGAN |
| Tích chập | kernel 4, stride 2, padding 1 | `ae_vae/models.py` | Mỗi lớp giảm đúng một nửa kích thước, 28 → 14 → 7, theo công thức (H + 2p − k)/s + 1 (Dumoulin và Visin 2016); DCGAN thay pooling bằng tích chập stride |
| Số kênh | encoder 32 → 64; decoder 128 → 64; bộ phân biệt 64 → 128 | `ARCHS` trong `models.py` | Mô hình nhỏ (AE 473 281 tham số, bộ sinh 339 521) chạy 30 epoch trong khoảng 100 đến 230 giây trên T4 |
| Hàm kích hoạt | ReLU (encoder, decoder); LeakyReLU 0,2 (bộ phân biệt) | `models.py`, `gan/models.py` | Theo DCGAN; LeakyReLU giữ gradient khác 0 khi đầu vào âm (Maas et al. 2013) |
| BatchNorm | có ở decoder và bộ phân biệt (trừ lớp đầu) | `models.py` | Theo DCGAN (Ioffe và Szegedy 2015); E4 đo tác dụng bằng biến thể bỏ BatchNorm |
| Khởi tạo trọng số GAN | N(0; 0,02), BatchNorm N(1; 0,02) | `gan/models.py::init_weights` | Theo đúng DCGAN |

### Huấn luyện AE và VAE
| Tham số | Giá trị | Ở đâu | Vì sao |
|---|---|---|---|
| Bộ tối ưu | Adam, β₁ = 0,9, β₂ = 0,999 | `src/hparams.py::make_optimizer` | Mặc định của Adam (Kingma và Ba 2015); ít nhạy với tốc độ học hơn SGD nên hợp khi không có ngân sách tinh chỉnh |
| Tốc độ học | 10⁻³ | `runner.py` | Mặc định của Adam; đường học kiểm định giảm đều, không dao động |
| Batch | 128 | `runner.py` (`--batch-size`) | Cỡ thường dùng với MNIST và DCGAN; 429 bước mỗi epoch; batch cố định (bỏ batch cuối) để BatchNorm ổn định |
| Số epoch | 30 | kế hoạch | Ngân sách chung cho ba họ. Bằng chứng: VAE z = 32 chỉ giảm thêm 0,3% sai số kiểm định từ epoch 20 đến 30 (0,00628 → 0,00626, trung bình 3 seed), tức đã gần hội tụ; AE z = 32 còn giảm 4,2% (0,00339 → 0,00325) nên **AE chưa hội tụ hẳn**, E9 kiểm bằng 60 epoch |
| Hàm mất mát tái tạo | BCE cộng trên 784 pixel, trung bình theo batch | `ae_vae/train.py` | Ứng với mô hình Bernoulli từng pixel; cộng (không lấy trung bình) theo pixel để tỉ lệ giữa BCE và KL đúng như ELBO |
| β (trọng số KL) | 1 | `train_ae_vae(beta=1.0)` | VAE chuẩn, −loss chính là ELBO; β khác 1 là β-VAE (Higgins et al. 2017), khảo sát ở E9 |
| Weight decay, lịch tốc độ học | không | | Giữ cấu hình tối giản như bài gốc; E9 khảo sát AdamW và lịch cosine |

### Huấn luyện GAN
| Tham số | Giá trị | Ở đâu | Vì sao |
|---|---|---|---|
| Bộ tối ưu | Adam, β₁ = 0,5, β₂ = 0,999 | `gan/train.py` | DCGAN báo β₁ = 0,9 làm huấn luyện dao động và không ổn định, nên giảm xuống 0,5 |
| Tốc độ học G và D | 2 · 10⁻⁴ cả hai | `gan/train.py` | DCGAN báo 10⁻³ quá lớn |
| Số bước D mỗi bước G | 1 | `gan/train.py` | Thuật toán 1 của Goodfellow et al. 2014 với k = 1, như DCGAN |
| Hàm mất mát của G | không bão hòa: −log D(G(z)) | `gan/train.py` | Lúc đầu D thắng dễ, log(1 − D(G(z))) gần như không có gradient (Goodfellow 2014) |
| Nhãn thật | 1 (biến thể E4: 0,9) | `variant_config` | Làm mượt một phía (Salimans et al. 2016) là một biến thể của E4 |
| Biến thể E4 | bỏ BatchNorm; lr của D = 10⁻³; nhãn thật 0,9 | `VARIANTS` | Mỗi biến thể đổi đúng một thứ so với baseline |

### Đánh giá
| Tham số | Giá trị | Ở đâu | Vì sao |
|---|---|---|---|
| Số ảnh sinh khi đo FID | 10 000 | `src/eval/metrics.py` (`N_EVAL`) | FID thiên lệch theo số mẫu (Chong và Forsyth 2020), nên mọi mô hình dùng cùng số; E9 đo độ lệch theo số mẫu |
| Ảnh thật để so | 10 000 ảnh test | `runner.py` | FID cần ảnh thật không dùng để huấn luyện |
| Seed lấy mẫu khi đo, khi vẽ lưới | 777, 2024 | `metrics.py`, `train.py` | Cùng nhiễu cho mọi mô hình |
| Bộ trích đặc trưng FID | Inception-v3 của torchvision, 2048 chiều | `src/eval/fid.py` | Không có bản TensorFlow gốc khi chạy offline; vì vậy chỉ so sánh trong bài |
| Bộ phân loại (FD-MNIST, đếm lớp) | CNN 2 lớp tích chập, 5 epoch, Adam 10⁻³; đặc trưng 128 chiều | `src/eval/classifier.py` | Độ chính xác test 0,9888 (MNIST); đủ để đếm lớp và đo FD; không cần lớn hơn |
| Ngưỡng "lớp có mặt" | 1% số ảnh sinh | `PRESENT_SHARE` | Mười lớp đều thì mỗi lớp 10%; dưới 1% coi như mô hình gần như không sinh lớp đó |
| Ngưỡng chiều hoạt động | phương sai của μⱼ theo x lớn hơn 0,01 | `train.py` | Theo Burda et al. 2016 |
| Nội suy | 8 cặp ảnh khác lớp, 10 bước | `latent.py` | Đề bài yêu cầu ít nhất 5 cặp; cùng cặp cho AE và VAE |

## 3. Câu thầy hay hỏi và cách trả lời
| Câu hỏi | Trả lời ngắn |
|---|---|
| Vì sao Adam mà không SGD? | Adam ít nhạy với tốc độ học vì tự chuẩn hóa theo độ lớn gradient; DCGAN cũng dùng Adam. Bằng chứng: SGD momentum 0,9 với lr 10⁻² phân kỳ ngay epoch đầu ở lần chạy thử, vì loss cộng trên 784 pixel. E9 thử SGD ở 10⁻³, 10⁻⁴, AdamW và RMSprop để có số đo. |
| Vì sao lr 10⁻³ cho VAE nhưng 2·10⁻⁴ cho GAN? | VAE cực tiểu một hàm mất mát cố định nên dùng mặc định của Adam. GAN là trò chơi hai người, bước lớn làm D và G dao động; DCGAN chọn 2·10⁻⁴ và β₁ = 0,5. E9 thử 10⁻⁴, 4·10⁻⁴ và TTUR (D 4·10⁻⁴, G 10⁻⁴). |
| Vì sao 30 epoch, đã hội tụ chưa? | Là ngân sách chung để so công bằng. VAE đã gần hội tụ (giảm 0,3% trong 10 epoch cuối ở z = 32); AE còn giảm khoảng 4%, nên E9 chạy thêm bản 60 epoch. |
| Batch 128 có ảnh hưởng không? | Có thể; E9 thử 64 và 256 với cùng tốc độ học. |
| β = 1 có tốt nhất không? | β = 1 cho đúng ELBO. β lớn hơn ép mã gọn hơn nhưng tái tạo kém hơn (Higgins et al. 2017); E9 thử 0,5; 2; 4. |
| Chọn siêu tham số theo tập nào? | Cấu hình chính đặt trước theo bài gốc. E9 chọn theo tập kiểm định (−ELBO, MSE, FID so với 5 000 ảnh kiểm định), tập test chỉ để báo cáo. |
| Vì sao không tìm lưới toàn bộ? | 4 tham số × 3 mức × 3 seed đã là 243 lượt cho riêng VAE. Nhóm đổi từng tham số quanh cấu hình gốc (104 lượt cho cả E9). Cách này không thấy tương tác giữa các tham số; đó là hạn chế ghi rõ. |

## 4. Chiến lược khảo sát (E9)

- **Đổi từng tham số quanh cấu hình gốc** (one-factor-at-a-time), mỗi biến thể 3 seed, so với chính cấu hình gốc của E1 hoặc E4 trong cùng bảng.
- **Bộ tối ưu khác Adam:** AdamW (weight decay 10⁻²), SGD momentum 0,9 với ba mức lr 10⁻², 10⁻³, 10⁻⁴, RMSprop. Với GAN thử RMSprop cho cả G và D. Lần chạy thử trên GPU (28/11/2026) cho thấy SGD lr 10⁻² phân kỳ ngay epoch đầu: hàm mất mát cộng trên 784 pixel nên gradient lớn, Adam tự chuẩn hóa theo độ lớn gradient còn SGD thì không. Vì vậy SGD cần bước nhỏ hơn nhiều, và có thể cần cắt gradient (gradient clipping); lượt phân kỳ vẫn được ghi, không bị bỏ.
- **Tốc độ học:** gấp và chia 3 lần (VAE, AE), gấp và chia 2 lần (GAN), TTUR cho GAN (Heusel et al. 2017).
- **Lịch tốc độ học:** cosine giảm dần về 0 (VAE, GAN).
- **Độ dài huấn luyện:** 60 epoch cho AE, VAE, GAN.
- **β₁ của Adam cho GAN:** 0,9 (mặc định) và 0 (thường dùng ở GAN hiện đại).
- **Phát hiện bất thường theo chiều ẩn:** z = 8 và z = 128 cho cả 10 chữ số.
- **Số ảnh khi đo FID:** 1 000, 2 000, 5 000, 10 000, 20 000 trên cùng checkpoint.
- **Chọn và báo cáo:** bảng `results/tong_hop/` có cột "(chọn)" là chỉ số trên tập kiểm định; cấu hình nào tốt hơn gốc quá một độ lệch chuẩn mới được nói là tốt hơn.
- **Hướng sau E9 (chưa làm):** tìm ngẫu nhiên trong vùng tốt nhất; R1 (biến thể `r1_gp` đã có trong mã); EMA trọng số của G.

## 5. Phân công chạy E9 (mỗi người trên tài khoản Kaggle của mình)

| Người | Phần | Số lượt | Thời gian GPU ước tính |
|---|---|---|---|
| Trần Hoàng Long | VAE: tốc độ học, batch, β, AdamW, SGD (3 mức lr), RMSprop; AE: tốc độ học | 42 huấn luyện + đo | khoảng 1 giờ 50 phút, chia 2 kernel |
| Đào Duy Tân | GAN: tốc độ học, β₁, TTUR, batch, RMSprop, z = 100 | 27 huấn luyện + 27 đo | khoảng 2 giờ 10 phút, chia 2 kernel |
| Trương Tuấn Nghĩa | 60 epoch và lịch cosine cho AE, VAE, GAN; gộp nhật ký, sinh bảng | 15 huấn luyện + 15 đo | khoảng 1 giờ 20 phút |
| Nguyễn Thu Tươi | Bất thường với z = 8 và 128; FID theo số ảnh sinh | 20 huấn luyện + 3 huấn luyện lại + 15 lần đo | khoảng 1 giờ |

Ước tính dựa trên thời gian đo thật: AE, VAE khoảng 100 giây mỗi lượt; GAN khoảng 224 giây; một lần đo khoảng 57 giây (GPU T4). Batch 64 chạy lâu hơn, bản 60 epoch lâu gấp đôi.

**Lệnh** (thay `<tk>` bằng tên tài khoản Kaggle của mình, `<tk>/btl-eval-weights` là dataset trọng số Inception đã chia sẻ):
```bash
W=/kaggle/input/btl-eval-weights/inception_v3_google-0cc3c7bd.pth
# Long, kernel 1 (seed 0, 1) và kernel 2 (seed 2): đổi --seeds và --slug
python3 -m tools.make_kaggle_kernel --account <tk> --slug btl-e9-long-a --out kernels/btl-e9-long-a --dataset-source <tk>/btl-eval-weights \
  --cmd "train --experiment E9 --nguoi Long --seeds 0,1 --kernel <tk>/btl-e9-long-a" \
  --cmd "eval --experiment E9 --nguoi Long --seeds 0,1 --kernel <tk>/btl-e9-long-a --inception-weights $W"
# Tân: giống trên với --nguoi Tân;  Nghĩa: --nguoi Nghĩa (một kernel)
# Tươi: bất thường theo chiều ẩn, rồi huấn luyện lại 3 checkpoint và đo FID theo số ảnh
python3 -m tools.make_kaggle_kernel --account <tk> --slug btl-e9-tuoi --out kernels/btl-e9-tuoi --dataset-source <tk>/btl-eval-weights \
  --cmd "train --experiment E9 --nguoi Tươi --kernel <tk>/btl-e9-tuoi" \
  --cmd "train --ids E1-AE-z32-s0,E1-VAE-z32-s0,E4-DCGAN-z32-baseline-s0 --force --kernel <tk>/btl-e9-tuoi" \
  --cmd "fidn --ids E1-AE-z32-s0,E1-VAE-z32-s0,E4-DCGAN-z32-baseline-s0 --kernel <tk>/btl-e9-tuoi --inception-weights $W"
kaggle kernels push -p kernels/<slug>
```
Lượt huấn luyện lại của chị Tươi trùng cấu hình với E1, E4 nên phải cho đúng số cũ; `merge_logs` ghi chúng là "chạy lại xác nhận", tức thêm một bằng chứng tái lập trên tài khoản khác.

Xong thì mỗi người tải `nhat_ky_thi_nghiem.csv` của kernel về `logs/<ten>.csv` và mở PR. Em Nghĩa chạy `python -m tools.merge_logs logs/*.csv --write` rồi `python -m tools.make_tables`, bảng E9 xuất hiện trong `results/tong_hop/`.
