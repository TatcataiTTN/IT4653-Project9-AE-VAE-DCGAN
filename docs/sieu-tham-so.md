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
| Vì sao Adam mà không SGD? | Adam ít nhạy với tốc độ học vì tự chuẩn hóa theo độ lớn gradient; DCGAN cũng dùng Adam. Số đo E9 với VAE: SGD lr 10⁻² phân kỳ cả 3 seed ngay epoch đầu (loss cộng trên 784 pixel nên gradient lớn); SGD 10⁻³ cho FID 47,6, SGD 10⁻⁴ cho 66,2; AdamW (38,4) và RMSprop (38,0) ngang Adam (38,2). |
| Vì sao lr 10⁻³ cho VAE nhưng 2·10⁻⁴ cho GAN? | VAE cực tiểu một hàm mất mát cố định nên dùng mặc định của Adam. GAN là trò chơi hai người, bước lớn làm D và G dao động; DCGAN chọn 2·10⁻⁴ và β₁ = 0,5. E9 thử 10⁻⁴, 4·10⁻⁴ và TTUR (D 4·10⁻⁴, G 10⁻⁴). |
| Vì sao 30 epoch, đã hội tụ chưa? | Là ngân sách chung để so công bằng. VAE đã gần hội tụ (giảm 0,3% trong 10 epoch cuối ở z = 32); AE còn giảm khoảng 4%. E9 chạy 60 epoch: cả ba họ đều tốt lên (FID GAN 12,2 → 8,6, VAE 38,2 → 34,7; MSE của AE 0,00317 → 0,00306) nhưng thứ tự không đổi. |
| Batch 128 có ảnh hưởng không? | Có, chủ yếu qua số bước cập nhật. Batch 64 (gấp đôi số bước) cho GAN FID 10,5 và VAE 36,8; batch 256 (một nửa số bước) cho GAN 17,0 và VAE 39,7. |
| β = 1 có tốt nhất không? | Theo FID thì có trong các mức đã thử: β = 0,5 cho 40,2; β = 2 cho 41,7; β = 4 cho 51,5 và chỉ còn 14 chiều hoạt động. E10 quét rộng hơn (0,1 đến 4) và thấy FID có dạng chữ U theo β. |
| Chọn siêu tham số theo tập nào? | Cấu hình chính đặt trước theo bài gốc. E9 chọn theo tập kiểm định (−ELBO, MSE, FID so với 5 000 ảnh kiểm định), tập test chỉ để báo cáo. |
| Vì sao không tìm lưới toàn bộ? | 4 tham số × 3 mức × 3 seed đã là 243 lượt cho riêng VAE. Nhóm đổi từng tham số quanh cấu hình gốc (104 lượt cho cả E9). Cách này không thấy tương tác giữa các tham số; đó là hạn chế ghi rõ. Riêng cặp lr của G và D thì có lưới đủ 4 × 4 ở E15. |

## 4. Chiến lược khảo sát (E9)

- **Đổi từng tham số quanh cấu hình gốc** (one-factor-at-a-time), mỗi biến thể 3 seed, so với chính cấu hình gốc của E1 hoặc E4 trong cùng bảng.
- **Bộ tối ưu khác Adam:** AdamW (weight decay 10⁻²), SGD momentum 0,9 với ba mức lr 10⁻², 10⁻³, 10⁻⁴, RMSprop. Với GAN thử RMSprop cho cả G và D. Lần chạy thử trên GPU (28/11/2026) cho thấy SGD lr 10⁻² phân kỳ ngay epoch đầu: hàm mất mát cộng trên 784 pixel nên gradient lớn, Adam tự chuẩn hóa theo độ lớn gradient còn SGD thì không. Vì vậy SGD cần bước nhỏ hơn nhiều, và có thể cần cắt gradient (gradient clipping); lượt phân kỳ vẫn được ghi, không bị bỏ.
- **Tốc độ học:** gấp và chia 3 lần (VAE, AE), gấp và chia 2 lần (GAN), TTUR cho GAN (Heusel et al. 2017).
- **Lịch tốc độ học:** cosine giảm dần về 0 (VAE, GAN).
- **Độ dài huấn luyện:** 60 epoch cho AE, VAE, GAN.
- **β₁ của Adam cho GAN:** 0,9 (mặc định) và 0 (thường dùng ở GAN hiện đại).
- **Phát hiện bất thường theo chiều ẩn:** z = 8 và z = 128 cho cả 10 chữ số.
- **Số ảnh khi đo FID:** kế hoạch ban đầu đo 1 000 đến 20 000 ảnh bằng lệnh `fidn`. Thực tế phép đo này được làm trong E12 (đợt hai) trên 15 checkpoint, với 1 000, 2 000, 5 000 và 10 000 ảnh; kết quả ở mục 6.
- **Chọn và báo cáo:** bảng `results/tong_hop/` có cột "(chọn)" là chỉ số trên tập kiểm định; cấu hình nào tốt hơn gốc quá một độ lệch chuẩn mới được nói là tốt hơn.
- **Sau E9:** R1 đã được thử ở E11 (cứu được cấu hình bỏ mẹo DCGAN khỏi sụp). TTUR, β₁ = 0 và 0,9, độ rộng của D và chuẩn hóa phổ đã được thử ở E17. Lưới lr của G × lr của D là E15. Chưa làm: tìm ngẫu nhiên trong vùng tốt nhất và EMA trọng số của G.

## 5. Phân công E9: kế hoạch và thực tế

**Kế hoạch ban đầu (28/11/2026)** chia E9 theo người, mỗi người chạy trên tài khoản Kaggle của mình bằng `--nguoi <Tên>`:

| Người | Phần | Số lượt dự kiến |
|---|---|---|
| Trần Hoàng Long | VAE: tốc độ học, batch, β, AdamW, SGD (3 mức lr), RMSprop; AE: tốc độ học | 42 |
| Đào Duy Tân | GAN: tốc độ học, β₁, TTUR, batch, RMSprop, z = 100 | 27 |
| Trương Tuấn Nghĩa | 60 epoch và lịch cosine cho AE, VAE, GAN | 15 |
| Nguyễn Thu Tươi | Phát hiện bất thường với z = 8 và z = 128 (10 chữ số mỗi z) | 20 |

**Thực tế (17/12/2026):** cả 104 lượt E9 do Nghĩa chạy trên các tài khoản Kaggle của Nghĩa, cùng đợt với E16 đến E18. Nhật ký cho thấy các kernel `btl-d3-e9a`, `btl-d3-e9b`, `btl-d3-e9c` và `btl-d3-e16`. Phân công theo người ở bảng trên được giữ cho phần đọc kết quả, giải thích và trả lời câu hỏi khi bảo vệ, khớp với Phụ lục B của báo cáo. Phần huấn luyện lại 3 checkpoint và đo FID theo số ảnh không chạy riêng trong E9, vì E12 đã đo FID theo số ảnh trên 15 checkpoint.

Lệnh chạy lại một phần (thay `<W>` bằng đường dẫn trọng số Inception):
```bash
python -m src.runner train --experiment E9 --nguoi Long --inception-weights <W>
python -m src.runner eval --experiment E9 --nguoi Long --inception-weights <W>
```

## 6. Kết quả E9 và ý nghĩa

Số đọc từ `results/dot3/bang_dot3.md`, sinh bằng `python3 tools/ve_hinh_dot3.py` từ nhật ký. Mỗi biến thể có 3 seed; trong ngoặc vuông là khoảng tin cậy bootstrap 95%. Cấu hình được chọn theo tập kiểm định (cột "val"), còn tập test chỉ để báo cáo.

### VAE (z = 32), cấu hình gốc FID 38,2 [37,3; 39,2]
| Biến thể | −ELBO val | FID test | Chiều hoạt động | Nhận xét |
|---|---|---|---|---|
| 60 epoch | 96,8 | 34,7 | 29,7 | Tốt nhất trên tập kiểm định; tốn gấp đôi thời gian |
| batch 64 | 97,9 | 36,8 | 31,0 | Gấp đôi số bước mỗi epoch; khoảng tin cậy chồng với gốc |
| lr 3·10⁻³ | 98,6 | 37,2 | 28,0 | Ngang gốc |
| AdamW, RMSprop | 98,6 | 38,4; 38,0 | 31,7; 30,0 | Ngang Adam |
| batch 256 | 99,2 | 39,7 | 32,0 | Kém hơn nhẹ |
| lịch cosine | 99,0 | 40,7 | 32,0 | Kém hơn nhẹ |
| β = 0,5; 2; 4 | 103,4; 101,1; 112,2 | 40,2; 41,7; 51,5 | 32,0; 23,7; 14,0 | β lớn làm KL nhỏ đi, mất chiều hoạt động, ảnh kém |
| lr 3·10⁻⁴ | 100,6 | 43,0 | 32,0 | Học chậm trong 30 epoch |
| SGD lr 10⁻³; 10⁻⁴ | 102,8; 106,6 | 47,6; 66,2 | 32,0 | Kém rõ |
| SGD lr 10⁻² | — | — | — | 0/3 lượt: phân kỳ ngay epoch đầu |

### GAN (z = 32), cấu hình gốc FID 12,2 [11,3; 13,0]
| Biến thể | FID val | FID test | Nhận xét |
|---|---|---|---|
| 60 epoch | 9,7 | 8,6 | Tốt nhất; tốn gấp đôi thời gian |
| batch 64 | 11,7 | 10,5 | Tốt hơn gốc ở cùng số epoch, nhờ gấp đôi số bước |
| lr 4·10⁻⁴ | 12,5 | 11,3 | Khoảng tin cậy chồng với gốc |
| RMSprop; β₁ = 0 | 13,7; 13,9 | 12,5; 12,7 | Ngang gốc |
| lịch cosine | 15,1 | 13,8 | Kém hơn nhẹ |
| z = 100 | 15,4 | 14,0 | Kém hơn nhẹ |
| TTUR (G 10⁻⁴, D 4·10⁻⁴) | 17,0 | 15,8 | Kém hơn; E17 lặp lại cho cùng số |
| lr 10⁻⁴ | 17,5 | 16,0 | Học chậm |
| batch 256 | 18,1 | 17,0 | Một nửa số bước |
| β₁ = 0,9 | 22,9 | 21,3 | Kém nhất, đúng như bài DCGAN cảnh báo |

### AE (z = 32), cấu hình gốc MSE test 0,00317
Chạy 60 epoch giảm MSE xuống 0,00306 (khoảng 3,5%), khớp nhận xét ở mục 2 rằng AE chưa hội tụ hẳn sau 30 epoch. Đổi lr lên 3·10⁻³ hay xuống 3·10⁻⁴ đều làm MSE tăng (0,00337 và 0,00341).

### Phát hiện bất thường theo chiều ẩn (AE, 1 seed)
AUROC trung bình giảm khi z tăng: 0,872 (z = 8), 0,704 (z = 32, E7), 0,599 (z = 128). Chữ số 1 luôn thấp nhất (0,326; 0,109; 0,080). AE càng nhiều chiều thì càng tái tạo tốt cả chữ số chưa thấy, nên sai số tái tạo càng kém phân biệt. Chữ số 1 nét đơn giản, dễ tái tạo, nên luôn bị coi là "bình thường".

### FID theo số ảnh sinh (đo ở E12, 5 seed, epoch 30)
| Số ảnh | AE | VAE | GAN |
|---|---|---|---|
| 1 000 | 78,3 | 44,9 | 19,0 |
| 2 000 | 74,3 | 41,5 | 15,2 |
| 5 000 | 71,6 | 39,3 | 13,0 |
| 10 000 | 70,6 | 38,5 | 12,5 |

FID bị lệch lên khi dùng ít ảnh (Chong và Forsyth 2020), nhưng thứ tự ba họ giữ nguyên ở mọi mức. Từ 5 000 lên 10 000 ảnh, FID chỉ còn đổi khoảng 1 đơn vị, nên dùng 10 000 ảnh cho mọi mô hình là đủ cho so sánh trong bài.

### Ý nghĩa
1. **Chọn lại siêu tham số không đổi thứ tự ba họ.** Cấu hình tốt nhất trên tập kiểm định cho FID test GAN 8,6, VAE 34,7, AE 70,2. Kết luận chính của báo cáo vì vậy không phải hệ quả của việc chỉnh một họ kỹ hơn họ khác.
2. **Phần lớn cải thiện đến từ số bước cập nhật.** 60 epoch giúp rõ ở cả ba họ. Batch 64 (gấp đôi số bước mỗi epoch) giúp rõ ở GAN; với VAE chỉ nhỉnh hơn, khoảng tin cậy còn chồng với gốc. Ngược lại, batch 256 (một nửa số bước) và lr nhỏ làm kết quả kém đi. Đây là nhận xét từ số đo, chưa có thí nghiệm riêng tách số bước khỏi cỡ batch.
3. **Cấu hình theo bài gốc là điểm đặt an toàn.** Adam với β₁ = 0,5 và lr 2·10⁻⁴ cho GAN, Adam mặc định cho VAE, đều nằm trong nhóm tốt; các thay đổi "phổ biến" như TTUR, lịch cosine hay z = 100 không giúp trên MNIST.
4. **Hàm tái tạo quan trọng hơn mọi siêu tham số ở bảng trên.** Thay đổi tốt nhất của E9 cho VAE chỉ giảm FID từ 38,2 xuống 34,7, trong khi E18 đổi BCE sang L1 cho 22,4.
5. **Hạn chế.** Mỗi lần chỉ đổi một tham số nên không thấy tương tác giữa các tham số. Phần bất thường chỉ có 1 seed.
