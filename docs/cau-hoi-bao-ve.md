# Câu hỏi tập bảo vệ

Đề bài hạ hệ số đóng góp nếu thành viên không trả lời được câu hỏi về phần mình. Mỗi người tập phần của mình, rồi tập chéo phần của người mình kiểm tra chéo (Anh Tân hỏi anh Long, em Nghĩa hỏi anh Tân, chị Tươi hỏi em Nghĩa, anh Long hỏi chị Tươi). Mọi số dưới đây lấy từ `results/tong_hop/tong_hop.md` (sinh từ `nhat_ky_thi_nghiem.csv`, trung bình ± độ lệch chuẩn trên 3 seed). Câu hỏi về từng dòng mã nằm ở `HUONG_DAN_DOC_MA.md`.

## Trần Hoàng Long: Autoencoder và VAE

| Câu hỏi | Trả lời ngắn |
|---|---|
| Hàm mất mát của VAE gồm gì? | BCE cộng trên 784 pixel (tái tạo) cộng KL giữa N(μ, σ²) và N(0, I). Tổng này bằng âm ELBO. |
| Reparameterization trick là gì, vì sao cần? | Viết z = μ + σ·ε với ε ~ N(0, I). Lấy mẫu trực tiếp là nút ngẫu nhiên, không lan truyền ngược được; tách ε ra thì ∂z/∂μ = 1, ∂z/∂σ = ε. |
| Vì sao KL có dạng đóng? | Hai phân phối đều Gaussian, nên KL = −½ Σ (1 + log σ² − μ² − σ²). |
| AE và VAE tái tạo thế nào khi z tăng? | AE giảm đều: 0,0405 (z = 2), 0,0143, 0,00317, 0,000928 (z = 128). VAE giảm tới z = 32 (0,00618) rồi đứng ở 0,00609 (z = 128). |
| Vì sao VAE dừng giảm từ z = 32? | KL giới hạn thông tin mã giữ lại (khoảng 26 nat mỗi ảnh ở cả z = 32 và 128). Ở z = 128 chỉ khoảng 31 chiều hoạt động, phần còn lại sập về prior. Đây là suy luận của nhóm, chưa kiểm bằng cách đổi trọng số KL. |
| Ở z = 2 AE có tốt hơn VAE không? | Không kết luận được: 0,0405 ± 0,0006 so với 0,0405 ± 0,0007, nằm trong nhiễu. Vì vậy mục tiêu M1 không đạt. |
| Nội suy của VAE có mượt hơn AE không? | Không kết luận được. Độ tin cậy trung bình 0,953 ± 0,003 (VAE) so với 0,948 ± 0,009 (AE) nằm trong nhiễu; độ tin cậy thấp nhất của VAE còn thấp hơn (0,631 so với 0,724). |
| AE sinh ảnh mới bằng cách nào? | AE không có prior, nên lấy z từ Gaussian khớp trung bình và hiệp phương sai của mã tập huấn luyện. |

## Đào Duy Tân: GAN

| Câu hỏi | Trả lời ngắn |
|---|---|
| Hàm mục tiêu của GAN là gì? | min_G max_D E[log D(x)] + E[log(1 − D(G(z)))]. Với G cố định, D tối ưu là p_data / (p_data + p_g), và trò chơi đạt tối ưu khi p_g = p_data. |
| Vì sao G dùng loss không bão hòa? | Lúc đầu D(G(z)) gần 0 nên log(1 − D(G(z))) có gradient rất nhỏ; cực tiểu −log D(G(z)) cho gradient lớn hơn. |
| Generator có kiến trúc gì? | Chính decoder của AE và VAE (Linear, hai ConvTranspose stride 2) cộng tanh, để ba họ chỉ khác hàm mục tiêu. G có 339 521 tham số, D có 138 817. |
| Bốn biến thể cho kết quả gì? | FID: baseline 12,2 ± 0,8; bỏ BatchNorm 25,7 ± 2,1 (gấp 2,1 lần); lr của D = 10⁻³ được 13,1 ± 0,9; nhãn thật 0,9 được 12,5 ± 1,2. Hai biến thể sau nằm trong nhiễu so với baseline. |
| Có lượt nào hỏng hay mode collapse không? | Không. Cả 12 lượt đều hoàn thành, và bộ phân loại thấy đủ 10 lớp ở mọi biến thể. |
| Khi D học nhanh thì loss thế nào? | Loss cuối của D thấp hơn (0,632 so với 0,833) và của G cao hơn (2,68 so với 1,66): D thắng thế nhưng FID vẫn gần baseline. |
| Vì sao GAN có FID thấp nhất? | AE và VAE học bằng BCE trên từng pixel nên cho ảnh trung bình, dễ mờ; D của GAN phân biệt được ảnh mờ với ảnh thật nên phạt chúng. Đây là giải thích, chưa kiểm riêng từng cơ chế. |

## Nguyễn Thu Tươi: đo chất lượng ảnh và phần mở rộng

| Câu hỏi | Trả lời ngắn |
|---|---|
| FID tính thế nào? | Khoảng cách Fréchet giữa hai Gaussian khớp trên đặc trưng 2048 chiều của Inception-v3: ‖μ₁ − μ₂‖² + Tr(Σ₁ + Σ₂ − 2(Σ₁Σ₂)^½). |
| FID trong bài có so với bài báo khác được không? | Không. Nhóm dùng Inception-v3 của torchvision, không phải bản TensorFlow; số chỉ so sánh giữa các mô hình trong bài. |
| Vì sao mọi mô hình dùng đúng 10 000 ảnh? | FID thiên lệch theo số mẫu (Chong và Forsyth 2020); cùng số mẫu và cùng nhiễu thì so sánh mới công bằng. |
| FD-MNIST khác FID ở đâu? | Cùng công thức, nhưng đặc trưng lấy từ bộ phân loại MNIST tự huấn luyện (độ chính xác test 0,9888). Đây là chỉ số riêng của nhóm, không gọi là FID. |
| Kết quả ba họ ở z = 32? | FID: GAN 12,2, VAE 38,2, AE 69,6. FD-MNIST xếp cùng thứ tự. |
| Fashion-MNIST cho thấy gì? | GAN vẫn thấp nhất (FID 22,6). Hai thước đo xếp AE và VAE ngược nhau: FID cho VAE tốt hơn (70,7 so với 86,6), FD cho AE tốt hơn (72,0 so với 124). Nhóm báo cáo cả hai. |
| Phát hiện bất thường cho kết quả gì? | AUROC trung bình 0,704 trên mười chữ số. Chữ số 1 chỉ 0,109, dưới mức ngẫu nhiên: chữ số lạ được tái tạo tốt hơn chữ số quen (Nalisnick 2019 mô tả hiện tượng tương tự). |
| CGAN và CVAE đạt bao nhiêu? | cond_acc: CGAN 0,9925, CVAE 0,9672. FID: CGAN 6,47, CVAE 29,4 (một seed theo kế hoạch). |

## Trương Tuấn Nghĩa: hạ tầng, tái lập, biên tập

| Câu hỏi | Trả lời ngắn |
|---|---|
| Làm sao bảo đảm tái lập? | Đặt seed cho random, numpy, torch, bật chế độ tất định, chia tập bằng SPLIT_SEED cố định. Cùng mã và seed trên tài khoản Kaggle khác cho cùng số: 7 lượt kiểm chứng và 36 dòng phần mở rộng trùng số; một FID lệch ở chữ số thứ 9. |
| Nhật ký ghi gì? | Mỗi lượt một dòng 26 cột: cấu hình, commit, GPU, phiên bản torch, thời gian, chỉ số, trạng thái. Lượt lỗi hay GAN hỏng cũng được ghi. Nhật ký hiện có 132 dòng, đủ 59/59 lượt kế hoạch. |
| Gộp nhật ký của nhiều người thế nào? | `tools/merge_logs.py`: chỉ thêm dòng, từ chối lượt ngoài kế hoạch hoặc sai số epoch, và không ghi gì nếu hai lần chạy cùng run_id cho số khác nhau. |
| Số trong báo cáo có gõ tay không? | Không. Bảng và hình sinh bằng `tools/make_tables.py` từ nhật ký; số trong lời văn cũng đọc từ cùng nguồn. |
| Chia tập dữ liệu thế nào? | MNIST: 60 000 ảnh gốc thành 55 000 huấn luyện và 5 000 kiểm định bằng hoán vị cố định; 10 000 ảnh test chỉ dùng để đo. |
| Bao nhiêu mục tiêu đạt? | 4 trên 5. M1 (AE tái tạo tốt hơn VAE ở mọi z) không đạt vì ở z = 2 hai mô hình bằng nhau trong nhiễu. |
| Nhóm dùng công cụ AI thế nào? | Claude Code hỗ trợ viết mã, chạy thí nghiệm, soạn báo cáo và slide; đã khai trong README và phụ lục báo cáo. Mỗi người phải giải thích được phần mã của mình. |

## Cả nhóm: siêu tham số (thầy hay hỏi)

Bảng đủ từng siêu tham số, lý do chọn và kế hoạch khảo sát ở `docs/sieu-tham-so.md`. Mỗi người thuộc ít nhất các câu dưới đây.

| Câu hỏi | Trả lời ngắn |
|---|---|
| Siêu tham số chọn thế nào, có chỉnh trên tập test không? | Đặt trước mọi lượt chạy theo bài gốc (VAE: Kingma và Welling; DCGAN: Radford et al.) và mặc định của Adam. Tập test chỉ để báo cáo; khảo sát E9 chọn theo tập kiểm định 5 000 ảnh. |
| Vì sao lr 10⁻³ cho VAE nhưng 2·10⁻⁴ và β₁ = 0,5 cho GAN? | VAE cực tiểu một hàm mất mát cố định nên dùng mặc định của Adam. Bài DCGAN báo lr 10⁻³ quá lớn và β₁ = 0,9 làm huấn luyện dao động. |
| Vì sao Adam mà không SGD? | Adam tự chuẩn hóa theo độ lớn gradient. Lần chạy thử cho thấy SGD lr 10⁻² phân kỳ ngay epoch đầu vì loss cộng trên 784 pixel; E9 thử SGD ở 10⁻³ và 10⁻⁴, AdamW, RMSprop. |
| 30 epoch đã đủ chưa? | VAE z = 32 chỉ giảm thêm 0,3% sai số kiểm định từ epoch 20 đến 30; AE z = 32 còn giảm 4,2%, nên E9 chạy thêm bản 60 epoch cho AE, VAE, GAN. |
| Batch 128 và β = 1 có phải tốt nhất? | Không khẳng định được; đó là giá trị chuẩn (batch của DCGAN, β = 1 cho đúng ELBO). E9 thử batch 64, 256 và β 0,5; 2; 4. |
| Vì sao không tìm lưới toàn bộ? | Ngân sách GPU: đổi từng tham số quanh cấu hình gốc, mỗi biến thể 3 seed, tổng 104 lượt. Hạn chế: không thấy tương tác giữa các tham số. |
