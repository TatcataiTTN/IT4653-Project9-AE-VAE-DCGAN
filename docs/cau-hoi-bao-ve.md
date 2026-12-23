# Câu hỏi tập bảo vệ

Đề bài hạ hệ số đóng góp nếu thành viên không trả lời được câu hỏi về phần mình. Mỗi người tập phần của mình, rồi tập chéo phần của người mình kiểm tra chéo (Anh Tân hỏi anh Long, em Nghĩa hỏi anh Tân, chị Tươi hỏi em Nghĩa, anh Long hỏi chị Tươi). Mọi số dưới đây lấy từ `results/tong_hop/tong_hop.md` (E1 đến E8, trung bình ± độ lệch chuẩn trên 3 seed), `results/dot2/bang_dot2.md` (E10 đến E15) và `results/dot3/bang_dot3.md` (E16 đến E18, E9); cả ba sinh từ `nhat_ky_thi_nghiem.csv`. Trong ngoặc vuông là khoảng tin cậy bootstrap 95% theo seed. Câu hỏi về từng dòng mã nằm ở `HUONG_DAN_DOC_MA.md`.

## Trần Hoàng Long: Autoencoder và VAE

| Câu hỏi | Trả lời ngắn |
|---|---|
| Hàm mất mát của VAE gồm gì? | BCE cộng trên 784 pixel (tái tạo) cộng KL giữa N(μ, σ²) và N(0, I). Tổng này bằng âm ELBO. |
| Reparameterization trick là gì, vì sao cần? | Viết z = μ + σ·ε với ε ~ N(0, I). Lấy mẫu trực tiếp là nút ngẫu nhiên, không lan truyền ngược được; tách ε ra thì ∂z/∂μ = 1, ∂z/∂σ = ε. |
| Vì sao KL có dạng đóng? | Hai phân phối đều Gaussian, nên KL = −½ Σ (1 + log σ² − μ² − σ²). |
| AE và VAE tái tạo thế nào khi z tăng? | AE giảm đều: 0,0405 (z = 2), 0,0143, 0,00317, 0,000928 (z = 128). VAE giảm tới z = 32 (0,00618) rồi đứng ở 0,00609 (z = 128). |
| Vì sao VAE dừng giảm từ z = 32? | KL giới hạn thông tin mã giữ lại (khoảng 26 nat mỗi ảnh ở cả z = 32 và 128). Ở z = 128 chỉ khoảng 31 chiều hoạt động, phần còn lại sập về prior. E10 kiểm lại bằng cách đổi trọng số β: số chiều hoạt động đi theo β chứ không theo z (β = 1: 31,4 chiều ở z = 32 và 30,7 ở z = 128; β = 4: 13,8 và 14,3). |
| Ở z = 2 AE có tốt hơn VAE không? | Không kết luận được: 0,0405 ± 0,0006 so với 0,0405 ± 0,0007, nằm trong nhiễu. Vì vậy mục tiêu M1 không đạt. |
| Nội suy của VAE có mượt hơn AE không? | Vẫn không nói chung được. E2 (8 cặp, 3 seed): độ tin cậy trung bình 0,953 ± 0,003 (VAE) so với 0,948 ± 0,009 (AE), nằm trong nhiễu. E16 (100 cặp, 5 seed): VAE hơn AE 0,012 [0,003; 0,018] ở độ tin cậy thấp nhất khi nội suy tuyến tính, nhưng bước đi kém đều hơn (step_cv 0,231 so với 0,132). |
| AE sinh ảnh mới bằng cách nào? | AE không có prior, nên lấy z từ Gaussian khớp trung bình và hiệp phương sai của mã tập huấn luyện. |

## Đào Duy Tân: GAN

| Câu hỏi | Trả lời ngắn |
|---|---|
| Hàm mục tiêu của GAN là gì? | min_G max_D E[log D(x)] + E[log(1 − D(G(z)))]. Với G cố định, D tối ưu là p_data / (p_data + p_g), và trò chơi đạt tối ưu khi p_g = p_data. |
| Vì sao G dùng loss không bão hòa? | Viết D = σ(a) với a là logit của D. Đạo hàm của log(1 − σ(a)) theo a là −σ(a), tiến về 0 khi D(G(z)) gần 0 (lúc đầu, khi D chắc chắn ảnh là giả). Lưu ý: tính theo đầu ra D thì đạo hàm là −1/(1 − D), không về 0; gradient chỉ triệt tiêu khi tính theo logit, và mã dùng BCE với logit. Loss không bão hòa −log σ(a) có đạo hàm σ(a) − 1 → −1, nên giữ gradient. Đo được ở E11: trung vị chuẩn gradient của G là 9,8·10⁻⁵ với loss bão hòa, so với 9,14. |
| Generator có kiến trúc gì? | Chính decoder của AE và VAE (Linear, hai ConvTranspose stride 2) cộng tanh, để ba họ chỉ khác hàm mục tiêu. G có 339 521 tham số, D có 138 817. |
| Bốn biến thể cho kết quả gì? | FID: baseline 12,2 ± 0,8; bỏ BatchNorm 25,7 ± 2,1 (gấp 2,1 lần); lr của D = 10⁻³ được 13,1 ± 0,9; nhãn thật 0,9 được 12,5 ± 1,2. Hai biến thể sau nằm trong nhiễu so với baseline. |
| Có lượt nào hỏng hay mode collapse không? | Ở E4 thì không: cả 12 lượt hoàn thành, đủ 10 lớp ở mọi cấu hình. Vì vậy nhóm làm E11 để cố ý tạo ra các sự cố (xem bảng đợt hai). |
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
| Làm sao bảo đảm tái lập? | Đặt seed cho random, numpy, torch, bật chế độ tất định, chia tập bằng SPLIT_SEED cố định. Cùng mã và seed trên tài khoản Kaggle khác cho cùng số: 7 lượt kiểm chứng và 36 dòng phần mở rộng trùng số; một FID lệch ở chữ số thứ 9. Đợt ba: 15 mô hình huấn luyện lại trên notebook khác lệch 0; cấu hình trùng nhau giữa E9 và E17 lệch 1,2·10⁻⁶. |
| Nhật ký ghi gì? | Mỗi lượt một dòng 26 cột: cấu hình, commit, GPU, phiên bản torch, thời gian, chỉ số, trạng thái. Lượt lỗi hay GAN hỏng cũng được ghi. Nhật ký có 877 dòng, phủ đủ 398/398 lượt kế hoạch; 3 dòng `diverged` là các lượt E9 dùng SGD lr 10⁻². |
| Gộp nhật ký của nhiều người thế nào? | `tools/merge_logs.py`: chỉ thêm dòng, từ chối lượt ngoài kế hoạch hoặc sai số epoch, và không ghi gì nếu hai lần chạy cùng run_id cho số khác nhau. |
| Số trong báo cáo có gõ tay không? | Không. Bảng và hình sinh bằng `tools/make_tables.py`, `tools/ve_hinh_dot2.py`, `tools/ve_hinh_dot3.py` từ nhật ký; số trong lời văn là macro `\num{...}` do `gen_assets.py`, `gen_dot2.py`, `gen_dot3.py` sinh từ cùng nguồn. |
| Chia tập dữ liệu thế nào? | MNIST: 60 000 ảnh gốc thành 55 000 huấn luyện và 5 000 kiểm định bằng hoán vị cố định; 10 000 ảnh test chỉ dùng để đo. |
| Bao nhiêu mục tiêu đạt? | 4 trên 5. M1 (AE tái tạo tốt hơn VAE ở mọi z) không đạt vì ở z = 2 hai mô hình bằng nhau trong nhiễu. |
| Nhóm dùng công cụ AI thế nào? | Claude Code hỗ trợ viết mã, chạy thí nghiệm, soạn báo cáo và slide; đã khai trong README và phụ lục báo cáo. Mỗi người phải giải thích được phần mã của mình. |

## Cả nhóm: siêu tham số (thầy hay hỏi)

Bảng đủ từng siêu tham số, lý do chọn và kế hoạch khảo sát ở `docs/sieu-tham-so.md`. Mỗi người thuộc ít nhất các câu dưới đây.

| Câu hỏi | Trả lời ngắn |
|---|---|
| Siêu tham số chọn thế nào, có chỉnh trên tập test không? | Đặt trước mọi lượt chạy theo bài gốc (VAE: Kingma và Welling; DCGAN: Radford et al.) và mặc định của Adam. Tập test chỉ để báo cáo; khảo sát E9 chọn theo tập kiểm định 5 000 ảnh. |
| Vì sao lr 10⁻³ cho VAE nhưng 2·10⁻⁴ và β₁ = 0,5 cho GAN? | VAE cực tiểu một hàm mất mát cố định nên dùng mặc định của Adam. Bài DCGAN báo lr 10⁻³ quá lớn và β₁ = 0,9 làm huấn luyện dao động. |
| Vì sao Adam mà không SGD? | Adam tự chuẩn hóa theo độ lớn gradient. E9 với VAE: SGD lr 10⁻² phân kỳ cả 3 seed ngay epoch đầu (loss cộng trên 784 pixel); SGD 10⁻³ cho FID 47,6, SGD 10⁻⁴ cho 66,2; AdamW 38,4 và RMSprop 38,0 ngang Adam 38,2. |
| 30 epoch đã đủ chưa? | Đủ để so sánh, chưa phải tối đa. 60 epoch (E9) làm cả ba họ tốt lên: FID GAN 12,2 → 8,6, VAE 38,2 → 34,7; MSE của AE 0,00317 → 0,00306. Thứ tự không đổi. |
| Batch 128 và β = 1 có phải tốt nhất? | β = 1 tốt nhất theo FID trong các mức đã thử (0,5: 40,2; 2: 41,7; 4: 51,5). Batch 64 tốt hơn cho GAN (FID 10,5) vì gấp đôi số bước; batch 256 kém hơn (17,0). Nhóm giữ cấu hình gốc vì đặt trước khi chạy. |
| Vì sao không tìm lưới toàn bộ? | Ngân sách GPU: đổi từng tham số quanh cấu hình gốc, mỗi biến thể 3 seed, tổng 104 lượt. Hạn chế: không thấy tương tác giữa các tham số. Riêng lr của G và D có lưới đủ 4 × 4 ở E15. |
| Chọn lại siêu tham số có đổi kết luận không? | Không. Cấu hình tốt nhất trên tập kiểm định (60 epoch) cho FID test GAN 8,6, VAE 34,7, AE 70,2: vẫn GAN < VAE < AE. |

## Đợt hai và đợt ba (E10 đến E18): câu hỏi theo người trình bày

Phân công đọc và trình bày theo Phụ lục B của báo cáo: anh Long phần E16, anh Tân phần E17, chị Tươi phần E18. Phần E10 đến E15 và E9 thì em Nghĩa trình bày, nhưng mỗi người nên thuộc câu liên quan tới mô hình của mình (anh Long: E10; anh Tân: E11, E13, E15; chị Tươi: E12, E14).

### Trần Hoàng Long: E16 (nội suy) và E10 (β của VAE)

| Câu hỏi | Trả lời ngắn |
|---|---|
| E16 khác E2 ở đâu? | E2 dùng 8 cặp ảnh, 3 seed, chỉ nội suy tuyến tính. E16 dùng 100 cặp cố định (50 cùng chữ số, 50 khác chữ số), 5 seed, thêm nội suy cầu và β-VAE (β = 4). |
| Nội suy cầu (slerp) là gì? | Đi trên cung tròn giữa hai mã thay cho đoạn thẳng: u(t) = [sin((1 − t)ω) u₁ + sin(tω) u₂] / sin ω, với ω là góc giữa u₁ và u₂. Cách này giữ chuẩn của mã gần như không đổi (White 2016). |
| Vì sao nội suy tuyến tính có thể kém? | Trong không gian nhiều chiều, mã của prior N(0, I) nằm gần mặt cầu bán kính √z. Điểm giữa đoạn thẳng có chuẩn nhỏ hơn, rơi vào vùng ít dữ liệu. E16 đo được chuẩn hụt 27% (VAE) và 28% (AE) ở giữa đường, còn slerp chỉ hụt 7% và 10%. |
| Slerp có giúp không? | Giúp VAE: độ tin cậy thấp nhất tăng 0,019 [0,005; 0,032]; β-VAE tăng 0,031 [0,021; 0,046]. Không giúp AE: 0,002 [−0,010; 0,014], khoảng tin cậy chứa 0. Lý do: mã của AE không được ép về N(0, I) nên giả định "mặt cầu" không đúng. |
| Vậy VAE có nội suy mượt hơn AE không? | Chỉ nhỉnh hơn ở độ tin cậy thấp nhất (+0,012 khi lerp, +0,029 khi slerp), nhưng bước đi kém đều hơn (step_cv 0,231 so với 0,132). Nhóm không nói chung rằng VAE nội suy mượt hơn. |
| step_cv là gì? | Hệ số biến thiên của khoảng cách giữa hai ảnh liền kề trên đường nội suy. Nhỏ nghĩa là ảnh đổi đều qua từng bước. |
| E10 đo gì và cho thấy gì? | Quét β từ 0,1 tới 4. Rate (KL) giảm từ 72,6 xuống 10,2 nat, distortion (BCE) tăng từ 56,7 lên 101,6. Đường của z = 32 và z = 128 gần trùng nhau: số chiều hoạt động do β quyết định chứ không do z. |
| β nhỏ có cho ảnh sinh tốt hơn không? | Không. FID có dạng chữ U: β = 0,1 cho 61,0, kém β = 1 (38,5), dù tái tạo tốt hơn. Mã lệch xa N(0, I) nên mã lấy từ prior rơi vào vùng decoder ít gặp, giống lỗi của AE. |
| Free bits và tăng dần KL có tác dụng không? | Trên MNIST gần như không: tăng dần KL cho FID 39,4, free bits ở z = 32 cho 38,0. Ở z = 128, free bits buộc đủ 128 chiều hoạt động nhưng FID tăng lên 74,6. |

### Đào Duy Tân: E17 (cân bằng G và D), E11, E13, E15

| Câu hỏi | Trả lời ngắn |
|---|---|
| E17 thử những gì? | Sáu cách cân bằng G và D, mỗi cách 3 seed: D hẹp (một nửa số kênh), D rộng (gấp đôi), TTUR (lr G 10⁻⁴, D 4·10⁻⁴), β₁ = 0, β₁ = 0,9, chuẩn hóa phổ ở D. So với baseline của E12. |
| Kết quả E17? | Không cách nào vượt cấu hình gốc (FID 12,2). Ngang gốc: D rộng 12,6, β₁ = 0 12,7. Kém hơn: D hẹp 15,3, TTUR 15,8, chuẩn hóa phổ 17,9, β₁ = 0,9 21,3. Không lượt nào hỏng. |
| Chuẩn hóa phổ là gì, vì sao loss ổn định mà ảnh kém? | Chia mỗi ma trận trọng số của D cho giá trị kì dị lớn nhất, W / σ_max(W), để D trơn hơn (Miyato 2018). Dao động loss của D giảm khoảng 9 lần (0,027 so với 0,239), chuẩn gradient của G nhỏ đi (0,87 so với 9,14), nên G học chậm hơn và FID kém hơn. Loss ổn định không có nghĩa là ảnh tốt. |
| Gradient biến mất có thật không? (E11) | Có. Với loss bão hòa, trung vị chuẩn gradient của G là 9,8·10⁻⁵ so với 9,14 ở baseline, nhỏ hơn khoảng 5 bậc độ lớn. Thêm lr của D 10⁻³ thì cả 3 seed hỏng, FID 387,4. |
| Làm sao tạo được mode collapse? (E11, E13) | Bỏ cùng lúc ba mẹo DCGAN (bỏ BatchNorm, dùng lr 10⁻³ và β₁ = 0,9). Cả 3 seed sụp còn 1 lớp, entropy nhãn 0 bit, FID 344,4. E13 theo dõi từng 100 bước: sụp ngay sau epoch đầu và không hồi phục. |
| R1 là gì, có cứu được không? | Phạt bình phương chuẩn gradient của D trên ảnh thật, γ = 10 (Mescheder 2018). Thêm R1 vào cấu hình bỏ mẹo DCGAN: đủ 10 lớp, không seed nào hỏng, FID 62,1. Vẫn kém baseline, nên R1 ngăn sụp chứ không thay được các mẹo. |
| Bất ổn định theo seed là gì? | Chỉ đổi sang loss bão hòa, ba seed cho FID 325,7; 32,5; 351,7: cùng mã, cùng dữ liệu nhưng một seed học được, hai seed hỏng. Đây là lý do mọi cấu hình chạy nhiều seed (Lucic 2018). |
| Lưới lr của G × D (E15) cho thấy gì? | 0/48 lượt hỏng, kể cả khi lr của D gấp 20 lần G. lr của G quan trọng hơn: hàng lr G 5·10⁻⁵ có FID 19,5 đến 21,8. Ô tốt nhất (lr G 10⁻³, D 5·10⁻⁴) cho 9,9, nhưng được chọn sau khi xem cả lưới nên cần chạy lại seed mới. |

### Nguyễn Thu Tươi: E18 (độ mờ của VAE), E12, E14

| Câu hỏi | Trả lời ngắn |
|---|---|
| E18 thử gì? | Bốn hàm tái tạo cho AE và VAE (z = 32, 3 seed): BCE (Bernoulli), MSE (Gauss σ² = ½), L1 (Laplace), Gauss với σ học được (Rybkin 2021). Đo FID, precision, recall, độ nét (phương sai Laplacian), KL, số chiều hoạt động. |
| Kết quả chính của E18? | Với VAE: L1 cho FID 22,4 so với 38,2 của BCE, recall 0,904. MSE kém hơn (47,5): KL chỉ 12,8, còn 17,7 chiều hoạt động, ảnh mờ nhất (độ nét 0,0438), recall 0,501. Gauss σ học được làm KL lên 100,9 và FID 66,3. Với AE, đổi hàm tái tạo gần như không đổi FID (67,8 đến 71,6). |
| Vậy vì sao ảnh VAE mờ? | Một phần do chọn hàm tái tạo: hàm tái tạo quyết định tỉ lệ giữa sai số tái tạo và KL. MSE làm KL lấn át nên mã mang ít thông tin, decoder trả về ảnh trung bình. MSE và BCE cho decoder trả về trung bình có điều kiện của pixel; L1 cho trung vị. Pixel MNIST gần như chỉ 0 hoặc 1, nên khi mã chưa xác định hết nét chữ, trung vị gần 0 hoặc 1 hơn trung bình, ảnh nét hơn. Đây là giải thích khớp số đo (báo cáo mục 3.3 và Phụ lục F), chưa tách riêng từng cơ chế. |
| Độ nét đo thế nào? | Phương sai của ảnh sau bộ lọc Laplacian: ảnh càng nhiều cạnh sắc thì càng cao. Mốc: ảnh thật 0,1578, DCGAN 0,1572, VAE BCE 0,0670, VAE L1 0,1186. |
| Precision và recall (E12) nói gì mà FID không nói? | FID gộp hai thứ: từng ảnh giống ảnh thật (precision) và độ phủ dữ liệu (recall). VAE có precision cao nhất (0,804), GAN có recall cao nhất (0,913). Ưu thế của GAN nằm ở độ phủ; nhận xét này mới đo trên đặc trưng Inception. |
| Năm seed có đổi thứ tự không? (E12) | Không. FID 12,5 ± 0,8 (GAN), 38,5 ± 0,8 (VAE), 70,6 ± 1,7 (AE). Kiểm định hoán vị chính xác (liệt kê đủ 252 cách chia 10 seed thành hai nhóm 5) cho p = 0,0079 ở cả ba cặp, bằng mức nhỏ nhất có thể. Ở epoch 1 thì GAN kém nhất (139,7). |
| FID có phụ thuộc số ảnh không? | Có, FID lệch lên khi ít ảnh: GAN 19,0 với 1 000 ảnh, 12,5 với 10 000 ảnh. Thứ tự ba họ giữ ở mọi mức, và từ 5 000 lên 10 000 chỉ còn đổi khoảng 1 đơn vị. |
| So ở cùng chi phí thì sao? (E14) | Mỗi mô hình 200 giây GPU: AE chạy 72 epoch, VAE 70, GAN 28. GAN vẫn tốt nhất ở mọi mốc, kể cả 25 giây (43,1 so với 49,6 của VAE). Thứ tự không phải hệ quả của việc chọn cùng số epoch. |

### Trương Tuấn Nghĩa: thiết kế đợt hai, đợt ba và E9

| Câu hỏi | Trả lời ngắn |
|---|---|
| Vì sao làm thêm E10 đến E18? | Sau E1 đến E8 còn bốn điểm dựa trên suy luận: giải thích "KL giới hạn thông tin", độ tin cậy khi chỉ có 3 seed, so ở cùng epoch thay vì cùng chi phí, và GAN hỏng khi nào. E10 đến E15 kiểm bốn điểm này. E16 đến E18 đo trực tiếp ba điều còn lại: nội suy, cân bằng G và D, độ mờ của VAE. |
| Thiết kế có bị chỉnh sau khi xem kết quả không? | Thiết kế, số seed và ngưỡng "hỏng" được chốt trước khi chạy. Một ngoại lệ ghi rõ trong báo cáo: tiêu chí sụp ở E13 được đổi sau khi xem dữ liệu (bỏ epoch đầu, khi ảnh còn mờ ở mọi cấu hình). |
| Ngưỡng "GAN hỏng" là gì? | Một trong ba: FD nhẹ cuối lớn hơn 1,5 lần mức tốt nhất của chính lượt đó, entropy nhãn dưới 2,5 bit, hoặc ít hơn 8 lớp có mặt. |
| E9 do ai chạy? | Cả 104 lượt E9 do Nghĩa chạy trên tài khoản Kaggle của Nghĩa cùng đợt ba. Phần đọc kết quả chia theo mô hình: anh Long (VAE, AE), anh Tân (GAN), em Nghĩa (60 epoch, cosine), chị Tươi (bất thường theo chiều ẩn). |
| Kết luận của E9? | Chọn lại siêu tham số không đổi thứ tự ba họ. Cải thiện rõ nhất đến từ số bước cập nhật (60 epoch; batch 64 với GAN). Cấu hình theo bài gốc nằm trong nhóm tốt. Hàm tái tạo (E18) ảnh hưởng tới VAE nhiều hơn mọi siêu tham số của E9. |
| Phát hiện bất thường thay đổi thế nào theo chiều ẩn? | AUROC trung bình 0,872 (z = 8), 0,704 (z = 32), 0,599 (z = 128). AE nhiều chiều tái tạo tốt cả chữ số chưa thấy nên kém phân biệt. Chữ số 1 luôn thấp nhất. |
| Kiểm định hoán vị chính xác là gì? | Với 5 seed mỗi nhóm có C(10, 5) = 252 cách chia lại. Đếm tỉ lệ cách chia cho chênh lệch trung bình ít nhất bằng chênh lệch quan sát. Khi mọi seed nhóm này tốt hơn mọi seed nhóm kia, p = 2/252 = 0,0079 (hai phía), mức nhỏ nhất có thể. |

## Câu hỏi khó do bản review 23/12/2026 gợi ý

| Người dễ bị hỏi | Câu hỏi | Trả lời ngắn |
|---|---|---|
| Long | Free bits 0,5 nat × 128 chiều có ép KL ≥ 64 nat không? Sao đo được 60? | Không ép. Free bits bỏ phạt KL của chiều nào còn dưới 0,5 nat, chứ không đẩy KL lên. Ở z = 128, KL đo được 60,0 nat, hơn gấp đôi β = 1 (26,2), nên mã xa prior như khi β nhỏ và FID tăng lên 74,6. |
| Long, Tươi | BCE trên pixel không nhị phân có phải log-likelihood không? | Không phải log-likelihood đã chuẩn hóa (continuous Bernoulli, Loaiza-Ganem và Cunningham 2019). Vì vậy E18 thử MSE, L1, Gauss σ học được; L1 cho FID 22,4. |
| Long | M3 "đạt" khi chênh lệch nằm trong nhiễu là đạt thế nào? | Đạt theo định nghĩa đặt trước (VAE không thấp hơn AE), nhưng là "đạt trong nhiễu", không kết luận được VAE mượt hơn. E16 trên 100 cặp: VAE hơn AE 0,012 ở độ tin cậy thấp nhất, nhưng step_cv kém hơn. |
| Long | Lý thuyết dự đoán chuẩn hụt bao nhiêu ở giữa đường tuyến tính? | Với z₁, z₂ ~ N(0, I_d) độc lập, ‖(z₁ + z₂)/2‖² ≈ d/2, nên chuẩn ≈ √(d/2) = √d/√2, hụt 1 − 1/√2 ≈ 29%. Đo được 27% (VAE) và 28% (AE). |
| Tươi | Precision VAE (0,804) cao hơn GAN (0,670): có hợp lý không, hay do k = 5 và Inception? | Đo trên đặc trưng Inception, k = 5; density cũng cho VAE cao hơn (0,454 so với 0,363). Nhóm chưa kiểm trên đặc trưng của bộ phân loại MNIST, nên nhận xét chỉ đúng với bộ trích đặc trưng này. |
| Tươi | CelebA so VAE z = 128 với GAN z = 100 có công bằng không? | Không cùng z và chỉ một seed, nên chỉ là minh họa: FID 118,8 (VAE) so với 92,5 (GAN), cùng thứ tự với MNIST. |
| Tân | Ô tốt nhất E15 chọn bằng FID tập test: có rò rỉ không? | Có tính lạc quan, nhóm đã ghi rõ trong báo cáo. E9 thì chọn trên tập kiểm định và chỉ báo FID test sau khi chọn. |
| Cả nhóm | Mỗi người 25%, nhưng git chỉ có một tác giả và mã đợt hai, ba do Nghĩa và Claude viết? | Kho mã đẩy qua một tài khoản. Mỗi người trả lời bằng mã của phần mình: Long đọc `vae_loss` và phép đổi biến trong `src/ae_vae/`; Tân đọc vòng lặp huấn luyện GAN trong `src/gan/train.py` (cập nhật D rồi G, BCE với logit, R1); Tươi đọc `src/eval/fid.py` (công thức Fréchet, `sqrtm`) và `src/eval/prdc.py`. Chỉ nói những gì đúng sự thật về việc mình đã làm. |
| Nghĩa | Báo cáo bao nhiêu trang, slide bao nhiêu slide? | Thân bài 12 trang (chương 1 đến 4), phần chi tiết E9 đến E18 ở Phụ lục F; bộ slide chính 12 slide, bộ 66 slide là dự phòng cho hỏi đáp. |
| Nghĩa | Tài khoản Kaggle `truongvankhanh` là ai? | Một trong ba tài khoản Kaggle Nghĩa dùng để chạy (mỗi tài khoản chỉ được hai phiên GPU cùng lúc); đã ghi ở Phụ lục B. Trả lời đúng sự thật về chủ tài khoản nếu thầy hỏi thêm. |
