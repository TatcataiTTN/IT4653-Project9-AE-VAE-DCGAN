# Kịch bản bảo vệ bài tập lớn, Đề tài 9 (nhóm 4 người)

*Thời lượng khoảng 25 phút. Số trong ngoặc vuông là số slide trong `Slide_bao_ve.pdf` (60 slide). Mọi con số đọc từ `nhat_ky_thi_nghiem.csv` (132 dòng, đủ 59/59 lượt theo kế hoạch). Slide 50 đến 53 là hướng nghiên cứu nhóm đề xuất, chưa làm: khi nói phải nói rõ như vậy. Slide 54, 55 là phụ lục sơ đồ (UML lớp, luồng chạy), chỉ mở khi thầy hỏi về cấu trúc mã. Slide 56 đến 59 là tài liệu tham khảo, chỉ lướt qua. Các slide kết quả chi tiết 23 đến 26, 29, 30, 32, 34, 35, 38, 43 đến 47 mỗi slide nói một câu; nếu thiếu giờ thì lướt nhanh và để dành trả lời câu hỏi.*

| Người nói | Phần phụ trách | Slide | Thời lượng |
|---|---|---|---|
| **Trương Tuấn Nghĩa** | Động lực, mục tiêu, siêu tham số và khảo sát, các lượt chạy, tái lập, kết luận, hướng nghiên cứu, phụ lục sơ đồ | 1 đến 4, 19 đến 21, 48 đến 55, 60 | khoảng 7 phút |
| **Trần Hoàng Long** | Autoencoder, VAE, kiến trúc, sơ đồ encoder và decoder, kết quả chiều ẩn, bản đồ ẩn, nội suy | 5 đến 7, 12 đến 14, 22 đến 30 | khoảng 7 phút |
| **Đào Duy Tân** | Lý thuyết GAN, BatchNorm, sơ đồ DCGAN, thuật toán, đường loss, phân bố nhãn, lưới ảnh | 8 đến 10, 15, 16, 33 đến 38 | khoảng 6 phút |
| **Nguyễn Thu Tươi** | FID, các thước đo và sơ đồ đo, so sánh ba họ, sơ đồ CVAE và CGAN, phần mở rộng | 11, 17, 18, 31, 32, 39 đến 47 | khoảng 7 phút |

Thứ tự nói: Em Nghĩa [1 đến 4], anh Long [5 đến 7], anh Tân [8 đến 10], chị Tươi [11], anh Long [12 đến 14], anh Tân [15, 16], chị Tươi [17, 18], em Nghĩa [19 đến 21], anh Long [22 đến 30], chị Tươi [31, 32], anh Tân [33 đến 38], chị Tươi [39 đến 47], em Nghĩa [48 đến 53, 60]. Slide 54, 55 chỉ mở khi được hỏi.

---

## Phần 1. Trương Tuấn Nghĩa: động lực và mục tiêu

**[1]** Em chào thầy và các bạn. Nhóm em gồm bốn thành viên, trình bày Đề tài 9: so sánh ba họ mô hình sinh ảnh là autoencoder, VAE và DCGAN.

**[2]** Vì sao năm 2026 vẫn học ba mô hình ra đời từ năm 2014? Vì ý tưởng gốc của chúng vẫn nằm trong các mô hình sinh hiện nay. Hàm mục tiêu của diffusion biến phân là một dạng ELBO, đúng cận dưới mà VAE dùng. Rectified flow cũng học cách biến nhiễu thành ảnh như một decoder. Cách đo ảnh sinh bằng FID ra đời cùng thời GAN vẫn là thước đo chuẩn, dù các nghiên cứu gần đây đã chỉ ra hạn chế của nó. Câu hỏi của nhóm là: giữ nguyên decoder, dữ liệu và ngân sách, thì hàm mục tiêu nào cho ảnh tốt hơn, và vì sao.

**[3]** Nhóm chọn MNIST vì nó cho phép giữ cố định mọi thứ trừ hàm mục tiêu: cùng một decoder, cùng cách chia tập, cùng 30 epoch, cùng ba seed, cùng 10 000 ảnh khi đo. Một lượt AE hoặc VAE chỉ mất khoảng 99 giây, một lượt GAN khoảng 224 giây trên GPU T4, nên nhóm chạy đủ ba seed cho mọi cấu hình.

**[4]** Trước khi chạy, nhóm đặt năm mục tiêu đo được, M1 đến M5. Mỗi mục so trung bình ba seed, và đạt hay không do mã tính từ nhật ký. Em xin mời anh Long trình bày phần lý thuyết autoencoder và VAE.

---

## Phần 2. Trần Hoàng Long: autoencoder và VAE

**[5]** Autoencoder nén ảnh thành mã z rồi dựng lại; hàm mất mát là BCE cộng trên mọi pixel. AE không có phân phối trên z, nên muốn sinh ảnh nhóm khớp một Gaussian lên mã của tập huấn luyện rồi lấy mẫu từ đó.

**[6]** VAE nhìn bài toán theo xác suất. Log-likelihood của ảnh bằng ELBO cộng KL giữa posterior xấp xỉ và posterior thật; KL này luôn không âm nên ELBO là cận dưới. Khi cả hai phân phối là Gaussian, KL có dạng đóng như dòng cuối. Hàm mất mát là BCE cộng KL. Cái giá là KL giới hạn lượng thông tin mã giữ về ảnh.

**[7]** Lấy mẫu trực tiếp z là một nút ngẫu nhiên, gradient không đi qua được. Viết z bằng μ cộng σ nhân ε thì z thành hàm tất định của μ và σ, nên gradient chạy về encoder. Trong mã, một kiểm thử xác nhận gradient tới μ và log σ bình phương khác 0. Em xin mời anh Tân.

---

## Phần 3. Đào Duy Tân: lý thuyết GAN

**[8]** GAN là trò chơi giữa bộ sinh G và bộ phân biệt D. Với G cố định, D tối ưu có dạng như công thức thứ hai. Thay vào, giá trị trò chơi bằng âm log 4 cộng hai lần khoảng cách Jensen-Shannon, nên G tối ưu khi phân phối sinh trùng dữ liệu, và khi đó D chỉ đoán được một nửa.

**[9]** Trong thực tế, khi D thắng thế, D của G(z) gần 0 và gradient của hàm gốc gần như tắt. Arjovsky và Bottou chỉ ra điều này xảy ra khi hai phân phối gần như rời nhau. Vì vậy nhóm dùng loss không bão hòa: G cực tiểu âm log D của G(z), trong mã là BCE với nhãn 1.

**[10]** Công thức DCGAN dùng BatchNorm để chuẩn hóa kích hoạt theo batch, và LeakyReLU 0,2 ở D để gradient không chết ở vùng âm. Nhóm dùng Adam tốc độ 2 nhân 10 mũ trừ 4, β1 bằng 0,5. Biến thể bỏ BatchNorm trong thí nghiệm kiểm trực tiếp vai trò này. Em xin mời chị Tươi.

---

## Phần 4. Nguyễn Thu Tươi: cách đo

**[11]** Để so ảnh sinh với ảnh thật, nhóm dùng khoảng cách Fréchet: khớp mỗi tập ảnh bằng một Gaussian trên đặc trưng rồi so hai Gaussian. FID dùng đặc trưng Inception-v3. FID có hai hạn chế đã biết: thiên lệch theo số mẫu, và có thể bám theo lớp ImageNet. Vì vậy nhóm dùng cùng 10 000 ảnh cho mọi mô hình và đo thêm FD-MNIST. Em xin mời anh Long.

---

## Phần 5. Trần Hoàng Long: dữ liệu và kiến trúc

**[12]** Trước khi vào kiến trúc, đây là dữ liệu. MNIST và Fashion-MNIST cùng khổ 28 nhân 28, mười lớp. Tập huấn luyện 60 000 ảnh được tách thành 55 000 để học và 5 000 để kiểm định; 10 000 ảnh test chỉ dùng để đo. Fashion-MNIST có vân vải, dây giày, nên khó sinh hơn nét chữ số.

**[13]** Ba mô hình dùng chung một decoder: một lớp tuyến tính, rồi hai lớp tích chập chuyển vị bước 2 đưa bản đồ 7 nhân 7 lên 14 rồi 28. Dòng công thức cho thấy cách tính kích thước. Ở z bằng 32, AE có khoảng 473 nghìn tham số, VAE 574 nghìn vì thêm một đầu cho log σ bình phương.

**[14]** Đây là sơ đồ từng lớp vẽ bằng draw.io; kích thước và số tham số trong hình do mã chạy thử chính các lớp, không gõ tay. Encoder có hai lớp tích chập 4 nhân 4 bước 2 đưa ảnh 28 về 14 rồi 7, làm phẳng thành 3 136 chiều, rồi một lớp tuyến tính ra μ. VAE thêm một đầu cho log σ bình phương, nên encoder của VAE có khoảng 234 nghìn tham số so với 134 nghìn của AE. Decoder đi ngược lại, có 339 521 tham số, phần lớn nằm ở lớp tuyến tính đầu tiên và lớp tích chập chuyển vị thứ nhất. Em xin mời anh Tân.

---

## Phần 6. Đào Duy Tân: thuật toán huấn luyện

**[15]** Bộ sinh G chính là decoder vừa rồi cộng tanh, để ảnh sinh nằm trong khoảng âm 1 đến 1; ảnh thật cũng được đưa về khoảng này. D có hai lớp tích chập với LeakyReLU 0,2, BatchNorm ở lớp thứ hai, rồi một lớp tuyến tính ra một logit, tổng 138 817 tham số, chưa bằng một nửa G. D không có sigmoid ở cuối vì nhóm dùng BCE-with-logits cho ổn định số học.

**[16]** Mỗi batch, VAE chỉ có một cập nhật: mã hóa, lấy mẫu qua reparameterization, tính BCE cộng KL. GAN có hai cập nhật ngược chiều: cập nhật D để phân biệt thật và giả, rồi cập nhật G để đánh lừa D. Chính việc luân phiên này làm GAN dễ dao động hơn. Em xin mời chị Tươi.

---

## Phần 7. Nguyễn Thu Tươi: các thước đo phụ

**[17]** Ngoài FID, nhóm dùng năm thước đo: FD-MNIST trên bộ phân loại có độ chính xác test 0,9888; histogram nhãn để phát hiện mode collapse; độ tin cậy dọc đường nội suy; cond_acc cho mô hình có nhãn; và AUROC cho phát hiện bất thường.

**[18]** Sơ đồ này cho thấy FID và FD-MNIST dùng chung công thức Fréchet, chỉ khác bộ trích đặc trưng: Inception-v3 cho 2 048 chiều, bộ phân loại của nhóm cho 128 chiều. Mọi mô hình dùng cùng 10 000 ảnh sinh với cùng seed nhiễu 777, còn thống kê ảnh thật tính một lần trên 10 000 ảnh test rồi lưu lại. Xin mời em Nghĩa.

---

## Phần 8. Trương Tuấn Nghĩa: các lượt chạy

**[19]** Siêu tham số được đặt trước mọi lượt chạy, theo bài gốc: AE và VAE dùng Adam mặc định với tốc độ học 10 mũ trừ 3; GAN dùng 2 nhân 10 mũ trừ 4 và β1 bằng 0,5 như bài DCGAN; batch 128, 30 epoch. Tập test chỉ dùng để báo cáo, không dùng để chọn.

**[20]** Để trả lời câu hỏi đổi siêu tham số thì sao, nhóm thiết kế khảo sát 104 lượt chia cho bốn người: mỗi biến thể đổi đúng một thứ so với cấu hình gốc, chạy ba seed và chọn theo tập kiểm định 5 000 ảnh. Lần chạy thử cho thấy SGD với tốc độ 10 mũ trừ 2 phân kỳ ngay epoch đầu, vì hàm mất mát cộng trên 784 pixel. Khảo sát này đang chạy trên tài khoản của từng người; hạn chế là cách đổi từng tham số không thấy được tương tác giữa chúng.

**[21]** Cả 59 lượt theo kế hoạch đã chạy xong trên GPU Tesla T4 với PyTorch 2.11, chế độ tất định, không lượt nào hỏng. Em xin mời anh Long trình bày kết quả autoencoder và VAE.

---

## Phần 9. Trần Hoàng Long: kết quả AE và VAE (đường học, ảnh sinh, nội suy)

**[22]** Sai số tái tạo của AE giảm đều khi tăng chiều ẩn, từ 0,0405 ở z bằng 2 xuống 0,000928 ở z bằng 128. VAE giảm tới z bằng 32 rồi dừng ở khoảng 0,006. Ở z bằng 128, VAE chỉ dùng khoảng 31 chiều. Ở z bằng 2, hai mô hình bằng nhau trong nhiễu.

**[23]** Đây là đường học trên tập kiểm định. AE ở mọi z vẫn đang giảm: từ epoch 20 đến 30, ở z bằng 32 còn giảm 4,2%. VAE chỉ giảm 0,3%, và đường z bằng 32 trùng với z bằng 128.

**[24]** Tách âm ELBO thành hai phần: KL tăng theo z rồi dừng quanh 26 nat ở z bằng 32 và 128, BCE cũng không giảm thêm. Nhóm suy luận KL đặt một ngân sách thông tin cho mã; khảo sát β trong E9 sẽ kiểm điều này.

**[25]** Hệ quả là ở z bằng 128, VAE chỉ dùng khoảng 31 chiều, các chiều còn lại sập về prior. Cột phải là chi phí: một lượt GAN mất khoảng 225 giây, gấp hơn hai lần AE và VAE, vì mỗi batch có hai lần cập nhật.

**[26]** Ảnh sinh theo z: AE ở z bằng 128 sinh ra nét rời, không thành chữ số, còn VAE vẫn ra chữ số. Nhóm suy luận Gaussian khớp lên mã 128 chiều của AE phủ cả vùng decoder chưa thấy, còn VAE ép mã về phân phối chuẩn.

**[27]** Đây là mã 2 chiều của 5 000 ảnh test, tô theo chữ số. Một số chữ số như 0, 1 và 7 thành cụm rõ, vùng giữa thì chồng lên nhau. Mã của VAE nằm gọn quanh gốc hơn mã của AE, đúng như số hạng KL kéo mã về phân phối chuẩn.

**[28]** Nội suy giữa hai chữ số: độ tin cậy trung bình của VAE là 0,953, của AE là 0,948, chênh lệch nằm trong độ lệch giữa các seed. Điểm thấp nhất giữa đường của VAE còn thấp hơn, 0,631 so với 0,724. Vì vậy nhóm không kết luận VAE nội suy mượt hơn AE.

**[29]** Nhìn trực tiếp đường nội suy: ở giữa đường, AE thường cho nét của cả hai chữ số chồng lên nhau, VAE mờ hơn nhưng liền nét.

**[30]** Bộ phân loại chấm từng bước: độ tin cậy tụt còn khoảng 0,85 ở giữa đường với cả hai mô hình, và điểm thấp nhất của VAE thấp hơn AE ở cả ba seed. Em xin mời chị Tươi.

---

## Phần 10. Nguyễn Thu Tươi: so sánh ba họ

**[31]** Ở z bằng 32, GAN có FID 12,2, VAE 38,2, AE 69,6, trung bình ba seed; FD-MNIST xếp cùng thứ tự. Hình bên phải là bốn biến thể GAN: bỏ BatchNorm làm FID tăng lên 25,7, khoảng 2,1 lần baseline; hai biến thể còn lại nằm trong nhiễu.

**[32]** Cùng một nhiễu qua các epoch: AE và VAE đã gần như định hình sau epoch 1 và chỉ nét dần, còn GAN cần khoảng 5 epoch mới ra chữ số, vì G chỉ học qua phản hồi của D, mà D cũng đang học. Em xin mời anh Tân.

---

## Phần 11. Đào Duy Tân: ổn định của GAN

**[33]** Không lượt nào trong 12 lượt GAN bị hỏng. Đường loss cho thấy khi D học nhanh, loss của D thấp và loss của G cao, tức D thắng thế.

**[34]** Loss theo epoch: không biến thể nào về mức cân bằng 2 log 2. Bỏ BatchNorm thì ngay epoch 1 loss của D chỉ 0,23, tức D thắng thế ngay từ đầu; tốc độ học của D bằng 10 mũ trừ 3 làm loss của G cao nhất ở 29 trên 30 epoch.

**[35]** Cái giá của bỏ BatchNorm thấy rõ theo thời gian: ảnh epoch 1 có sọc ngang, đến epoch 10 mới thành chữ số rõ, trong khi baseline đã ra chữ số ở epoch 5.

**[36]** Về mode collapse: cả bốn biến thể đều sinh đủ 10 chữ số. Ở baseline, tỉ lệ mỗi lớp từ 7,8% đến 13,3%; bỏ BatchNorm lệch hơn, từ 6,5% đến 14,8%. Bộ phân loại có sai số riêng nên nhóm xem thêm lưới ảnh.

**[37]** Lưới ảnh ở cùng epoch 30 và cùng nhiễu: GAN nét nhất, VAE ra chữ số nhưng mờ, nhiều ảnh của AE không ra chữ số rõ. Hình khớp với thứ tự FID.

**[38]** Bốn biến thể ở epoch 30: bằng mắt khó phân biệt baseline, tốc độ học 10 mũ trừ 3 và nhãn 0,9, khớp với việc FID của ba biến thể này nằm trong nhiễu. Em xin mời chị Tươi trình bày phần mở rộng.

---

## Phần 12. Nguyễn Thu Tươi: phần mở rộng

**[39]** Trước phần mở rộng, sơ đồ này cho thấy cách đưa nhãn vào mô hình có điều kiện. CVAE ghép 10 kênh nhãn vào ảnh ở encoder và ghép one-hot vào z ở decoder. CGAN ghép one-hot vào z ở G, và ghép 10 kênh nhãn vào ảnh ở D. Hàm mất mát giữ nguyên như bản không điều kiện.

**[40]** Khi đổi bộ dữ liệu, GAN vẫn có FID thấp nhất: 22,6 trên Fashion-MNIST và 92,5 trên CelebA. Điều đáng chú ý là trên Fashion-MNIST, FID cho VAE tốt hơn AE, còn thước đo trên bộ phân loại Fashion-MNIST lại cho AE tốt hơn VAE, nên nhóm báo cáo cả hai. Ảnh CelebA do mô hình sinh ở slide 45.

**[41]** Phát hiện bất thường: AE huấn luyện trên chín chữ số, chữ số còn lại là bất thường. AUROC trung bình 0,704, nhưng chữ số 1 chỉ 0,109, dưới mức đoán ngẫu nhiên: chữ số lạ đơn giản lại được tái tạo tốt hơn chữ số quen.

**[42]** Với mô hình có nhãn, CGAN sinh đúng chữ số được yêu cầu ở 99,25% ảnh, CVAE ở 96,72%. Mỗi hàng của lưới là một chữ số.

**[43]** Ảnh Fashion-MNIST: VAE đúng dáng áo, quần, giày nhưng mất vân vải, AE nhiều hình méo, GAN giữ nhiều chi tiết hơn.

**[44]** Đây là chỗ hai thước đo xếp ngược nhau: FID cho VAE tốt hơn AE, còn FD trên bộ phân loại Fashion-MNIST cho AE tốt hơn VAE. Nhóm suy luận Inception nhạy với độ nét, còn bộ phân loại nhạy với việc ảnh thuộc rõ một lớp; GAN tốt nhất trên cả hai.

**[45]** Ảnh CelebA 64 nhân 64 do mô hình sinh, không phải ảnh dữ liệu: VAE cho khuôn mặt cân đối nhưng mờ, DCGAN rõ tóc và mắt hơn nhưng nhiều mặt lệch. FID 119 và 92,5, một seed, 20 epoch.

**[46]** Với phát hiện bất thường, mô hình bỏ chữ số 1 có sai số kiểm định cao nhất ở 27 trên 30 epoch, trong khi chữ số 1 lại có AUROC thấp nhất.

**[47]** Mô hình có nhãn học đúng lớp rất sớm: ngay epoch 1 phần lớn các hàng đã đúng chữ số yêu cầu, các epoch sau chủ yếu làm nét đẹp hơn. Xin mời em Nghĩa.

---

## Phần 13. Trương Tuấn Nghĩa: tái lập, kết luận, hướng nghiên cứu

**[48]** Đề yêu cầu cùng mã, cùng seed thì cùng con số. Các lượt chạy lại ở tài khoản Kaggle khác đều trùng số; chỉ một giá trị FID lệch ở chữ số thứ chín.

**[49]** Bốn trên năm mục tiêu đạt. M1 không đạt vì ở z bằng 2 AE và VAE bằng nhau. M3 đạt theo định nghĩa nhưng chênh lệch nằm trong nhiễu. Hạn chế lớn nhất là mới ba seed mỗi cấu hình.

**[50]** Từ chính các kết quả này, nhóm đề xuất năm hướng, tất cả chưa làm. Mỗi hướng xuất phát từ một con số đo được.

**[51]** Hướng thứ nhất kiểm giải thích "KL giới hạn thông tin" bằng β-VAE và KL annealing, đo chiều hoạt động và sai số. Cùng lúc thay nội suy tuyến tính bằng nội suy cầu, vì trung điểm của hai mã ngẫu nhiên chỉ dài khoảng căn của d chia 2, lệch khỏi vùng decoder đã học.

**[52]** Hướng thứ hai đưa họ mô hình hiện đại vào cùng phép so sánh: dùng chính decoder này làm mạng khử nhiễu cho diffusion hoặc flow, cùng 30 epoch và ba seed.

**[53]** Hướng thứ ba đo lại bằng precision và recall để tách độ nét khỏi độ phủ, và chấm bất thường bằng điểm có hiệu chỉnh theo độ phức tạp của ảnh, để kiểm trường hợp chữ số 1.

**[60]** Nhóm em xin cảm ơn thầy và các bạn, và xin nhận câu hỏi.

---

## Câu hỏi dự kiến

| Câu hỏi | Ai trả lời | Trả lời ngắn |
|---|---|---|
| Vì sao ELBO là cận dưới của log p(x)? | Anh Long | log p(x) bằng ELBO cộng KL giữa q(z|x) và posterior thật; KL không âm. |
| Vì sao không lan truyền ngược được qua phép lấy mẫu? | Anh Long | Lấy mẫu là nút ngẫu nhiên; reparameterization tách nhiễu ε nên z là hàm tất định của μ, σ. |
| Vì sao VAE tái tạo kém AE từ z bằng 32? | Anh Long | KL khoảng 26 nat mỗi ảnh giới hạn thông tin mã; ở z bằng 128 chỉ khoảng 31 chiều hoạt động. Giải thích chưa kiểm bằng β-VAE. |
| Vì sao G không dùng đúng log(1 − D(G(z)))? | Anh Tân | Khi D thắng thế hàm này gần như không có gradient; loss không bão hòa cho gradient lớn hơn lúc đầu. |
| Có mode collapse không? | Anh Tân | Không thấy: cả bốn biến thể sinh đủ 10 lớp; tỉ lệ mỗi lớp ở baseline từ 7,8% đến 13,3%. |
| FID này có so với bài báo khác được không? | Chị Tươi | Không, vì dùng Inception của torchvision; chỉ so sánh trong bài, cùng 10 000 ảnh. |
| Vì sao chữ số 1 có AUROC dưới 0,5? | Chị Tươi | Chữ số 1 ít nét nên sai số tái tạo nhỏ; mô hình sinh hay cho điểm tốt với dữ liệu đơn giản ngoài phân bố (Nalisnick 2019). Giải thích "ít nét" chưa được kiểm. |
| Hướng nghiên cứu nào nên làm trước? | Em Nghĩa | β-VAE và nội suy cầu, vì chạy được ngay trên mã hiện có và trả lời trực tiếp M1, M3. |
