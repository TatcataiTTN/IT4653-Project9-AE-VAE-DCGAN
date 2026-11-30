# Kịch bản bảo vệ bài tập lớn, Đề tài 9 (nhóm 4 người)

*Thời lượng phần chính khoảng 18 phút nếu nói khoảng 140 từ mỗi phút, còn lại để hỏi đáp. Số trong ngoặc vuông là số slide trong `Slide_bao_ve.pdf` (70 slide). Bộ slide đi đúng bốn chương của báo cáo: chương 1 slide 4 đến 8, chương 2 slide 9 đến 24, chương 3 slide 25 đến 43, chương 4 slide 44 đến 46. Mỗi chương mở bằng một slide nền xanh liệt kê các mục; tiêu đề mỗi slide ghi số mục của báo cáo (ví dụ 3.1, 3.2) và chủ đề, câu kết luận nằm ngay dưới tiêu đề. Slide 2 (mục lục) và chữ ở chân mỗi slide bấm được để chuyển trang. Slide 47 đến 50 là tài liệu tham khảo, chỉ lướt. Từ slide 52 là phụ lục: kết quả chi tiết, sơ đồ, hướng phát triển chi tiết, chỉ mở khi thầy hỏi. Mọi con số đọc từ `nhat_ky_thi_nghiem.csv`. Hướng phát triển là đề xuất, chưa làm: khi nói phải nói rõ như vậy.*

| Người nói | Phần phụ trách | Slide | Thời lượng |
|---|---|---|---|
| **Trương Tuấn Nghĩa** | Mục lục, tổng quan, chương 1, siêu tham số, kế hoạch thí nghiệm, tái lập, hạn chế, chương 4 | 1 đến 8, 20 đến 21, 23 đến 24, 43 đến 47, 51 | khoảng 6 phút |
| **Trần Hoàng Long** | Lý thuyết AE, VAE; dữ liệu; kiến trúc; kết quả E1, E2; giải thích chiều ẩn và nội suy | 9 đến 12, 16 đến 17, 25 đến 29, 38 đến 40 | khoảng 5 phút |
| **Đào Duy Tân** | Lý thuyết GAN, DCGAN; G và D; thuật toán huấn luyện; kết quả E4; giải thích BatchNorm | 13 đến 14, 18 đến 19, 32 đến 33, 42 | khoảng 3 phút |
| **Nguyễn Thu Tươi** | FID; quy trình đo; kết quả E3; phần mở rộng E5 đến E8; giải thích FID của GAN | 15, 22, 30 đến 31, 34 đến 37, 41 | khoảng 3 phút |

Thứ tự nói: em Nghĩa [1 đến 8], anh Long [9 đến 12], anh Tân [13 đến 14], chị Tươi [15], anh Long [16 đến 17], anh Tân [18 đến 19], em Nghĩa [20 đến 21], chị Tươi [22], em Nghĩa [23 đến 24], anh Long [25 đến 29], chị Tươi [30 đến 31], anh Tân [32 đến 33], chị Tươi [34 đến 37], anh Long [38 đến 40], chị Tươi [41], anh Tân [42], em Nghĩa [43 đến 51].

**[1]** *(em Nghĩa)* Em chào thầy và các bạn. Nhóm em gồm bốn thành viên, trình bày Đề tài 9: so sánh ba họ mô hình sinh ảnh là autoencoder, VAE và DCGAN.

**[2]** Bài trình bày đi đúng bốn chương của báo cáo: giới thiệu và mục tiêu, cơ sở lý thuyết và phương pháp, thí nghiệm và thảo luận, kết luận. Các kết quả chi tiết và sơ đồ để ở phụ lục, nhóm sẽ mở khi thầy hỏi.

**[3]** Trước khi vào chi tiết, đây là toàn bộ bài trong một slide. Báo cáo trả lời ba câu hỏi: chiều ẩn ảnh hưởng thế nào tới AE và VAE, ba họ xếp hạng ra sao về chất lượng ảnh, và thành phần nào của DCGAN quan trọng. Cột phải là câu trả lời có số đo; các chương sau trình bày bằng chứng cho từng câu.

---

## Chương 1. Giới thiệu và mục tiêu đo được

**[4]** *(em Nghĩa)* Chương 1: giới thiệu và mục tiêu đo được. Phần này nêu vì sao chọn đề tài, nhóm làm gì và đặt mục tiêu đo được nào.

**[5]** Vì sao năm 2026 vẫn học ba mô hình ra đời từ năm 2014? Vì ý tưởng gốc của chúng vẫn nằm trong các mô hình sinh hiện nay. Hàm mục tiêu của diffusion biến phân là một dạng ELBO, đúng cận dưới mà VAE dùng. Rectified flow cũng học cách biến nhiễu thành ảnh như một decoder. Cách đo ảnh sinh bằng FID ra đời cùng thời GAN vẫn là thước đo chuẩn, dù các nghiên cứu gần đây đã chỉ ra hạn chế của nó. Câu hỏi của nhóm là: giữ nguyên decoder, dữ liệu và ngân sách, thì hàm mục tiêu nào cho ảnh tốt hơn, và vì sao.

**[6]** Nhóm chọn MNIST vì nó cho phép giữ cố định mọi thứ trừ hàm mục tiêu: cùng một decoder, cùng cách chia tập, cùng 30 epoch, cùng ba seed, cùng 10 000 ảnh khi đo. Một lượt AE hoặc VAE chỉ mất khoảng 99 giây, một lượt GAN khoảng 224 giây trên GPU T4, nên nhóm chạy đủ ba seed cho mọi cấu hình.

**[7]** Mỗi thành viên phụ trách một họ mô hình hoặc một khâu, và trình bày đúng phần mình làm: anh Long phụ trách AE và VAE, anh Tân phụ trách DCGAN, chị Tươi phụ trách đo chất lượng và phần mở rộng, em phụ trách bộ chạy, nhật ký và biên tập. Mọi số trong báo cáo và slide đọc từ nhật ký thí nghiệm.

**[8]** Trước khi chạy, nhóm đặt năm mục tiêu đo được, M1 đến M5. Mỗi mục so trung bình ba seed, và đạt hay không do mã tính từ nhật ký. Em xin mời anh Long.

---

## Chương 2. Cơ sở lý thuyết, dữ liệu và phương pháp

**[9]** *(anh Long)* Chương 2: cơ sở lý thuyết, dữ liệu và phương pháp. Phần này gồm lý thuyết của ba họ mô hình, dữ liệu, rồi kiến trúc, cách huấn luyện và cách đo.

**[10]** Autoencoder nén ảnh thành mã z rồi dựng lại; hàm mất mát là BCE cộng trên mọi pixel. AE không có phân phối trên z, nên muốn sinh ảnh nhóm khớp một Gaussian lên mã của tập huấn luyện rồi lấy mẫu từ đó.

**[11]** VAE nhìn bài toán theo xác suất. Log-likelihood của ảnh bằng ELBO cộng KL giữa posterior xấp xỉ và posterior thật; KL này luôn không âm nên ELBO là cận dưới. Khi cả hai phân phối là Gaussian, KL có dạng đóng như dòng cuối. Hàm mất mát là BCE cộng KL. Cái giá là KL giới hạn lượng thông tin mã giữ về ảnh.

**[12]** Lấy mẫu trực tiếp z là một nút ngẫu nhiên, gradient không đi qua được. Viết z bằng μ cộng σ nhân ε thì z thành hàm tất định của μ và σ, nên gradient chạy về encoder. Trong mã, một kiểm thử xác nhận gradient tới μ và log σ bình phương khác 0. Em xin mời anh Tân.

**[13]** *(anh Tân)* GAN là trò chơi giữa bộ sinh G và bộ phân biệt D. Với G cố định, D tối ưu có dạng như công thức thứ hai. Thay vào, giá trị trò chơi bằng âm log 4 cộng hai lần khoảng cách Jensen-Shannon, nên G tối ưu khi phân phối sinh trùng dữ liệu, và khi đó D chỉ đoán được một nửa.

**[14]** Công thức DCGAN dùng BatchNorm để chuẩn hóa kích hoạt theo batch, và LeakyReLU 0,2 ở D để gradient không chết ở vùng âm. Nhóm dùng Adam tốc độ 2 nhân 10 mũ trừ 4, β1 bằng 0,5. Biến thể bỏ BatchNorm trong thí nghiệm kiểm trực tiếp vai trò này. Em xin mời chị Tươi.

**[15]** *(chị Tươi)* Để so ảnh sinh với ảnh thật, nhóm dùng khoảng cách Fréchet: khớp mỗi tập ảnh bằng một Gaussian trên đặc trưng rồi so hai Gaussian. FID dùng đặc trưng Inception-v3. FID có hai hạn chế đã biết: thiên lệch theo số mẫu, và có thể bám theo lớp ImageNet. Vì vậy nhóm dùng cùng 10 000 ảnh cho mọi mô hình và đo thêm FD-MNIST. Em xin mời anh Long.

**[16]** *(anh Long)* Trước khi vào kiến trúc, đây là dữ liệu. MNIST và Fashion-MNIST cùng khổ 28 nhân 28, mười lớp. Tập huấn luyện 60 000 ảnh được tách thành 55 000 để học và 5 000 để kiểm định; 10 000 ảnh test chỉ dùng để đo. Fashion-MNIST có vân vải, dây giày, nên khó sinh hơn nét chữ số.

**[17]** Ba mô hình dùng chung một decoder: một lớp tuyến tính, rồi hai lớp tích chập chuyển vị bước 2 đưa bản đồ 7 nhân 7 lên 14 rồi 28. Dòng công thức cho thấy cách tính kích thước. Ở z bằng 32, AE có khoảng 473 nghìn tham số, VAE 574 nghìn vì thêm một đầu cho log σ bình phương. Em xin mời anh Tân.

**[18]** *(anh Tân)* Bộ sinh G chính là decoder vừa rồi cộng tanh, để ảnh sinh nằm trong khoảng âm 1 đến 1; ảnh thật cũng được đưa về khoảng này. D có hai lớp tích chập với LeakyReLU 0,2, BatchNorm ở lớp thứ hai, rồi một lớp tuyến tính ra một logit, tổng 138 817 tham số, chưa bằng một nửa G. D không có sigmoid ở cuối vì nhóm dùng BCE-with-logits cho ổn định số học.

**[19]** Mỗi batch, VAE chỉ có một cập nhật: mã hóa, lấy mẫu qua reparameterization, tính BCE cộng KL. GAN có hai cập nhật ngược chiều: cập nhật D để phân biệt thật và giả, rồi cập nhật G để đánh lừa D. Chính việc luân phiên này làm GAN dễ dao động hơn. Xin mời em Nghĩa.

**[20]** *(em Nghĩa)* Siêu tham số được đặt trước mọi lượt chạy, theo bài gốc: AE và VAE dùng Adam mặc định với tốc độ học 10 mũ trừ 3; GAN dùng 2 nhân 10 mũ trừ 4 và β1 bằng 0,5 như bài DCGAN; batch 128, 30 epoch. Tập test chỉ dùng để báo cáo, không dùng để chọn.

**[21]** Để trả lời câu hỏi đổi siêu tham số thì sao, nhóm thiết kế khảo sát 104 lượt chia cho bốn người: mỗi biến thể đổi đúng một thứ so với cấu hình gốc, chạy ba seed và chọn theo tập kiểm định 5 000 ảnh. Lần chạy thử cho thấy SGD với tốc độ 10 mũ trừ 2 phân kỳ ngay epoch đầu, vì hàm mất mát cộng trên 784 pixel. Khảo sát này đang chạy trên tài khoản của từng người; hạn chế là cách đổi từng tham số không thấy được tương tác giữa chúng. Em xin mời chị Tươi.

**[22]** *(chị Tươi)* Ngoài FID, nhóm dùng năm thước đo: FD-MNIST trên bộ phân loại có độ chính xác test 0,9888; histogram nhãn để phát hiện mode collapse; độ tin cậy dọc đường nội suy; cond_acc cho mô hình có nhãn; và AUROC cho phát hiện bất thường. Xin mời em Nghĩa.

**[23]** *(em Nghĩa)* Bảng này là kế hoạch thí nghiệm: E1 khảo sát chiều ẩn, E2 nội suy, E3 so sánh ba họ, E4 bốn biến thể GAN, E5 đến E8 là phần mở rộng. Cả 59 lượt theo kế hoạch đã chạy xong trên GPU Tesla T4 với PyTorch 2.11, chế độ tất định, không lượt nào hỏng.

**[24]** Đề yêu cầu cùng mã, cùng seed thì cùng con số. Các lượt chạy lại ở tài khoản Kaggle khác đều trùng số; chỉ một giá trị FID lệch ở chữ số thứ chín. Em xin mời anh Long.

---

## Chương 3. Thí nghiệm, phân tích và thảo luận

**[25]** *(anh Long)* Chương 3: thí nghiệm, phân tích và thảo luận. Phần 3.1 trình bày kết quả từng thí nghiệm, phần 3.2 giải thích vì sao có các kết quả đó và nêu hạn chế.

**[26]** Sai số tái tạo của AE giảm đều khi tăng chiều ẩn, từ 0,0405 ở z bằng 2 xuống 0,000928 ở z bằng 128. VAE giảm tới z bằng 32 rồi dừng ở khoảng 0,006. Ở z bằng 128, VAE chỉ dùng khoảng 31 chiều. Ở z bằng 2, hai mô hình bằng nhau trong nhiễu.

**[27]** Ảnh sinh theo z: AE ở z bằng 128 sinh ra nét rời, không thành chữ số, còn VAE vẫn ra chữ số. Nhóm suy luận Gaussian khớp lên mã 128 chiều của AE phủ cả vùng decoder chưa thấy, còn VAE ép mã về phân phối chuẩn.

**[28]** Đây là mã 2 chiều của 5 000 ảnh test, tô theo chữ số. Một số chữ số như 0, 1 và 7 thành cụm rõ, vùng giữa thì chồng lên nhau. Mã của VAE nằm gọn quanh gốc hơn mã của AE, đúng như số hạng KL kéo mã về phân phối chuẩn.

**[29]** Nội suy giữa hai chữ số: độ tin cậy trung bình của VAE là 0,953, của AE là 0,948, chênh lệch nằm trong độ lệch giữa các seed. Điểm thấp nhất giữa đường của VAE còn thấp hơn, 0,631 so với 0,724. Vì vậy nhóm không kết luận VAE nội suy mượt hơn AE. Em xin mời chị Tươi.

**[30]** *(chị Tươi)* Ở z bằng 32, GAN có FID 12,2, VAE 38,2, AE 69,6, trung bình ba seed; FD-MNIST xếp cùng thứ tự. Hình bên phải là bốn biến thể GAN: bỏ BatchNorm làm FID tăng lên 25,7, khoảng 2,1 lần baseline; hai biến thể còn lại nằm trong nhiễu.

**[31]** Lưới ảnh ở cùng epoch 30 và cùng nhiễu: GAN nét nhất, VAE ra chữ số nhưng mờ, nhiều ảnh của AE không ra chữ số rõ. Hình khớp với thứ tự FID. Em xin mời anh Tân.

**[32]** *(anh Tân)* Không lượt nào trong 12 lượt GAN bị hỏng. Đường loss cho thấy khi D học nhanh, loss của D thấp và loss của G cao, tức D thắng thế.

**[33]** Về mode collapse: cả bốn biến thể đều sinh đủ 10 chữ số. Ở baseline, tỉ lệ mỗi lớp từ 7,8% đến 13,3%; bỏ BatchNorm lệch hơn, từ 6,5% đến 14,8%. Bộ phân loại có sai số riêng nên nhóm xem thêm lưới ảnh. Em xin mời chị Tươi.

**[34]** *(chị Tươi)* Khi đổi bộ dữ liệu, GAN vẫn có FID thấp nhất: 22,6 trên Fashion-MNIST và 92,5 trên CelebA. Điều đáng chú ý là trên Fashion-MNIST, FID cho VAE tốt hơn AE, còn thước đo trên bộ phân loại Fashion-MNIST lại cho AE tốt hơn VAE, nên nhóm báo cáo cả hai. Ảnh CelebA do mô hình sinh ở slide tiếp theo.

**[35]** Ảnh CelebA 64 nhân 64 do mô hình sinh, không phải ảnh dữ liệu: VAE cho khuôn mặt cân đối nhưng mờ, DCGAN rõ tóc và mắt hơn nhưng nhiều mặt lệch. FID 119 và 92,5, một seed, 20 epoch.

**[36]** Phát hiện bất thường: AE huấn luyện trên chín chữ số, chữ số còn lại là bất thường. AUROC trung bình 0,704, nhưng chữ số 1 chỉ 0,109, dưới mức đoán ngẫu nhiên: chữ số lạ đơn giản lại được tái tạo tốt hơn chữ số quen.

**[37]** Với mô hình có nhãn, CGAN sinh đúng chữ số được yêu cầu ở 99,25% ảnh, CVAE ở 96,72%. Mỗi hàng của lưới là một chữ số. Em xin mời anh Long.

**[38]** *(anh Long)* Vì sao AE tái tạo tốt hơn VAE từ z bằng 32? Tách âm ELBO thành hai phần: KL tăng theo z rồi dừng quanh 26 nat ở z bằng 32 và 128, BCE cũng không giảm thêm. Nhóm suy luận KL đặt một ngân sách thông tin cho mã; khảo sát β trong E9 sẽ kiểm điều này.

**[39]** Hệ quả là ở z bằng 128, VAE chỉ dùng khoảng 31 chiều, các chiều còn lại sập về prior.

**[40]** Vì sao nội suy của VAE không tốt hơn AE? Bộ phân loại chấm từng bước: độ tin cậy tụt còn khoảng 0,85 ở giữa đường với cả hai mô hình, và điểm thấp nhất của VAE thấp hơn AE ở cả ba seed. Nhóm suy luận hai lý do: decoder của VAE học trung bình trên một vùng mã nên ở giữa hai lớp trả về nét trung bình, và trung điểm của hai mã ngẫu nhiên có chuẩn chỉ khoảng một nửa mã điển hình, rơi vào vùng decoder ít gặp. Cả hai chưa được kiểm bằng nội suy cầu. Em xin mời chị Tươi.

**[41]** *(chị Tươi)* Vì sao GAN có FID thấp nhất? Decoder của AE và VAE học bằng BCE trên từng pixel, nên với mỗi mã nó trả về ảnh trung bình, và ảnh trung bình thì mờ. GAN không có hàm tái tạo: D phân biệt được ảnh mờ với ảnh thật nên G buộc phải chọn một nét cụ thể. AE còn chịu thêm lỗi lấy mẫu, vì mã của AE có cụm rời và đuôi dài, không giống Gaussian. Đây là suy luận của nhóm, phù hợp với thứ tự FID nhưng chưa kiểm riêng từng cơ chế. Em xin mời anh Tân.

**[42]** *(anh Tân)* Vì sao bỏ BatchNorm làm FID tăng? BatchNorm giữ thang kích hoạt ổn định theo batch; bỏ nó thì giai đoạn đầu dao động mạnh hơn. Cái giá của bỏ BatchNorm thấy rõ theo thời gian: ảnh epoch 1 có sọc ngang, đến epoch 10 mới thành chữ số rõ, trong khi baseline đã ra chữ số ở epoch 5. Nhóm chưa tách riêng BatchNorm ở G và ở D. Xin mời em Nghĩa.

**[43]** *(em Nghĩa)* Nhóm nêu rõ bốn hạn chế. Mỗi cấu hình mới có ba seed, nên các chênh lệch cỡ một độ lệch chuẩn không đủ để kết luận. FID dùng Inception của torchvision nên chỉ so sánh trong bài. Ngân sách cố định 30 epoch, siêu tham số không chọn lại cho từng mô hình. Và histogram nhãn phụ thuộc sai số của bộ phân loại.

---

## Chương 4. Kết luận và hướng phát triển

**[44]** *(em Nghĩa)* Chương 4: kết luận và hướng phát triển. Phần cuối đối chiếu năm mục tiêu và nêu hướng phát triển.

**[45]** Bốn trên năm mục tiêu đạt. M1 không đạt vì ở z bằng 2 AE và VAE bằng nhau. M3 đạt theo định nghĩa nhưng chênh lệch nằm trong nhiễu. Hạn chế lớn nhất là mới ba seed mỗi cấu hình.

**[46]** Từ chính các kết quả này, nhóm đề xuất năm hướng, tất cả chưa làm. Mỗi hướng xuất phát từ một con số đo được.

---

## Tài liệu tham khảo và kết thúc

**[47 đến 50]** Tài liệu tham khảo, chỉ lướt qua.

**[51]** Nhóm em xin cảm ơn thầy và các bạn, và xin nhận câu hỏi.

---

## Phụ lục (chỉ mở khi được hỏi)

Slide 52 là mục lục phụ lục, bấm vào từng dòng để tới slide. Người trả lời là người phụ trách phần đó.

**[53]** *(anh Long)* Đây là đường học trên tập kiểm định. AE ở mọi z vẫn đang giảm: từ epoch 20 đến 30, ở z bằng 32 còn giảm 4,2%. VAE chỉ giảm 0,3%, và đường z bằng 32 trùng với z bằng 128.

**[54]** *(anh Long)* Nhìn trực tiếp đường nội suy: ở giữa đường, AE thường cho nét của cả hai chữ số chồng lên nhau, VAE mờ hơn nhưng liền nét.

**[55]** *(chị Tươi)* Cùng một nhiễu qua các epoch: AE và VAE đã gần như định hình sau epoch 1 và chỉ nét dần, còn GAN cần khoảng 5 epoch mới ra chữ số, vì G chỉ học qua phản hồi của D, mà D cũng đang học.

**[56]** *(anh Tân)* Loss theo epoch: không biến thể nào về mức cân bằng 2 log 2. Bỏ BatchNorm thì ngay epoch 1 loss của D chỉ 0,23, tức D thắng thế ngay từ đầu; tốc độ học của D bằng 10 mũ trừ 3 làm loss của G cao nhất ở 29 trên 30 epoch.

**[57]** *(anh Tân)* Bốn biến thể ở epoch 30: bằng mắt khó phân biệt baseline, tốc độ học 10 mũ trừ 3 và nhãn 0,9, khớp với việc FID của ba biến thể này nằm trong nhiễu.

**[58]** *(em Nghĩa)* Ảnh Fashion-MNIST: VAE đúng dáng áo, quần, giày nhưng mất vân vải, AE nhiều hình méo, GAN giữ nhiều chi tiết hơn.

**[59]** *(em Nghĩa)* Đây là chỗ hai thước đo xếp ngược nhau: FID cho VAE tốt hơn AE, còn FD trên bộ phân loại Fashion-MNIST cho AE tốt hơn VAE. Nhóm suy luận Inception nhạy với độ nét, còn bộ phân loại nhạy với việc ảnh thuộc rõ một lớp; GAN tốt nhất trên cả hai.

**[60]** *(chị Tươi)* Với phát hiện bất thường, mô hình bỏ chữ số 1 có sai số kiểm định cao nhất ở 27 trên 30 epoch, trong khi chữ số 1 lại có AUROC thấp nhất.

**[61]** *(chị Tươi)* Mô hình có nhãn học đúng lớp rất sớm: ngay epoch 1 phần lớn các hàng đã đúng chữ số yêu cầu, các epoch sau chủ yếu làm nét đẹp hơn.

**[62]** *(anh Tân)* Trong thực tế, khi D thắng thế, D của G(z) gần 0 và gradient của hàm gốc gần như tắt. Arjovsky và Bottou chỉ ra điều này xảy ra khi hai phân phối gần như rời nhau. Vì vậy nhóm dùng loss không bão hòa: G cực tiểu âm log D của G(z), trong mã là BCE với nhãn 1.

**[63]** *(anh Long)* Đây là sơ đồ từng lớp vẽ bằng draw.io; kích thước và số tham số trong hình do mã chạy thử chính các lớp, không gõ tay. Encoder có hai lớp tích chập 4 nhân 4 bước 2 đưa ảnh 28 về 14 rồi 7, làm phẳng thành 3 136 chiều, rồi một lớp tuyến tính ra μ. VAE thêm một đầu cho log σ bình phương, nên encoder của VAE có khoảng 234 nghìn tham số so với 134 nghìn của AE. Decoder đi ngược lại, có 339 521 tham số, phần lớn nằm ở lớp tuyến tính đầu tiên và lớp tích chập chuyển vị thứ nhất.

**[64]** *(chị Tươi)* Sơ đồ này cho thấy FID và FD-MNIST dùng chung công thức Fréchet, chỉ khác bộ trích đặc trưng: Inception-v3 cho 2 048 chiều, bộ phân loại của nhóm cho 128 chiều. Mọi mô hình dùng cùng 10 000 ảnh sinh với cùng seed nhiễu 777, còn thống kê ảnh thật tính một lần trên 10 000 ảnh test rồi lưu lại.

**[65]** *(chị Tươi)* Sơ đồ này cho thấy cách đưa nhãn vào mô hình có điều kiện. CVAE ghép 10 kênh nhãn vào ảnh ở encoder và ghép one-hot vào z ở decoder. CGAN ghép one-hot vào z ở G, và ghép 10 kênh nhãn vào ảnh ở D. Hàm mất mát giữ nguyên như bản không điều kiện.

**[66]** *(em Nghĩa)* Sơ đồ lớp: AE và VAE chứa Encoder và Decoder, Generator dùng lại Decoder, CVAE kế thừa VAE.

**[67]** *(em Nghĩa)* Một lệnh chạy ghi một dòng nhật ký; merge_logs gộp nhật ký bốn người và từ chối khi hai lần chạy lệch số; make_tables sinh bảng, báo cáo và slide đọc lại từ đó.

**[68]** *(em Nghĩa)* Hướng thứ nhất kiểm giải thích "KL giới hạn thông tin" bằng β-VAE và KL annealing, đo chiều hoạt động và sai số. Cùng lúc thay nội suy tuyến tính bằng nội suy cầu, vì trung điểm của hai mã ngẫu nhiên chỉ dài khoảng căn của d chia 2, lệch khỏi vùng decoder đã học.

**[69]** *(em Nghĩa)* Hướng thứ hai đưa họ mô hình hiện đại vào cùng phép so sánh: dùng chính decoder này làm mạng khử nhiễu cho diffusion hoặc flow, cùng 30 epoch và ba seed.

**[70]** *(em Nghĩa)* Hướng thứ ba đo lại bằng precision và recall để tách độ nét khỏi độ phủ, và chấm bất thường bằng điểm có hiệu chỉnh theo độ phức tạp của ảnh, để kiểm trường hợp chữ số 1.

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
