# Kịch bản bảo vệ bài tập lớn, Đề tài 9 (nhóm 4 người)

*Phần chính khoảng 25 phút nếu nói khoảng 140 từ mỗi phút, còn lại để hỏi đáp. Số trong ngoặc vuông là số slide trong `Slide_bao_ve.pdf` (54 slide: 49 slide chính, 5 slide phụ lục). Bộ slide đi đúng bốn chương của báo cáo: chương 1 slide 4 đến 8, chương 2 slide 9 đến 22, chương 3 slide 23 đến 41 (mục 3.3 đợt thí nghiệm thứ hai: slide 34 đến 41), chương 4 slide 42 đến 45. Tiêu đề slide ghi số mục của báo cáo và chủ đề; câu kết luận nằm ngay dưới. Slide 2 (mục lục) và chữ ở chân mỗi slide bấm được. Từ slide 50 là phụ lục, chỉ mở khi thầy hỏi. Mọi con số đọc từ `nhat_ky_thi_nghiem.csv`. Hướng phát triển ở slide 45 là đề xuất, chưa làm.*

| Người nói | Phần phụ trách | Slide | Thời lượng |
|---|---|---|---|
| **Trương Tuấn Nghĩa** | Mở đầu, tổng quan, chương 1; mục 3.3 (đợt thí nghiệm thứ hai, E10 đến E15); chương 4 và kết thúc | 1 đến 8, 34 đến 49 | khoảng 10 phút |
| **Trần Hoàng Long** | Kiến trúc CVAE, CGAN, mã nguồn, luồng chạy, nhật ký; kết quả E1, E2 | 19 đến 26 | khoảng 4 phút |
| **Đào Duy Tân** | Chương 2 từ lý thuyết đến tối ưu: ba họ, hàm mất mát, FID, dữ liệu, đầu vào và đầu ra, kiến trúc, tối ưu | 9 đến 18 | khoảng 7 phút |
| **Nguyễn Thu Tươi** | So sánh ba họ (E3), biến thể GAN (E4), mở rộng E5 đến E8, phân tích vì sao, hạn chế | 27 đến 33 | khoảng 4 phút |

Thứ tự nói: em Nghĩa [1 đến 8], anh Tân [9 đến 18], anh Long [19 đến 26], chị Tươi [27 đến 33], em Nghĩa [34 đến 49]. Mỗi người nói một khối slide liền, chỉ đổi người 4 lần.

**Kiểm tra chéo.** Slide do người khác làm thì người làm đọc lại lời nói của người trình bày trước buổi bảo vệ và trả lời nếu thầy hỏi phần đó:

- Đào Duy Tân nói slide 10, 14 đến 16, Trần Hoàng Long (người làm) kiểm tra.
- Đào Duy Tân nói slide 13, Nguyễn Thu Tươi (người làm) kiểm tra.
- Trần Hoàng Long nói slide 19, Nguyễn Thu Tươi (người làm) kiểm tra.
- Trần Hoàng Long nói slide 20 đến 22, Trương Tuấn Nghĩa (người làm) kiểm tra.
- Nguyễn Thu Tươi nói slide 29, 32, Đào Duy Tân (người làm) kiểm tra.
- Nguyễn Thu Tươi nói slide 33, Trương Tuấn Nghĩa (người làm) kiểm tra.

**[1]** *(em Nghĩa)* Em chào thầy và các bạn. Nhóm em gồm bốn thành viên, trình bày Đề tài 9: so sánh ba họ mô hình sinh ảnh là autoencoder, VAE và DCGAN.

**[2]** Bài trình bày đi đúng bốn chương của báo cáo: giới thiệu và mục tiêu, cơ sở lý thuyết và phương pháp, thí nghiệm và thảo luận, kết luận. Ảnh bổ sung và khảo sát siêu tham số để ở phụ lục, nhóm mở khi thầy hỏi.

**[3]** Đây là toàn bộ bài trong một slide. Báo cáo trả lời bốn câu hỏi: chiều ẩn ảnh hưởng thế nào tới AE và VAE, ba họ xếp hạng ra sao về chất lượng ảnh, thành phần nào của DCGAN quan trọng, và các kết luận đó có vững không khi tăng seed, khi so ở cùng chi phí, khi cố ý làm GAN hỏng. Cột phải là câu trả lời có số đo; các chương sau là bằng chứng.

---

## Chương 1. Giới thiệu và mục tiêu đo được

**[4]** *(em Nghĩa)* Chương 1: giới thiệu và mục tiêu đo được. Phần này nêu vì sao chọn đề tài, ai làm gì và năm mục tiêu đo được.

**[5]** Vì sao năm 2026 vẫn học ba mô hình ra đời từ năm 2014? Vì ý tưởng gốc của chúng vẫn nằm trong mô hình sinh hiện nay: diffusion dùng một dạng ELBO, rectified flow biến nhiễu thành ảnh như một decoder, FID vẫn là thước đo chuẩn. Câu hỏi của nhóm: cùng decoder, cùng dữ liệu, cùng ngân sách thì hàm mục tiêu nào cho ảnh tốt hơn, và vì sao. MNIST cho phép giữ cố định mọi thứ khác và chạy đủ ba seed cho mọi cấu hình.

**[6]** Slide này đặt ba họ mô hình của nhóm vào lộ trình phát triển, mỗi họ một làn. Làn autoencoder bắt đầu từ deep autoencoder của Hinton năm 2006. Làn VAE bắt đầu năm 2014 với ELBO của Kingma và Welling, cùng năm có CVAE. Làn GAN cũng bắt đầu năm 2014 với trò chơi minimax của Goodfellow, tiếp theo là CGAN và DCGAN năm 2016. Các chấm đỏ có dấu tích là phần nhóm cài đặt hoặc dùng: AE, VAE, CVAE, GAN, CGAN, DCGAN, nhãn thật 0,9 trong E4 và thước đo FID. Các mốc còn lại là hướng phát triển, như β-VAE, VQ-VAE, WGAN, StyleGAN. Làn thứ ba cho thấy ý tưởng của ba họ vẫn có trong mô hình hiện đại: diffusion huấn luyện bằng một dạng ELBO, còn latent diffusion nén ảnh vào không gian ẩn giống VQ-VAE.

**[7]** Cột thứ hai là phần mỗi người làm: anh Long làm AE và VAE, anh Tân làm DCGAN, chị Tươi làm phần đo chất lượng và mở rộng, em làm bộ chạy, nhật ký, biên tập và đợt thí nghiệm thứ hai E10 đến E15. Khi trình bày, mỗi người nói một khối slide liền để mạch ý không đứt: em mở đầu, anh Tân nói chương 2 từ lý thuyết đến tối ưu, anh Long nói mã nguồn, nhật ký và kết quả AE, VAE, chị Tươi nói phần so sánh, mở rộng, phân tích và hạn chế, em trình bày đợt thí nghiệm thứ hai rồi kết luận. Slide nào người nói không trực tiếp làm thì người làm đã kiểm tra lời nói và sẽ trả lời nếu thầy hỏi phần đó. Mọi số trong báo cáo và slide đọc từ nhật ký thí nghiệm.

**[8]** Trước khi chạy, nhóm đặt năm mục tiêu đo được, M1 đến M5. Mỗi mục so trung bình ba seed, và đạt hay không do mã tính từ nhật ký. Em xin mời anh Tân.

---

## Chương 2. Cơ sở lý thuyết, dữ liệu và phương pháp

**[9]** *(anh Tân)* Chương 2: cơ sở lý thuyết, dữ liệu và phương pháp. Phần này gồm lý thuyết và hàm mất mát của ba họ, cách đo, dữ liệu, đầu vào và đầu ra, kiến trúc, cách tối ưu, mã nguồn, luồng chạy và nhật ký.

**[10]** *[người làm: anh Long, đã kiểm tra chéo]* Autoencoder nén ảnh thành mã z rồi dựng lại, hàm mất mát là BCE. AE không có phân phối trên z, nên muốn sinh ảnh phải khớp một Gaussian lên mã huấn luyện. VAE cộng thêm KL giữa posterior xấp xỉ và phân phối chuẩn: tổng này bằng âm ELBO, một cận dưới của log-likelihood. Phép đổi biến z bằng μ cộng σ nhân ε cho gradient đi qua phép lấy mẫu. Cái giá là KL giới hạn lượng thông tin mã giữ về ảnh, điều kết quả E1 sẽ cho thấy.

**[11]** GAN là trò chơi giữa bộ sinh G và bộ phân biệt D. Với G cố định, D tối ưu có dạng như dòng hai, và G tối ưu khi phân phối sinh trùng dữ liệu. Khi D thắng thế, gradient của hàm gốc tắt dần, nên G dùng loss không bão hòa. DCGAN thêm BatchNorm, LeakyReLU 0,2 ở D và Adam 2 nhân 10 mũ trừ 4, β1 bằng 0,5; biến thể bỏ BatchNorm trong E4 kiểm trực tiếp vai trò này.

**[12]** Bảng gom hàm mất mát của cả ba họ. AE chỉ có BCE giữa ảnh dựng lại và ảnh gốc, cộng trên 784 pixel. VAE cộng thêm KL với phân phối chuẩn, tổng là âm ELBO, trọng số KL bằng 1. Với GAN, D học phân biệt ảnh thật với ảnh giả bằng BCE; G dùng dạng âm log D để không bão hòa khi D thắng. Hình dưới là loss thật của nhóm theo epoch, trung bình ba seed ở z bằng 32: BCE của AE giảm từ khoảng 101 xuống 54 nat mỗi ảnh; ở VAE, KL đứng quanh 26 nat; với DCGAN, loss của D và G đi ngang chứ không về mức cân bằng lý thuyết, đường chấm. CVAE và CGAN giữ nguyên các hàm này, chỉ ghép thêm nhãn.

**[13]** *[người làm: chị Tươi, đã kiểm tra chéo]* Sơ đồ này cho thấy FID và FD-MNIST dùng chung công thức Fréchet, chỉ khác bộ trích đặc trưng: Inception-v3 cho 2 048 chiều, bộ phân loại của nhóm cho 128 chiều. Mọi mô hình dùng cùng 10 000 ảnh sinh với cùng seed nhiễu 777, còn thống kê ảnh thật tính một lần trên 10 000 ảnh test rồi lưu lại. Bộ phân loại bên trái còn dùng để đếm nhãn ảnh sinh, tức phát hiện mode collapse, để đo cond_acc của mô hình có nhãn và độ tin cậy dọc đường nội suy.

**[14]** *[người làm: anh Long, đã kiểm tra chéo]* Dữ liệu chính là MNIST: 60 000 ảnh huấn luyện, nhóm tách cố định 55 000 để học và 5 000 để kiểm định; 10 000 ảnh test chỉ mở để báo cáo. Ảnh xám 28 nhân 28, giá trị từ 0 đến 1, mười lớp. Fashion-MNIST cùng khổ nhưng có vân vải và chi tiết nhỏ, dùng ở E5 để kiểm kết luận khi dữ liệu khó hơn. CelebA 64 nhân 64 là ảnh mặt người màu, chạy một seed ở E6. Mọi cấu hình trên MNIST chạy ba seed 0, 1 và 2.

**[15]** *[người làm: anh Long, đã kiểm tra chéo]* Slide này mô tả rõ đầu vào và đầu ra của nhóm. Đầu vào là ảnh 28 nhân 28 giá trị từ 0 đến 1; với GAN nhóm đổi sang khoảng âm 1 đến 1 cho khớp tanh. Bộ sinh nhận nhiễu z 32 chiều; mô hình có nhãn nhận thêm one-hot của chữ số. Sau 30 epoch, mỗi mô hình sinh 10 000 ảnh; bên phải là hàng ảnh đầu tiên của AE, VAE và GAN. Bảng dưới ghi đầu vào, đầu ra và số tham số từng mô hình. Mỗi lượt chạy ghi ra checkpoint, lịch sử loss, ảnh mẫu theo epoch và một dòng nhật ký.

**[16]** *[người làm: anh Long, đã kiểm tra chéo]* Cả ba họ dùng chung một decoder, nên khác biệt giữa chúng chỉ đến từ hàm mục tiêu. Đây là sơ đồ từng lớp vẽ bằng draw.io; kích thước và số tham số trong hình do mã chạy thử chính các lớp, không gõ tay. Encoder có hai lớp tích chập 4 nhân 4 bước 2 đưa ảnh 28 về 14 rồi 7, làm phẳng thành 3 136 chiều, rồi một lớp tuyến tính ra μ. VAE thêm một đầu cho log σ bình phương, nên encoder của VAE có khoảng 234 nghìn tham số so với 134 nghìn của AE. Decoder đi ngược lại, có 339 521 tham số, phần lớn nằm ở lớp tuyến tính đầu tiên và lớp tích chập chuyển vị thứ nhất. Decoder này được dùng lại nguyên vẹn làm bộ sinh G của DCGAN.

**[17]** Bộ sinh G chính là decoder vừa rồi cộng tanh, để ảnh sinh nằm trong khoảng âm 1 đến 1; ảnh thật cũng được đưa về khoảng này. D có hai lớp tích chập với LeakyReLU 0,2, BatchNorm ở lớp thứ hai, rồi một lớp tuyến tính ra một logit, tổng 138 817 tham số, chưa bằng một nửa G. D không có sigmoid ở cuối vì nhóm dùng BCE-with-logits cho ổn định số học.

**[18]** Cả ba họ dùng Adam, batch 128, 30 epoch. AE và VAE dùng tốc độ học mặc định 10 mũ trừ 3. GAN dùng 2 nhân 10 mũ trừ 4 và β1 bằng 0,5 theo bài DCGAN, vì tốc độ học 10 mũ trừ 3 quá lớn và β1 bằng 0,9 làm huấn luyện dao động. Hình dưới là số đo thật của biến thể E4 tăng tốc độ học của D lên 10 mũ trừ 3, trung bình ba seed: loss của D thấp hơn, tức D thắng thế; loss của G cao hơn baseline ở cả 30 epoch; FID tăng từ 12,2 lên 13,1. Em xin mời anh Long.

**[19]** *(anh Long)* *[người làm: chị Tươi, đã kiểm tra chéo]* Sơ đồ này cho thấy cách đưa nhãn vào mô hình có điều kiện. CVAE ghép 10 kênh nhãn vào ảnh ở encoder và ghép one-hot vào z ở decoder. CGAN ghép one-hot vào z ở G, và ghép 10 kênh nhãn vào ảnh ở D. Hàm mất mát giữ nguyên như bản không điều kiện.

**[20]** *[người làm: em Nghĩa, đã kiểm tra chéo]* Đây là sơ đồ lớp của mã nguồn. Hai khối dùng chung là Encoder và Decoder. AE và VAE đều ghép một Encoder với một Decoder; VAE có thêm hàm reparameterize. Generator của DCGAN dùng lại đúng lớp Decoder rồi cộng tanh, Discriminator là một lớp riêng. CVAE kế thừa VAE, chỉ đổi số kênh vào của encoder và số chiều vào của decoder. Bộ phân loại và lớp trích đặc trưng Inception phục vụ phần đo. Hàm build_model tạo AE, VAE hoặc CVAE theo tên, còn init_weights khởi tạo G và D theo DCGAN.

**[21]** *[người làm: em Nghĩa, đã kiểm tra chéo]* Sơ đồ này đi từ một lệnh chạy tới bảng trong báo cáo, qua ba bước. Một, huấn luyện trên GPU Kaggle: file kế hoạch có 163 dòng, gồm 59 lượt chính và 104 lượt khảo sát; mỗi lượt đặt seed, bật chế độ tất định và ghi một dòng nhật ký. Hai, đo: mỗi mô hình sinh 10 000 ảnh với seed 777 rồi tính FID, FD-MNIST, histogram nhãn và cond_acc. Ba, tổng hợp: gộp nhật ký của bốn người, tính trung bình và độ lệch chuẩn ba seed, sinh bảng cho báo cáo và slide. Cả 59 lượt chính đã xong, không lượt nào hỏng; bảy lượt chạy lại ở tài khoản khác cho đúng cùng số.

**[22]** *[người làm: em Nghĩa, đã kiểm tra chéo]* Mỗi lượt huấn luyện hoặc đo ghi một dòng vào nhật ký, tổng cộng 132 dòng, 26 cột, không lượt nào hỏng, khoảng 3,9 giờ GPU Tesla T4. Biểu đồ trái là thời gian mỗi lượt huấn luyện: AE và VAE khoảng 100 giây, DCGAN khoảng 220 giây vì mỗi batch có hai cập nhật, DCGAN trên CelebA 64 nhân 64 lâu nhất, khoảng 520 đến 580 giây. Bên phải là vài dòng trích từ nhật ký: dòng huấn luyện ghi thời gian, dòng đo ghi FID; ví dụ bỏ BatchNorm cho FID 26, gấp đôi baseline 13.

---

## Chương 3. Thí nghiệm, phân tích và thảo luận

**[23]** *(anh Long)* Chương 3: thí nghiệm, phân tích và thảo luận. Mục 3.1 trình bày kết quả từng thí nghiệm, mục 3.2 giải thích vì sao và nêu hạn chế.

**[24]** Sai số tái tạo của AE giảm đều khi tăng chiều ẩn, từ 0,0405 ở z bằng 2 xuống 0,000928 ở z bằng 128. VAE giảm tới z bằng 32 rồi dừng ở khoảng 0,006. Ở z bằng 128, VAE chỉ dùng khoảng 31 chiều. Ở z bằng 2, hai mô hình bằng nhau trong nhiễu.

**[25]** Vì sao VAE dừng giảm sai số? Cột trái: KL tăng theo z rồi dừng quanh 26 nat ở z bằng 32 và 128. Cột giữa: ở z bằng 128, VAE chỉ dùng khoảng 31 chiều, các chiều còn lại sập về prior. Nhóm suy luận KL đặt một ngân sách thông tin cho mã. Cột phải là chi phí: một lượt GAN mất khoảng 225 giây, gấp hơn hai lần AE và VAE, vì mỗi batch có hai lần cập nhật.

**[26]** Nội suy giữa hai chữ số: độ tin cậy trung bình của VAE là 0,953, của AE là 0,948, chênh lệch nằm trong độ lệch giữa các seed. Điểm thấp nhất giữa đường của VAE còn thấp hơn, 0,631 so với 0,724. Vì vậy nhóm không kết luận VAE nội suy mượt hơn AE. Em xin mời chị Tươi.

**[27]** *(chị Tươi)* Ở z bằng 32, GAN có FID 12,2, VAE 38,2, AE 69,6, trung bình ba seed; FD-MNIST xếp cùng thứ tự. Hình bên phải là bốn biến thể GAN: bỏ BatchNorm làm FID tăng lên 25,7, khoảng 2,1 lần baseline; hai biến thể còn lại nằm trong nhiễu.

**[28]** Lưới ảnh ở cùng epoch 30 và cùng nhiễu: GAN nét nhất, VAE ra chữ số nhưng mờ, nhiều ảnh của AE không ra chữ số rõ. Hình khớp với thứ tự FID.

**[29]** *[người làm: anh Tân, đã kiểm tra chéo]* Bốn biến thể GAN, mỗi biến thể ba seed: không lượt nào trong 12 lượt bị hỏng, và cả 12 lượt đều sinh đủ 10 chữ số, nên không thấy mode collapse. Hình cho thấy cái giá của bỏ BatchNorm theo thời gian, với cùng một nhiễu: hàng trên là baseline, đã ra chữ số ở epoch 5; hàng dưới bỏ BatchNorm, epoch 1 có sọc ngang, epoch 5 còn méo, đến epoch 10 mới thành chữ số rõ. FID cuối của biến thể này gấp 2,1 lần baseline.

**[30]** Phần mở rộng kiểm xem kết luận có giữ khi đổi dữ liệu. Ảnh Fashion-MNIST: VAE đúng dáng áo, quần, giày nhưng mất vân vải, AE nhiều hình méo, GAN giữ nhiều chi tiết hơn. FID trên Fashion-MNIST: GAN 22,6, VAE 70,7, AE 86,6, cùng thứ tự như trên MNIST. Riêng thước đo trên bộ phân loại Fashion-MNIST lại xếp AE tốt hơn VAE, nên nhóm báo cáo cả hai. Trên CelebA, GAN cũng có FID thấp hơn VAE; ảnh ở phụ lục.

**[31]** Phát hiện bất thường: AE huấn luyện trên chín chữ số, chữ số còn lại là bất thường. AUROC trung bình 0,704, nhưng chữ số 1 chỉ 0,109, dưới mức đoán ngẫu nhiên: chữ số lạ đơn giản lại được tái tạo tốt hơn chữ số quen. Hình phải là mô hình có nhãn, CVAE bên trái, CGAN bên phải, mỗi hàng một chữ số yêu cầu: CGAN sinh đúng chữ số ở 99,25% ảnh, CVAE ở 96,72%.

**[32]** *[người làm: anh Tân, đã kiểm tra chéo]* Bảng gom bốn giải thích. Một, KL dừng quanh 26 nat và VAE chỉ dùng 31 trên 128 chiều, nên KL giới hạn thông tin mã. Hai, ảnh giữa đường nội suy của VAE mờ vì decoder trả về nét trung bình, và điểm giữa đường có chuẩn nhỏ hơn mã điển hình. Ba, AE và VAE học bằng BCE từng pixel nên ra ảnh trung bình, còn D của GAN phạt ảnh mờ. Bốn, bỏ BatchNorm làm mất cơ chế giữ thang kích hoạt, ảnh epoch 1 có sọc. Giải thích thứ nhất đã được kiểm bằng E10 ở mục 3.3; ba giải thích còn lại vẫn là suy luận của nhóm.

**[33]** *[người làm: em Nghĩa, đã kiểm tra chéo]* Nhóm nêu rõ bốn hạn chế. Mỗi cấu hình mới có ba seed, nên chênh lệch cỡ một độ lệch chuẩn không đủ để kết luận. FID dùng Inception của torchvision nên chỉ so sánh trong bài. Ngân sách cố định 30 epoch, siêu tham số không chọn lại cho từng mô hình. Histogram nhãn phụ thuộc sai số của bộ phân loại. Ba hạn chế đầu được kiểm lại ở đợt thí nghiệm thứ hai. Xin mời em Nghĩa.

### Mục 3.3. Đợt thí nghiệm thứ hai (E10 đến E15)

**[34]** *(em Nghĩa)* Sau đợt một còn bốn điểm bỏ ngỏ: giải thích về KL của VAE chưa được kiểm, so sánh chính mới có ba seed, ba họ được so ở cùng số epoch chứ không cùng chi phí, và chưa lượt GAN nào hỏng nên chưa có bằng chứng cho phần khó khăn của GAN. Em thiết kế sáu thí nghiệm để trả lời bốn điểm này, viết thiết kế và ngưỡng đánh dấu "hỏng" trước khi chạy. Cả 163 lượt huấn luyện và 268 lần đo đều chạy xong trên Kaggle. Mã mới vẫn tái lập đúng kết quả cũ: FID của E1 và E4 lệch nhau nhiều nhất khoảng 1,9 nhân 10 mũ trừ 6.

**[35]** E10 là β-VAE: đổi trọng số của KL từ 0,1 đến 4, năm seed ở z bằng 32 và ba seed ở z bằng 128. Hình trái là đường rate–distortion: β tăng thì KL giảm từ 72,6 xuống 10,2 nat, sai số tái tạo tăng. Điểm quan trọng nhất: số chiều hoạt động đi theo β chứ không theo z. Ở β bằng 1, VAE dùng 31,4 chiều khi z bằng 32 và 30,7 chiều khi z bằng 128. Đây là bằng chứng trực tiếp cho giải thích ở chương 3: KL đặt một ngân sách thông tin. Hình phải: FID có dạng chữ U. β nhỏ cho FID 61,0 vì mã nằm xa prior, β lớn cho 51,7 vì ảnh mờ; tốt nhất quanh β bằng 1.

**[36]** E11 cố ý làm GAN hỏng. Với loss bão hòa log(1 − D(G(z))) của bài gốc, gradient của G gần như tắt: trung vị chuẩn gradient là 9,8 nhân 10 mũ trừ 5, so với 9,14 ở baseline. Thêm lr của D bằng 10 mũ trừ 3 thì còn 1,5 nhân 10 mũ trừ 5, cả ba seed hỏng. Chỉ đổi sang loss bão hòa thì ba seed cho FID 325,7; 32,5; 351,7: cùng mã, khác seed, khác kết cục. Đó là tính bất ổn định của GAN.

**[37]** Mode collapse: bỏ cùng lúc ba mẹo của DCGAN là BatchNorm, lr nhỏ và β₁ bằng 0,5 thì cả ba seed sụp còn 1 lớp, FID 344,4. Lưới thứ ba gần như đen, mọi z ra cùng một kiểu ảnh. D thắng tuyệt đối ngay từ vài trăm bước đầu. Thêm phạt R1 với gamma bằng 10, tức phạt gradient của D trên ảnh thật, thì đủ lại 10 lớp và không lượt nào hỏng, dù FID 62,1 vẫn kém baseline.

**[38]** E12 chạy lại so sánh chính với năm seed và đo ở năm mốc epoch. Ở epoch 30: GAN 12,5, VAE 38,5, AE 70,6. Kiểm định hoán vị cho p bằng 0,0074 ở cả ba cặp, gần mức nhỏ nhất có thể với năm seed: mọi seed của mô hình tốt hơn đều tốt hơn mọi seed của mô hình kia. Nhưng ở epoch 1 GAN lại kém nhất. Hình phải tách FID thành precision và recall: VAE giống thật nhất, precision 0,804, còn GAN phủ rộng nhất, recall 0,913. Ưu thế của GAN đến từ độ phủ nhiều hơn.

**[39]** E13 theo dõi sụp đổ theo thời gian: 60 epoch, đo phân bố nhãn mỗi 100 bước. Bỏ mẹo DCGAN thì sụp 100% thời gian sau epoch 1, không hồi phục. Loss bão hòa với lr D cao sụp 77% thời gian; heatmap bên phải là seed 0, ảnh dồn vào vài chữ số rồi mới dàn ra. Cuối cùng entropy đủ cao nhưng FD nhẹ từng seed là 1151; 69; 690, nên chỉ một seed hồi phục thật. Em xin nói rõ: tiêu chí bỏ epoch đầu và thêm FD cuối được chỉnh sau khi xem dữ liệu, báo cáo có ghi.

**[40]** E14 so ba họ ở cùng 200 giây GPU thay vì cùng số epoch. GAN vẫn tốt nhất ở mọi mốc: 12,7, so với VAE 34,5 và AE 71,1, dù trong 200 giây GAN chỉ chạy được 28 epoch còn VAE 70 epoch. Vậy thứ tự FID không phải do chọn số epoch bằng nhau.

**[41]** E15 quét lưới bốn nhân bốn tốc độ học của G và D, ba seed mỗi ô. Không ô nào hỏng: khi giữ đủ mẹo DCGAN và loss không bão hòa, vùng ổn định khá rộng. Tốc độ học của G quyết định nhiều hơn: hàng lr G nhỏ nhất có FID từ 19,5 đến 21,8. Ô tốt nhất cho FID 9,9, tốt hơn cấu hình mặc định 12,2, nhưng ô này chọn sau khi xem cả lưới nên cần seed mới để xác nhận.

---

## Chương 4. Kết luận và hướng phát triển

**[42]** Chương 4: kết luận và hướng phát triển. Phần cuối đối chiếu năm mục tiêu, tóm tắt đợt hai và nêu hướng phát triển.

**[43]** Bốn trên năm mục tiêu đạt. M1 không đạt vì ở z bằng 2 AE và VAE bằng nhau. M3 đạt theo định nghĩa nhưng chênh lệch nằm trong nhiễu. Đợt một mới có ba seed mỗi cấu hình; E12 đã lặp lại so sánh chính với năm seed.

**[44]** Sau đợt hai: thứ tự FID của M4 vững với năm seed và ở cùng giây GPU, nhưng chỉ từ epoch 5. Giải thích của M1 có bằng chứng trực tiếp. GAN hỏng khi dùng loss bão hòa, gradient G giảm khoảng 6 bậc 10, hoặc khi bỏ mẹo DCGAN; R1 ngăn được sụp. Đổi tốc độ học thì không làm DCGAN hỏng.

**[45]** Hướng tiếp theo, tất cả chưa làm, mỗi hướng xuất phát từ một kết quả đo: xác nhận ô tốt nhất của E15 bằng seed mới, nội suy cầu với nhiều cặp ảnh hơn, precision và recall trên bộ đặc trưng khác Inception, so với diffusion trên cùng decoder, và phát hiện bất thường bằng tỉ số likelihood.

---

## Tài liệu tham khảo và kết thúc

**[46 đến 48]** Tài liệu tham khảo, chỉ lướt qua.

**[49]** Nhóm em xin cảm ơn thầy và các bạn, và xin nhận câu hỏi.

---

## Phụ lục (chỉ mở khi được hỏi)

Slide 50 là mục lục phụ lục, bấm từng dòng để tới slide.

**[51]** *(anh Long)* Ảnh sinh theo z: AE ở z bằng 128 sinh ra nét rời, không thành chữ số, còn VAE vẫn ra chữ số. Nhóm suy luận Gaussian khớp lên mã 128 chiều của AE phủ cả vùng decoder chưa thấy, còn VAE ép mã về phân phối chuẩn.

**[52]** *(anh Long)* Đây là mã 2 chiều của 5 000 ảnh test, tô theo chữ số. Một số chữ số như 0, 1 và 7 thành cụm rõ, vùng giữa thì chồng lên nhau. Mã của VAE nằm gọn quanh gốc hơn mã của AE, đúng như số hạng KL kéo mã về phân phối chuẩn.

**[53]** *(chị Tươi)* Ảnh CelebA 64 nhân 64 do mô hình sinh, không phải ảnh dữ liệu: VAE cho khuôn mặt cân đối nhưng mờ, DCGAN rõ tóc và mắt hơn nhưng nhiều mặt lệch. FID 119 và 92,5, một seed, 20 epoch.

**[54]** *(em Nghĩa)* Để trả lời câu hỏi đổi siêu tham số thì sao, nhóm thiết kế khảo sát 104 lượt chia cho bốn người: mỗi biến thể đổi đúng một thứ so với cấu hình gốc, chạy ba seed và chọn theo tập kiểm định 5 000 ảnh. Lần chạy thử cho thấy SGD với tốc độ 10 mũ trừ 2 phân kỳ ngay epoch đầu, vì hàm mất mát cộng trên 784 pixel. Khảo sát này đã có mã và kế hoạch nhưng chưa chạy lượt nào; hạn chế là cách đổi từng tham số không thấy được tương tác giữa chúng.

---

## Câu hỏi dự kiến

| Câu hỏi | Ai trả lời | Trả lời ngắn |
|---|---|---|
| Vì sao ELBO là cận dưới của log p(x)? | Anh Long | log p(x) bằng ELBO cộng KL giữa q(z|x) và posterior thật; KL không âm. |
| Vì sao không lan truyền ngược được qua phép lấy mẫu? | Anh Long | Lấy mẫu là nút ngẫu nhiên; reparameterization tách nhiễu ε nên z là hàm tất định của μ, σ. |
| Vì sao VAE tái tạo kém AE từ z bằng 32? | Anh Long | KL khoảng 26 nat mỗi ảnh giới hạn thông tin mã; ở z bằng 128 chỉ khoảng 31 chiều hoạt động. E10 kiểm bằng β-VAE: số chiều hoạt động đi theo β, không theo z (31,4 và 30,7 chiều ở β bằng 1). |
| Vì sao G không dùng đúng log(1 − D(G(z)))? | Anh Tân | Khi D thắng thế hàm này gần như không có gradient; loss không bão hòa cho gradient lớn hơn lúc đầu. |
| Có mode collapse không? | Anh Tân, em Nghĩa | Ở bốn biến thể của E4 thì không: cả bốn sinh đủ 10 lớp. Khi cố ý bỏ mẹo DCGAN (E11, E13) thì có: còn 1 lớp; thêm R1 thì đủ lại 10 lớp. |
| FID này có so với bài báo khác được không? | Chị Tươi | Không, vì dùng Inception của torchvision; chỉ so sánh trong bài, cùng 10 000 ảnh. |
| Vì sao chữ số 1 có AUROC dưới 0,5? | Chị Tươi | Chữ số 1 ít nét nên sai số tái tạo nhỏ; mô hình sinh hay cho điểm tốt với dữ liệu đơn giản ngoài phân bố (Nalisnick 2019). Giải thích "ít nét" chưa được kiểm. |
| Hướng nghiên cứu nào nên làm trước? | Em Nghĩa | Nội suy cầu với nhiều cặp ảnh (trả lời M3) và chạy lại ô tốt nhất của E15 bằng seed mới; β-VAE đã làm ở E10. |
| Ba seed có đủ không? | Em Nghĩa | Cho so sánh chính thì E12 đã chạy năm seed: kiểm định hoán vị p bằng 0,0074 ở cả ba cặp, Welch p từ 2,3 nhân 10⁻¹¹ đến 3,7 nhân 10⁻⁸. |
| So cùng 30 epoch có thiệt cho AE, VAE không? | Em Nghĩa | E14 so ở cùng 200 giây GPU: AE chạy được 72 epoch, VAE 70, GAN chỉ 28, nhưng GAN vẫn tốt nhất. |
| Tiêu chí sụp đổ của E13 có bị chỉnh sau khi xem dữ liệu? | Em Nghĩa | Có, và báo cáo ghi rõ: bỏ epoch đầu vì ảnh còn mờ ở mọi cấu hình, thêm FD cuối vì entropy cao chưa chắc là ảnh tốt. |
