# Kịch bản bảo vệ bài tập lớn, Đề tài 9 (nhóm 4 người)

*Phần chính khoảng 31 phút nếu nói khoảng 140 từ mỗi phút, còn lại để hỏi đáp; nếu cần rút về khoảng 27 phút thì nói lướt slide 46 và 48 (để dành cho hỏi đáp). Số trong ngoặc vuông là số slide trong `Slide_bao_ve.pdf` (66 slide: 57 slide chính, 9 slide phụ lục). Bộ slide đi đúng bốn chương của báo cáo: chương 1 slide 4 đến 8, chương 2 slide 9 đến 22, chương 3 slide 23 đến 48 (mục 3.3 kiểm chứng E10 đến E15: slide 34 đến 41; phần sau của mục 3.3, đo trực tiếp E16 đến E18 và khảo sát siêu tham số E9: slide 42 đến 48; chi tiết của E9 đến E18 nằm ở Phụ lục F của báo cáo), chương 4 slide 49 đến 53. Tiêu đề slide ghi số mục của báo cáo và chủ đề; câu kết luận nằm ngay dưới. Slide 2 (mục lục) và chữ ở chân mỗi slide bấm được. Từ slide 58 là phụ lục, chỉ mở khi thầy hỏi. Mọi con số đọc từ `nhat_ky_thi_nghiem.csv`. Hướng phát triển ở slide 53 là đề xuất, chưa làm.*

| Người nói | Phần phụ trách | Slide | Thời lượng |
|---|---|---|---|
| **Trương Tuấn Nghĩa** | Mở đầu, tổng quan, chương 1; mục 3.3 (đợt thí nghiệm thứ hai, E10 đến E15); mở đầu phần E16 đến E18 và E9; chương 4 và kết thúc | 1 đến 8, 34 đến 42, 47 đến 57 | khoảng 12 phút |
| **Trần Hoàng Long** | Kiến trúc CVAE, CGAN, luồng chạy, nhật ký, danh mục thí nghiệm; kết quả E1, E2; E16 (nội suy cầu) | 19 đến 26, 43 | khoảng 5 phút |
| **Đào Duy Tân** | Chương 2 từ lý thuyết đến tối ưu: ba họ, hàm mất mát, FID, dữ liệu, đầu vào và đầu ra, kiến trúc, tối ưu; E17 (cân bằng G và D) | 9 đến 18, 44 | khoảng 8 phút |
| **Nguyễn Thu Tươi** | So sánh ba họ (E3), biến thể GAN (E4), mở rộng E5 đến E8, phân tích vì sao, hạn chế; E18 (độ mờ của VAE) | 27 đến 33, 45 đến 46 | khoảng 6 phút |

Thứ tự nói: em Nghĩa [1 đến 8], anh Tân [9 đến 18], anh Long [19 đến 26], chị Tươi [27 đến 33], em Nghĩa [34 đến 42], anh Long [43], anh Tân [44], chị Tươi [45 đến 46], em Nghĩa [47 đến 57]. Phần E16 đến E18 đổi người nhanh: mỗi bạn nói đúng thí nghiệm mình phụ trách giải thích.

**Kiểm tra chéo.** Slide do người khác làm thì người làm đọc lại lời nói của người trình bày trước buổi bảo vệ và trả lời nếu thầy hỏi phần đó:

- Đào Duy Tân nói slide 10, 14 đến 16, Trần Hoàng Long (người làm) kiểm tra.
- Đào Duy Tân nói slide 13, Nguyễn Thu Tươi (người làm) kiểm tra.
- Trần Hoàng Long nói slide 19, Nguyễn Thu Tươi (người làm) kiểm tra.
- Trần Hoàng Long nói slide 20 đến 22, Trương Tuấn Nghĩa (người làm) kiểm tra.
- Nguyễn Thu Tươi nói slide 29, 32, Đào Duy Tân (người làm) kiểm tra.
- Nguyễn Thu Tươi nói slide 33, Trương Tuấn Nghĩa (người làm) kiểm tra.
- Slide 43 (anh Long), 44 (anh Tân), 45 và 46 (chị Tươi): mã và lượt chạy do Trương Tuấn Nghĩa làm; em Nghĩa kiểm tra số trong lời nói, người nói phụ trách giải thích và trả lời câu hỏi.

**[1]** *(em Nghĩa)* Em chào thầy và các bạn. Nhóm em gồm bốn thành viên, trình bày Đề tài 9: so sánh ba họ mô hình sinh ảnh là autoencoder, VAE và DCGAN.

**[2]** Bài trình bày đi đúng bốn chương của báo cáo: giới thiệu và mục tiêu, cơ sở lý thuyết và phương pháp, thí nghiệm và thảo luận, kết luận. Ảnh bổ sung và khảo sát siêu tham số để ở phụ lục, nhóm mở khi thầy hỏi.

**[3]** Nhóm đặt năm câu hỏi: chiều ẩn ảnh hưởng thế nào tới AE và VAE, ba họ xếp hạng ra sao về chất lượng ảnh, thành phần nào của DCGAN quan trọng, và các kết luận đó có vững không khi tăng seed, khi so ở cùng chi phí, khi cố ý làm GAN hỏng, và cuối cùng ảnh mờ, nội suy kém và độ nhạy với siêu tham số đến từ đâu. Cột phải là câu trả lời có số đo; các chương sau là bằng chứng.

---

## Chương 1. Giới thiệu và mục tiêu đo được

**[4]** *(em Nghĩa)* Chương 1: giới thiệu và mục tiêu đo được. Phần này nêu vì sao chọn đề tài, ai làm gì và năm mục tiêu đo được.

**[5]** Vì sao năm 2026 vẫn học ba mô hình ra đời từ năm 2014? Vì ý tưởng gốc của chúng vẫn nằm trong mô hình sinh hiện nay: diffusion dùng một dạng ELBO, rectified flow biến nhiễu thành ảnh như một decoder, FID vẫn là thước đo chuẩn. Câu hỏi của nhóm: cùng decoder, cùng dữ liệu, cùng ngân sách thì hàm mục tiêu nào cho ảnh tốt hơn, và vì sao. MNIST cho phép giữ cố định mọi thứ khác và chạy đủ ba seed cho mọi cấu hình.

**[6]** Ba họ mô hình của nhóm nằm trên một lộ trình phát triển, mỗi họ một làn. Làn autoencoder bắt đầu từ deep autoencoder của Hinton năm 2006. Làn VAE bắt đầu năm 2014 với ELBO của Kingma và Welling, cùng năm có CVAE. Làn GAN cũng bắt đầu năm 2014 với trò chơi minimax của Goodfellow, tiếp theo là CGAN và DCGAN năm 2016. Các chấm đỏ có dấu tích là phần nhóm cài đặt hoặc dùng: AE, VAE, CVAE, GAN, CGAN, DCGAN, nhãn thật 0,9 trong E4 và thước đo FID. Các mốc còn lại là hướng phát triển, như β-VAE, VQ-VAE, WGAN, StyleGAN. Làn thứ ba cho thấy ý tưởng của ba họ vẫn có trong mô hình hiện đại: diffusion huấn luyện bằng một dạng ELBO, còn latent diffusion nén ảnh vào không gian ẩn giống VQ-VAE.

**[7]** Cột thứ hai là phần mỗi người làm: anh Long làm AE và VAE, anh Tân làm DCGAN, chị Tươi làm phần đo chất lượng và mở rộng, em làm bộ chạy, nhật ký, biên tập và đợt thí nghiệm thứ hai E10 đến E15. Ở đợt thứ ba, anh Long phụ trách E16, anh Tân E17, chị Tươi E18; em viết mã và chạy các lượt trên Kaggle. Khi trình bày: em mở đầu, anh Tân nói chương 2 từ lý thuyết đến tối ưu, anh Long nói mã nguồn, nhật ký và kết quả AE, VAE, chị Tươi nói phần so sánh, mở rộng, phân tích và hạn chế, em trình bày đợt hai; ở đợt ba mỗi bạn nói thí nghiệm của mình, rồi em nói E9 và kết luận. Slide nào người nói không trực tiếp làm thì người làm đã kiểm tra lời nói và sẽ trả lời nếu thầy hỏi phần đó. Mọi số trong báo cáo và slide đọc từ nhật ký thí nghiệm.

**[8]** Trước khi chạy, nhóm đặt năm mục tiêu đo được, M1 đến M5. Mỗi mục so trung bình ba seed, và đạt hay không do mã tính từ nhật ký. Em xin mời anh Tân.

---

## Chương 2. Cơ sở lý thuyết, dữ liệu và phương pháp

**[9]** *(anh Tân)* Chương 2: cơ sở lý thuyết, dữ liệu và phương pháp. Phần này gồm lý thuyết và hàm mất mát của ba họ, cách đo, dữ liệu, đầu vào và đầu ra, kiến trúc, cách tối ưu, mã nguồn, luồng chạy và nhật ký.

**[10]** *[người làm: anh Long, đã kiểm tra chéo]* Autoencoder nén ảnh thành mã z rồi dựng lại, hàm mất mát là BCE. AE không có phân phối trên z, nên muốn sinh ảnh phải khớp một Gaussian lên mã huấn luyện. VAE cộng thêm KL giữa posterior xấp xỉ và phân phối chuẩn: tổng này bằng âm ELBO, một cận dưới của log-likelihood. Phép đổi biến z bằng μ cộng σ nhân ε cho gradient đi qua phép lấy mẫu. Cái giá là KL giới hạn lượng thông tin mã giữ về ảnh, điều kết quả E1 sẽ cho thấy.

**[11]** GAN là trò chơi giữa bộ sinh G và bộ phân biệt D. Với G cố định, D tối ưu có dạng như dòng hai, và G tối ưu khi phân phối sinh trùng dữ liệu. Khi D thắng thế, gradient của hàm gốc tắt dần, nên G dùng loss không bão hòa. DCGAN thêm BatchNorm, LeakyReLU 0,2 ở D và Adam 2 nhân 10 mũ trừ 4, β1 bằng 0,5; biến thể bỏ BatchNorm trong E4 kiểm trực tiếp vai trò này.

**[12]** Bảng gom hàm mất mát của cả ba họ. AE chỉ có BCE giữa ảnh dựng lại và ảnh gốc, cộng trên 784 pixel. VAE cộng thêm KL với phân phối chuẩn, tổng là âm ELBO, trọng số KL bằng 1. Với GAN, D học phân biệt ảnh thật với ảnh giả bằng BCE; G dùng dạng âm log D để không bão hòa khi D thắng. Hình dưới là loss thật của nhóm theo epoch, trung bình ba seed ở z bằng 32: BCE của AE giảm từ khoảng 101 xuống 54 nat mỗi ảnh; ở VAE, KL đứng quanh 26 nat; với DCGAN, loss của D và G đi ngang chứ không về mức cân bằng lý thuyết, đường chấm. CVAE và CGAN giữ nguyên các hàm này, chỉ ghép thêm nhãn.

**[13]** *[người làm: chị Tươi, đã kiểm tra chéo]* Sơ đồ này cho thấy FID và FD-MNIST dùng chung công thức Fréchet, chỉ khác bộ trích đặc trưng: Inception-v3 cho 2 048 chiều, bộ phân loại của nhóm cho 128 chiều. Mọi mô hình dùng cùng 10 000 ảnh sinh với cùng seed nhiễu 777, còn thống kê ảnh thật tính một lần trên 10 000 ảnh test rồi lưu lại. Bộ phân loại bên trái còn dùng để đếm nhãn ảnh sinh, tức phát hiện mode collapse, để đo tỉ lệ ảnh sinh đúng chữ số của mô hình có nhãn và độ tin cậy dọc đường nội suy. FID hay FD-MNIST càng thấp thì ảnh sinh càng gần ảnh thật.

**[14]** *[người làm: anh Long, đã kiểm tra chéo]* Dữ liệu chính là MNIST: 60 000 ảnh huấn luyện, nhóm tách cố định 55 000 để học và 5 000 để kiểm định; 10 000 ảnh test chỉ mở để báo cáo. Ảnh xám 28 nhân 28, giá trị từ 0 đến 1, mười lớp. Fashion-MNIST cùng khổ nhưng có vân vải và chi tiết nhỏ, dùng ở E5 để kiểm kết luận khi dữ liệu khó hơn. CelebA 64 nhân 64 là ảnh mặt người màu, chạy một seed ở E6. Mọi cấu hình trên MNIST chạy ba seed 0, 1 và 2.

**[15]** *[người làm: anh Long, đã kiểm tra chéo]* AE và VAE nhận ảnh, còn G của GAN nhận nhiễu; cả ba trả ra ảnh 28 nhân 28. Ảnh vào là ảnh 28 nhân 28 giá trị từ 0 đến 1; với GAN nhóm đổi sang khoảng âm 1 đến 1 cho khớp tanh. Bộ sinh nhận nhiễu z 32 chiều; mô hình có nhãn nhận thêm one-hot của chữ số. Sau 30 epoch, mỗi mô hình sinh 10 000 ảnh; bên phải là hàng ảnh đầu tiên của AE, VAE và GAN. Bảng dưới ghi đầu vào, đầu ra và số tham số từng mô hình. Mỗi lượt chạy ghi ra checkpoint, lịch sử loss, ảnh mẫu theo epoch và một dòng nhật ký.

**[16]** *[người làm: anh Long, đã kiểm tra chéo]* Cả ba họ dùng chung một decoder, nên khác biệt giữa chúng chỉ đến từ hàm mục tiêu. Đây là sơ đồ từng lớp vẽ bằng draw.io; kích thước và số tham số trong hình do mã chạy thử chính các lớp, không gõ tay. Encoder có hai lớp tích chập 4 nhân 4 bước 2 đưa ảnh 28 về 14 rồi 7, làm phẳng thành 3 136 chiều, rồi một lớp tuyến tính ra μ. VAE thêm một đầu cho log σ bình phương, nên encoder của VAE có khoảng 234 nghìn tham số so với 134 nghìn của AE. Decoder đi ngược lại, có 339 521 tham số, phần lớn nằm ở lớp tuyến tính đầu tiên và lớp tích chập chuyển vị thứ nhất. Decoder này được dùng lại nguyên vẹn làm bộ sinh G của DCGAN.

**[17]** Bộ sinh G chính là decoder vừa rồi cộng tanh, để ảnh sinh nằm trong khoảng âm 1 đến 1; ảnh thật cũng được đưa về khoảng này. D có hai lớp tích chập với LeakyReLU 0,2, BatchNorm ở lớp thứ hai, rồi một lớp tuyến tính ra một logit, tổng 138 817 tham số, chưa bằng một nửa G. D không có sigmoid ở cuối vì nhóm dùng BCE-with-logits cho ổn định số học.

**[18]** Cả ba họ dùng Adam, batch 128, 30 epoch. AE và VAE dùng tốc độ học mặc định 10 mũ trừ 3. GAN dùng 2 nhân 10 mũ trừ 4 và β1 bằng 0,5 theo bài DCGAN, vì tốc độ học 10 mũ trừ 3 quá lớn và β1 bằng 0,9 làm huấn luyện dao động. Hình dưới là số đo thật của biến thể E4 tăng tốc độ học của D lên 10 mũ trừ 3, trung bình ba seed: loss của D thấp hơn, tức D thắng thế; loss của G cao hơn baseline ở cả 30 epoch; FID tăng từ 12,2 lên 13,1. Em xin mời anh Long.

**[19]** *(anh Long)* *[người làm: chị Tươi, đã kiểm tra chéo]* Sơ đồ này cho thấy cách đưa nhãn vào mô hình có điều kiện. CVAE ghép 10 kênh nhãn vào ảnh ở encoder và ghép one-hot vào z ở decoder. CGAN ghép one-hot vào z ở G, và ghép 10 kênh nhãn vào ảnh ở D. Hàm mất mát giữ nguyên như bản không điều kiện.

**[20]** *[người làm: em Nghĩa, đã kiểm tra chéo]* Mỗi kết quả đi qua bốn bước. Một, kế hoạch: 398 lượt được viết sẵn trước khi chạy, ghi cấu hình, seed và số epoch. Hai, huấn luyện trên GPU Kaggle: mỗi lượt đặt seed, bật chế độ tất định và ghi một dòng nhật ký. Ba, đo: mỗi mô hình sinh 10 000 ảnh với cùng nhiễu rồi tính FID, FD-MNIST và nhãn ảnh sinh. Bốn, tổng hợp: gộp nhật ký thành bảng và hình; báo cáo và slide đọc cùng một nguồn. Cả 294 lượt theo kế hoạch của các thí nghiệm chính đều chạy xong; bảy lượt chạy lại ở tài khoản khác cho đúng cùng số. Sơ đồ chi tiết các lệnh nằm ở phụ lục.

**[21]** *[người làm: em Nghĩa, đã kiểm tra chéo]* Mỗi lượt huấn luyện hoặc đo ghi một dòng vào nhật ký, tổng cộng 877 dòng, 26 cột, khoảng 25,6 giờ GPU Tesla T4. Ba lượt hỏng đều là lượt khảo sát E9 dùng SGD tốc độ 10 mũ trừ 2, phân kỳ ngay epoch đầu; nhóm giữ chúng như một kết quả. Biểu đồ là thời gian mỗi lượt huấn luyện: AE và VAE khoảng 100 giây, DCGAN khoảng 220 giây vì mỗi batch có hai cập nhật, DCGAN trên CelebA 64 nhân 64 lâu nhất, khoảng 520 đến 580 giây.

**[22]** *[người làm: em Nghĩa, đã kiểm tra chéo]* Đây là bảng tra các mã thí nghiệm dùng trong phần sau. E1 đến E4 làm theo đề bài: chiều ẩn, bản đồ ẩn và nội suy, so ba họ, các biến thể GAN. E5 đến E8 là phần mở rộng: Fashion-MNIST, CelebA, phát hiện chữ số lạ và sinh theo nhãn. E10 đến E15 kiểm chứng các giải thích, trình bày ở mục 3.3. E16 đến E18 và khảo sát siêu tham số E9 đo trực tiếp những điều còn lại, ở phần sau của mục 3.3. E9 có trong kế hoạch từ đầu nhưng chạy cùng E16 đến E18 nên đứng sau.

---

## Chương 3. Thí nghiệm, phân tích và thảo luận

**[23]** *(anh Long)* Chương 3: thí nghiệm, phân tích và thảo luận. Mục 3.1 trình bày kết quả từng thí nghiệm, mục 3.2 giải thích vì sao và nêu hạn chế.

**[24]** Sai số tái tạo của AE giảm đều khi tăng chiều ẩn, từ 0,0405 ở z bằng 2 xuống 0,000928 ở z bằng 128. VAE giảm tới z bằng 32 rồi dừng ở khoảng 0,006. Ở z bằng 128, VAE chỉ dùng khoảng 31 chiều. Ở z bằng 2, hai mô hình bằng nhau trong nhiễu.

**[25]** Vì sao VAE dừng giảm sai số? Cột trái: KL tăng theo z rồi dừng quanh 26 nat ở z bằng 32 và 128. Cột giữa: ở z bằng 128, VAE chỉ dùng khoảng 31 chiều, các chiều còn lại sập về prior. Theo cách giải thích của nhóm, KL giới hạn lượng thông tin mà mã giữ lại.

**[26]** Nội suy giữa hai chữ số: độ tin cậy trung bình của VAE là 0,953, của AE là 0,948, chênh lệch nằm trong độ lệch giữa các seed. Điểm thấp nhất giữa đường của VAE còn thấp hơn, 0,631 so với 0,724. Vì vậy ở đợt này nhóm không kết luận VAE nội suy mượt hơn AE; E16 ở phần sau của mục 3.3 sẽ kiểm lại với 100 cặp ảnh. Em xin mời chị Tươi.

**[27]** *(chị Tươi)* Ở z bằng 32, GAN có FID 12,2, VAE 38,2, AE 69,6, trung bình ba seed; FD-MNIST xếp cùng thứ tự. Hình bên phải là bốn biến thể GAN: bỏ BatchNorm làm FID tăng lên 25,7, khoảng 2,1 lần baseline; hai biến thể còn lại nằm trong nhiễu.

**[28]** Lưới ảnh ở cùng epoch 30 và cùng nhiễu: GAN nét nhất, VAE ra chữ số nhưng mờ, nhiều ảnh của AE không ra chữ số rõ. Hình khớp với thứ tự FID.

**[29]** *[người làm: anh Tân, đã kiểm tra chéo]* Bốn biến thể GAN, mỗi biến thể ba seed: không lượt nào trong 12 lượt bị hỏng, và cả 12 lượt đều sinh đủ 10 chữ số, nên không thấy mode collapse. Hình cho thấy cái giá của bỏ BatchNorm theo thời gian, với cùng một nhiễu: hàng trên là baseline, đã ra chữ số ở epoch 5; hàng dưới bỏ BatchNorm, epoch 1 có sọc ngang, epoch 5 còn méo, đến epoch 10 mới thành chữ số rõ. FID cuối của biến thể này gấp 2,1 lần baseline.

**[30]** Phần mở rộng kiểm xem kết luận có giữ khi đổi dữ liệu. Ảnh Fashion-MNIST: VAE đúng dáng áo, quần, giày nhưng mất vân vải, AE nhiều hình méo, GAN giữ nhiều chi tiết hơn. FID trên Fashion-MNIST: GAN 22,6, VAE 70,7, AE 86,6, cùng thứ tự như trên MNIST. Riêng thước đo trên bộ phân loại Fashion-MNIST lại xếp AE tốt hơn VAE, nên nhóm báo cáo cả hai. Trên CelebA, GAN cũng có FID thấp hơn VAE; ảnh ở phụ lục.

**[31]** Phát hiện bất thường: AE huấn luyện trên chín chữ số, chữ số còn lại là bất thường. AUROC bằng 1 là tách hoàn toàn, 0,5 là đoán bừa. AUROC trung bình 0,704, nhưng chữ số 1 chỉ 0,109, dưới mức đoán bừa: chữ số lạ đơn giản lại được tái tạo tốt hơn chữ số quen. Hình phải là mô hình có nhãn, CVAE bên trái, CGAN bên phải, mỗi hàng một chữ số yêu cầu: CGAN sinh đúng chữ số ở 99,25% ảnh, CVAE ở 96,72%.

**[32]** *[người làm: anh Tân, đã kiểm tra chéo]* Bảng gom bốn giải thích. Một, KL dừng quanh 26 nat và VAE chỉ dùng 31 trên 128 chiều, nên KL giới hạn thông tin mã. Hai, ảnh giữa đường nội suy của VAE mờ vì decoder trả về nét trung bình, và điểm giữa đường có chuẩn nhỏ hơn mã điển hình. Ba, AE và VAE học bằng BCE từng pixel nên ra ảnh trung bình, còn D của GAN phạt ảnh mờ. Bốn, bỏ BatchNorm làm mất cơ chế giữ thang kích hoạt, ảnh epoch 1 có sọc. Giải thích thứ nhất được kiểm bằng E10 ở mục 3.3; giải thích thứ hai và thứ ba được kiểm bằng E16 và E18, cũng ở mục 3.3; giải thích thứ tư vẫn là suy luận.

**[33]** *[người làm: em Nghĩa, đã kiểm tra chéo]* Nhóm nêu rõ bốn hạn chế. Mỗi cấu hình mới có ba seed, nên chênh lệch cỡ một độ lệch chuẩn không đủ để kết luận. FID dùng Inception của torchvision nên chỉ so sánh trong bài. Ngân sách cố định 30 epoch, siêu tham số không chọn lại cho từng mô hình. Histogram nhãn phụ thuộc sai số của bộ phân loại. Ba hạn chế đầu được kiểm lại ở đợt hai và đợt ba, trong đó E9 chọn lại siêu tham số trên tập kiểm định. Xin mời em Nghĩa.

### Mục 3.3. Kiểm chứng các giải thích (E10 đến E15)

**[34]** *(em Nghĩa)* Sau đợt một còn bốn điểm bỏ ngỏ: giải thích về KL của VAE chưa được kiểm, so sánh chính mới có ba seed, ba họ được so ở cùng số epoch chứ không cùng chi phí, và chưa lượt GAN nào hỏng nên chưa có bằng chứng cho phần khó khăn của GAN. Em thiết kế sáu thí nghiệm cho bốn điểm này, thêm một câu hỏi về tốc độ học, và viết ngưỡng đánh dấu "hỏng" trước khi chạy. Cả 163 lượt huấn luyện và 268 lần đo đều chạy xong trên Kaggle. Mã mới vẫn tái lập đúng kết quả cũ: FID của E1 và E4 lệch nhau nhiều nhất khoảng 1,9 nhân 10 mũ trừ 6.

**[35]** E10 là β-VAE: đổi trọng số của KL từ 0,1 đến 4, năm seed ở z bằng 32 và ba seed ở z bằng 128. Hình trái là đường rate–distortion: β tăng thì KL giảm từ 72,6 xuống 10,2 nat, sai số tái tạo tăng. Điểm quan trọng nhất: số chiều hoạt động đi theo β chứ không theo z. Ở β bằng 1, VAE dùng 31,4 chiều khi z bằng 32 và 30,7 chiều khi z bằng 128. Kết quả này khớp với giải thích ở mục 3.2: KL giới hạn lượng thông tin mã giữ lại. Hình phải: FID có dạng chữ U. β nhỏ cho FID 61,0 vì mã nằm xa prior, β lớn cho 51,7 vì ảnh mờ; tốt nhất quanh β bằng 1.

**[36]** E11 cố ý làm GAN hỏng. Với loss bão hòa log(1 − D(G(z))) của bài gốc, gradient của G gần như tắt: trung vị chuẩn gradient là 9,8 nhân 10 mũ trừ 5, so với 9,14 ở baseline. Thêm lr của D bằng 10 mũ trừ 3 thì còn 1,5 nhân 10 mũ trừ 5, cả ba seed hỏng. Chỉ đổi sang loss bão hòa thì ba seed cho FID 325,7; 32,5; 351,7: một seed học được, hai seed hỏng dù mã và siêu tham số như nhau. Đó là tính bất ổn định của GAN.

**[37]** Mode collapse: bỏ cùng lúc ba mẹo của DCGAN là BatchNorm, lr nhỏ và β₁ bằng 0,5 thì cả ba seed sụp còn 1 lớp, FID 344,4. Lưới thứ ba gần như đen, mọi z ra cùng một kiểu ảnh. D thắng tuyệt đối ngay từ vài trăm bước đầu. Thêm phạt R1 với gamma bằng 10, tức phạt gradient của D trên ảnh thật, thì đủ lại 10 lớp và không lượt nào hỏng, dù FID 62,1 vẫn kém baseline.

**[38]** E12 chạy lại so sánh chính với năm seed và đo ở năm mốc epoch. Ở epoch 30: GAN 12,5, VAE 38,5, AE 70,6. Kiểm định hoán vị chính xác cho p bằng 0,0079 ở cả ba cặp, đúng mức nhỏ nhất có thể với năm so với năm seed: mọi seed của mô hình tốt hơn đều tốt hơn mọi seed của mô hình kia. Nhưng ở epoch 1 GAN lại kém nhất. Hình phải tách FID thành precision và recall: VAE giống thật nhất, precision 0,804, còn GAN phủ rộng nhất, recall 0,913. Ưu thế của GAN đến từ độ phủ nhiều hơn.

**[39]** E13 theo dõi sụp đổ theo thời gian: 60 epoch, đo phân bố nhãn mỗi 100 bước. Bỏ mẹo DCGAN thì sụp 100% thời gian sau epoch 1, không hồi phục. Loss bão hòa với lr D cao sụp 77% thời gian; heatmap bên phải là seed 0, ảnh dồn vào vài chữ số rồi mới dàn ra. Cuối cùng entropy đủ cao nhưng FD nhẹ từng seed là 1151; 69; 690, nên chỉ một seed hồi phục thật. Em xin nói rõ: tiêu chí bỏ epoch đầu và thêm FD cuối được chỉnh sau khi xem dữ liệu, báo cáo có ghi.

**[40]** E14 so ba họ ở cùng 200 giây GPU thay vì cùng số epoch. GAN vẫn tốt nhất ở mọi mốc: 12,7, so với VAE 34,5 và AE 71,1, dù trong 200 giây GAN chỉ chạy được 28 epoch còn VAE 70 epoch. Vậy thứ tự FID không phải do chọn số epoch bằng nhau.

**[41]** E15 quét lưới bốn nhân bốn tốc độ học của G và D, ba seed mỗi ô. Không ô nào hỏng: khi giữ đủ mẹo DCGAN và loss không bão hòa, vùng ổn định khá rộng. Tốc độ học của G quyết định nhiều hơn: hàng lr G nhỏ nhất có FID từ 19,5 đến 21,8. Ô tốt nhất cho FID 9,9, tốt hơn cấu hình mặc định 12,2, nhưng ô này chọn sau khi xem cả lưới nên cần seed mới để xác nhận.

### Mục 3.3 (tiếp). Đo trực tiếp (E16 đến E18) và khảo sát siêu tham số (E9)

**[42]** *(em Nghĩa)* Sau mục 3.3 vẫn còn ba điều nhóm mới giải thích bằng suy luận: nội suy của VAE có thật không mượt hơn AE, ngoài tốc độ học thì các cách cân bằng G và D khác có giúp không, và ảnh VAE mờ vì đâu. Ba thí nghiệm E16, E17, E18 trả lời ba câu này; anh Long, anh Tân, chị Tươi mỗi người phụ trách giải thích một thí nghiệm, em viết mã và chạy các lượt trên Kaggle. Đợt này cũng chạy khảo sát siêu tham số E9. Tổng 176 lượt, đủ kế hoạch. Về tái lập: 15 mô hình phải huấn luyện lại trên một notebook Kaggle khác và cho đúng cùng số. Em xin mời anh Long.

**[43]** *(anh Long)* *[người làm: em Nghĩa (mã, lượt chạy), đã kiểm tra chéo]* E16 kiểm lại nội suy với 100 cặp ảnh mỗi seed, 50 cặp cùng chữ số và 50 cặp khác chữ số, năm seed. Mã được đưa về tọa độ chuẩn hóa theo tiên nghiệm rồi nội suy theo hai cách: tuyến tính, và nội suy cầu, tức đi trên cung tròn. Hình phải cho thấy nội suy tuyến tính kéo mã vào gần gốc: ở giữa đường, chuẩn của mã hụt 27% với VAE, nội suy cầu chỉ hụt 7%. Hình trái: độ tin cậy giảm sâu nhất đúng ở giữa đường. Nội suy cầu làm độ tin cậy thấp nhất tăng 0,019 với VAE và 0,031 với β-VAE, còn với AE thì không khác. Với nhiều cặp hơn, VAE nhỉnh hơn AE 0,012, ngược dấu với E2 chỉ có 8 cặp, nhưng bước đi của VAE vẫn kém đều hơn. Xin mời anh Tân.

**[44]** *(anh Tân)* *[người làm: em Nghĩa (mã, lượt chạy), đã kiểm tra chéo]* E17 thử các cách cân bằng G và D ngoài tốc độ học, mỗi cách ba seed: D hẹp một nửa hoặc rộng gấp đôi, TTUR, β1 bằng 0 hoặc 0,9, và chuẩn hóa phổ ở D, tức chia mỗi ma trận trọng số cho giá trị kỳ dị lớn nhất của nó. Không lượt nào hỏng, nhưng cũng không biến thể nào tốt hơn cấu hình gốc, FID 12,2: D rộng 12,6 và β1 bằng 0 là 12,7, ngang gốc; D hẹp 15,3, TTUR 15,8, β1 bằng 0,9 kém nhất 21,3. Đáng chú ý là chuẩn hóa phổ: dao động của loss D giảm khoảng 9 lần, loss gần như phẳng, nhưng FID lại tăng lên 17,9. Vì vậy nhóm không dùng độ ổn định của loss làm thước đo chất lượng. Xin mời chị Tươi.

**[45]** *(chị Tươi)* *[người làm: em Nghĩa (mã, lượt chạy), đã kiểm tra chéo]* E18 hỏi ảnh VAE mờ vì bản chất của VAE hay vì nhóm chọn BCE. Nhóm huấn luyện AE và VAE với bốn hàm tái tạo: BCE, MSE, L1 và Gauss với σ học được; mỗi hàm ứng với một giả định về phân phối của pixel. Biểu đồ trái là độ nét của ảnh sinh, đường đứt là ảnh thật, gần bằng DCGAN; biểu đồ phải là FID. Chỉ đổi BCE sang L1, FID của VAE giảm từ 38,2 xuống 22,4, thấp nhất trong mọi VAE không nhãn của nhóm, và ảnh nét gần gấp đôi. Với AE, FID gần như không đổi theo hàm tái tạo, nên lỗi của AE nằm ở bước lấy mẫu chứ không ở độ mờ.

**[46]** Bảng gom số đo của VAE với bốn hàm: MSE cho ảnh tái tạo mờ nhất, L1 và Gauss nét hơn. Nhóm giải thích bằng hai cơ chế; cả hai khớp với số đo nhưng chưa có thí nghiệm riêng. Một, MSE và BCE cho decoder trả về trung bình có điều kiện, tức pha trộn nhiều nét; L1 trả về trung vị, mà pixel MNIST gần như chỉ đen hoặc trắng nên trung vị gần 0 hoặc 1, ảnh nét hơn. Hai, hàm tái tạo đặt trọng số so với KL giống β: với MSE, KL chỉ còn 12,8 nat và 17,7 chiều hoạt động, như β giữa 2 và 4; với σ học được, σ co về 0,053, KL lên 100,9 nat như β rất nhỏ, nên tái tạo rất tốt mà ảnh sinh từ tiên nghiệm kém, FID 66,3. Xin mời em Nghĩa.

**[47]** *(em Nghĩa)* E9 là khảo sát siêu tham số có trong kế hoạch từ đầu, 104 lượt: mỗi lượt đổi một tham số quanh cấu hình gốc, ba seed, chọn trên tập kiểm định, tập test chỉ để báo cáo. Với cả VAE và GAN, tốt nhất là huấn luyện 60 epoch: FID của VAE từ 38,2 xuống 34,7, của GAN từ 12,2 xuống 8,6; batch 64 đứng thứ hai. AdamW và RMSprop không khác Adam trong nhiễu. Ba lượt VAE dùng SGD tốc độ 10 mũ trừ 2 phân kỳ ngay epoch đầu; nhóm giữ chúng trong nhật ký như một kết quả. Khi cả ba họ chạy 60 epoch, thứ tự vẫn là GAN, VAE, AE.

**[48]** Phần bất thường của E9, do chị Tươi thiết kế, lặp lại E7 với z bằng 8 và 128. AUROC trung bình giảm khi chiều ẩn tăng: 0,872, 0,704 rồi 0,599. Nhóm suy luận AE có mã lớn tái tạo tốt cả chữ số chưa từng thấy, nên sai số tái tạo kém phân biệt. Chữ số 1 dưới 0,5 ở cả ba cỡ, nên hiện tượng ở E7 không do chiều ẩn.

---

## Chương 4. Kết luận và hướng phát triển

**[49]** Chương 4: kết luận và hướng phát triển.

**[50]** Bốn trên năm mục tiêu đạt. M1 không đạt vì ở z bằng 2 AE và VAE bằng nhau. M3 đạt theo định nghĩa nhưng chênh lệch nằm trong nhiễu. Đợt một mới có ba seed mỗi cấu hình; E12 đã lặp lại so sánh chính với năm seed.

**[51]** Thứ tự FID GAN, VAE, AE vững với năm seed và ở cùng giây GPU, nhưng chỉ từ epoch 5. Việc AE tái tạo tốt hơn VAE có bằng chứng trực tiếp: số chiều VAE dùng đi theo β. GAN hỏng khi dùng loss bão hòa kèm tốc độ học cao cho D, khi đó gradient của G nhỏ đi khoảng 6 bậc độ lớn, hoặc khi bỏ mẹo DCGAN; R1 ngăn được sụp. Đổi tốc độ học thì không làm DCGAN hỏng.

**[52]** Độ mờ và nội suy: với 100 cặp ảnh, VAE nhỉnh hơn AE một chút nhưng bước đi kém đều hơn, nên vẫn chưa nói chung được là VAE nội suy mượt hơn; nội suy cầu giúp VAE. Độ mờ của VAE phụ thuộc mạnh vào hàm tái tạo: L1 cho FID 22,4 so với 38,2 của BCE. Lỗi của AE nằm ở bước lấy mẫu. Các cách cân bằng G và D phổ biến không vượt cấu hình gốc; chuẩn hóa phổ cho loss phẳng mà FID kém hơn. Chọn lại siêu tham số trên tập kiểm định không đổi thứ tự ba họ.

**[53]** Hướng tiếp theo, tất cả chưa làm, mỗi hướng xuất phát từ một kết quả đo: xác nhận ô tốt nhất của E15 bằng seed mới, kết hợp L1 với một cách giữ KL vừa phải vì E18 cho thấy hàm cho ảnh nét nhất lại làm mã xa tiên nghiệm, precision và recall trên bộ đặc trưng khác Inception, so với diffusion trên cùng decoder, và phát hiện bất thường bằng tỉ số likelihood.

---

## Tài liệu tham khảo và kết thúc

**[54 đến 56]** Tài liệu tham khảo, chỉ lướt qua.

**[57]** Nhóm em xin cảm ơn thầy và các bạn, và xin nhận câu hỏi.

---

## Phụ lục (chỉ mở khi được hỏi)

Slide 58 là mục lục phụ lục; bấm từng dòng để tới slide.

**[59]** *(anh Long)* Ảnh sinh theo z: AE ở z bằng 128 sinh ra nét rời, không thành chữ số, còn VAE vẫn ra chữ số. Nhóm suy luận Gaussian khớp lên mã 128 chiều của AE phủ cả vùng decoder chưa thấy, còn VAE ép mã về phân phối chuẩn.

**[60]** *(anh Long)* Đây là mã 2 chiều của 5 000 ảnh test, tô theo chữ số. Một số chữ số như 0, 1 và 7 thành cụm rõ, vùng giữa thì chồng lên nhau. Mã của VAE nằm gọn quanh gốc hơn mã của AE, đúng như số hạng KL kéo mã về phân phối chuẩn.

**[61]** *(chị Tươi)* Ảnh CelebA 64 nhân 64 do mô hình sinh, không phải ảnh dữ liệu: VAE cho khuôn mặt cân đối nhưng mờ, DCGAN rõ tóc và mắt hơn nhưng nhiều mặt lệch. FID 119 và 92,5, một seed, 20 epoch.

**[62]** *(anh Long)* Hai cặp ví dụ của E16, seed 0: hàng trên mỗi mô hình là nội suy tuyến tính, hàng dưới là nội suy cầu. Với cặp khác chữ số, các bước giữa của β-VAE dễ đọc thành chữ số thứ ba nhất.

**[63]** *(anh Tân)* Ảnh epoch 30 của E17, cùng nhiễu, seed 0: chuẩn hóa phổ sinh đủ dạng chữ số nhưng nét méo hơn cấu hình gốc, khớp với precision thấp hơn và recall cao hơn.

**[64]** *(em Nghĩa)* Để trả lời câu hỏi đổi siêu tham số thì sao, nhóm thiết kế khảo sát 104 lượt chia cho bốn người: mỗi biến thể đổi đúng một thứ so với cấu hình gốc, chạy ba seed và chọn theo tập kiểm định 5 000 ảnh. Lần chạy thử cho thấy SGD với tốc độ 10 mũ trừ 2 phân kỳ ngay epoch đầu, vì hàm mất mát cộng trên 784 pixel. Khảo sát đã chạy đủ 104 lượt, kết quả ở slide 47 và 48; hạn chế là cách đổi từng tham số không đo được tương tác giữa chúng.

**[65]** *(em Nghĩa)* Sơ đồ chi tiết luồng chạy: lệnh huấn luyện đọc file kế hoạch, mỗi lượt ghi một dòng nhật ký; lệnh đo sinh 10 000 ảnh rồi ghi thêm dòng đo; công cụ gộp nhật ký chỉ thêm dòng và từ chối khi hai lần chạy cùng cấu hình lệch số; bảng và số trong báo cáo sinh từ nhật ký đã gộp.

**[66]** *(anh Long)* Sơ đồ lớp của mã nguồn. Hai khối dùng chung là Encoder và Decoder. AE và VAE đều ghép một Encoder với một Decoder; VAE có thêm hàm reparameterize. Generator của DCGAN dùng lại đúng lớp Decoder rồi cộng tanh, Discriminator là một lớp riêng. CVAE kế thừa VAE, chỉ đổi số kênh vào của encoder và số chiều vào của decoder.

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
| Vì sao chữ số 1 có AUROC dưới 0,5? | Chị Tươi | Chữ số 1 ít nét nên sai số tái tạo nhỏ; mô hình sinh hay cho điểm tốt với dữ liệu đơn giản ngoài phân bố (Nalisnick 2019). Giải thích "ít nét" chưa được kiểm. E9: ở z bằng 8 và 128, chữ số 1 vẫn dưới 0,5. |
| Hướng nghiên cứu nào nên làm trước? | Em Nghĩa | Kết hợp L1 với cách giữ KL vừa phải (từ E18) và chạy lại ô tốt nhất của E15 bằng seed mới; β-VAE (E10) và nội suy cầu (E16) đã làm. |
| Vì sao nội suy cầu giúp VAE mà không giúp AE? | Anh Long | Nội suy cầu giữ chuẩn của mã gần mã điển hình của tiên nghiệm 𝒩(0, I). VAE được huấn luyện để mã theo tiên nghiệm này; tiên nghiệm của AE chỉ là Gaussian khớp sau huấn luyện (E16). |
| Loss D ổn định hơn có nghĩa GAN tốt hơn không? | Anh Tân | Không: chuẩn hóa phổ giảm dao động loss D khoảng 9 lần nhưng FID tăng từ 12,2 lên 17,9 (E17). |
| Sao không dùng luôn L1 cho VAE? | Chị Tươi | Có thể, E18 cho FID 22,4. Nhưng mọi so sánh chính đã chốt BCE trước khi chạy, nên nhóm báo L1 như kết quả bổ sung, không đổi so sánh chính. |
| Siêu tham số đã được chọn lại chưa? | Em Nghĩa | E9: 104 lượt chọn trên tập kiểm định; 60 epoch tốt nhất cho cả VAE và GAN, thứ tự ba họ không đổi. |
| Ba seed có đủ không? | Em Nghĩa | Cho so sánh chính thì E12 đã chạy năm seed: kiểm định hoán vị chính xác p bằng 0,0079 ở cả ba cặp (mức nhỏ nhất có thể), Welch p từ 2,3 nhân 10⁻¹¹ đến 3,7 nhân 10⁻⁸. |
| So cùng 30 epoch có thiệt cho AE, VAE không? | Em Nghĩa | E14 so ở cùng 200 giây GPU: AE chạy được 72 epoch, VAE 70, GAN chỉ 28, nhưng GAN vẫn tốt nhất. |
| Tiêu chí sụp đổ của E13 có bị chỉnh sau khi xem dữ liệu? | Em Nghĩa | Có, và báo cáo ghi rõ: bỏ epoch đầu vì ảnh còn mờ ở mọi cấu hình, thêm FD cuối vì entropy cao chưa chắc là ảnh tốt. |
