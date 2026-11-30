# Kịch bản bảo vệ bài tập lớn, Đề tài 9 (nhóm 4 người)

*Đọc liền lời phần chính mất khoảng 11 phút (140 từ mỗi phút); khi trình bày kèm chỉ vào hình sẽ lâu hơn, còn lại để hỏi đáp. Số trong ngoặc vuông là số slide trong `Slide_bao_ve.pdf` (37 slide: 30 slide chính, 7 slide phụ lục). Bộ slide đi đúng bốn chương của báo cáo: chương 1 slide 4 đến 7, chương 2 slide 8 đến 15, chương 3 slide 16 đến 24, chương 4 slide 25 đến 27. Tiêu đề slide ghi số mục của báo cáo và chủ đề; câu kết luận nằm ngay dưới. Slide 2 (mục lục) và chữ ở chân mỗi slide bấm được. Từ slide 31 là phụ lục, chỉ mở khi thầy hỏi. Mọi con số đọc từ `nhat_ky_thi_nghiem.csv`. Hướng phát triển là đề xuất, chưa làm.*

| Người nói | Phần phụ trách | Slide | Thời lượng |
|---|---|---|---|
| **Trương Tuấn Nghĩa** | Mở đầu, tổng quan, chương 1, kế hoạch và tái lập, hạn chế, chương 4 | 1 đến 7, 15, 24 đến 28, 30 | khoảng 4 phút |
| **Trần Hoàng Long** | Lý thuyết AE, VAE; dữ liệu; kiến trúc; kết quả E1, E2 | 8 đến 9, 12 đến 13, 16 đến 18 | khoảng 3 phút |
| **Đào Duy Tân** | Lý thuyết GAN, DCGAN; siêu tham số; kết quả E4; phân tích vì sao | 10, 14, 21, 23 | khoảng 2 phút |
| **Nguyễn Thu Tươi** | Thước đo FID; kết quả E3; phần mở rộng E5 đến E8 | 11, 19 đến 20, 22 | khoảng 2 phút |

Thứ tự nói: em Nghĩa [1 đến 7], anh Long [8 đến 9], anh Tân [10], chị Tươi [11], anh Long [12 đến 13], anh Tân [14], em Nghĩa [15], anh Long [16 đến 18], chị Tươi [19 đến 20], anh Tân [21], chị Tươi [22], anh Tân [23], em Nghĩa [24 đến 30].

**[1]** *(em Nghĩa)* Em chào thầy và các bạn. Nhóm em gồm bốn thành viên, trình bày Đề tài 9: so sánh ba họ mô hình sinh ảnh là autoencoder, VAE và DCGAN.

**[2]** Bài trình bày đi đúng bốn chương của báo cáo: giới thiệu và mục tiêu, cơ sở lý thuyết và phương pháp, thí nghiệm và thảo luận, kết luận. Ảnh bổ sung và khảo sát siêu tham số để ở phụ lục, nhóm mở khi thầy hỏi.

**[3]** Đây là toàn bộ bài trong một slide. Báo cáo trả lời ba câu hỏi: chiều ẩn ảnh hưởng thế nào tới AE và VAE, ba họ xếp hạng ra sao về chất lượng ảnh, và thành phần nào của DCGAN quan trọng. Cột phải là câu trả lời có số đo; các chương sau là bằng chứng.

---

## Chương 1. Giới thiệu và mục tiêu đo được

**[4]** *(em Nghĩa)* Chương 1: giới thiệu và mục tiêu đo được. Phần này nêu vì sao chọn đề tài, ai làm gì và năm mục tiêu đo được.

**[5]** Vì sao năm 2026 vẫn học ba mô hình ra đời từ năm 2014? Vì ý tưởng gốc của chúng vẫn nằm trong mô hình sinh hiện nay: diffusion dùng một dạng ELBO, rectified flow biến nhiễu thành ảnh như một decoder, FID vẫn là thước đo chuẩn. Câu hỏi của nhóm: cùng decoder, cùng dữ liệu, cùng ngân sách thì hàm mục tiêu nào cho ảnh tốt hơn, và vì sao. MNIST cho phép giữ cố định mọi thứ khác và chạy đủ ba seed cho mọi cấu hình.

**[6]** Mỗi thành viên phụ trách một họ mô hình hoặc một khâu và trình bày đúng phần mình làm: anh Long phụ trách AE và VAE, anh Tân phụ trách DCGAN, chị Tươi phụ trách đo chất lượng và phần mở rộng, em phụ trách bộ chạy, nhật ký và biên tập. Mọi số trong báo cáo và slide đọc từ nhật ký thí nghiệm.

**[7]** Trước khi chạy, nhóm đặt năm mục tiêu đo được, M1 đến M5. Mỗi mục so trung bình ba seed, và đạt hay không do mã tính từ nhật ký. Em xin mời anh Long.

---

## Chương 2. Cơ sở lý thuyết, dữ liệu và phương pháp

**[8]** *(anh Long)* Chương 2: cơ sở lý thuyết, dữ liệu và phương pháp. Phần này gồm lý thuyết của ba họ mô hình, dữ liệu, kiến trúc, cách huấn luyện và kế hoạch thí nghiệm.

**[9]** Autoencoder nén ảnh thành mã z rồi dựng lại, hàm mất mát là BCE. AE không có phân phối trên z, nên muốn sinh ảnh phải khớp một Gaussian lên mã huấn luyện. VAE cộng thêm KL giữa posterior xấp xỉ và phân phối chuẩn: tổng này bằng âm ELBO, một cận dưới của log-likelihood. Phép đổi biến z bằng μ cộng σ nhân ε cho gradient đi qua phép lấy mẫu. Cái giá là KL giới hạn lượng thông tin mã giữ về ảnh, điều kết quả E1 sẽ cho thấy. Em xin mời anh Tân.

**[10]** *(anh Tân)* GAN là trò chơi giữa bộ sinh G và bộ phân biệt D. Với G cố định, D tối ưu có dạng như dòng hai, và G tối ưu khi phân phối sinh trùng dữ liệu. Khi D thắng thế, gradient của hàm gốc tắt dần, nên G dùng loss không bão hòa. DCGAN thêm BatchNorm, LeakyReLU 0,2 ở D và Adam 2 nhân 10 mũ trừ 4, β1 bằng 0,5; biến thể bỏ BatchNorm trong E4 kiểm trực tiếp vai trò này. Em xin mời chị Tươi.

**[11]** *(chị Tươi)* Để so ảnh sinh với ảnh thật, nhóm khớp mỗi tập ảnh bằng một Gaussian trên đặc trưng rồi tính khoảng cách Fréchet. FID dùng đặc trưng Inception-v3 nên chỉ so sánh trong bài; FD-MNIST dùng bộ phân loại của nhóm. Histogram nhãn để phát hiện mode collapse, và mỗi thí nghiệm có thước đo riêng: độ tin cậy nội suy, AUROC, cond_acc. Mọi mô hình chấm trên cùng 10 000 ảnh, cùng nhiễu. Em xin mời anh Long.

**[12]** *(anh Long)* Trước khi vào kiến trúc, đây là dữ liệu. MNIST và Fashion-MNIST cùng khổ 28 nhân 28, mười lớp. Tập huấn luyện 60 000 ảnh được tách thành 55 000 để học và 5 000 để kiểm định; 10 000 ảnh test chỉ dùng để đo. Fashion-MNIST có vân vải, dây giày, nên khó sinh hơn nét chữ số.

**[13]** Ba mô hình dùng chung một decoder: một lớp tuyến tính, rồi hai lớp tích chập chuyển vị bước 2 đưa bản đồ 7 nhân 7 lên 14 rồi 28. Dòng công thức cho thấy cách tính kích thước. Ở z bằng 32, AE có khoảng 473 nghìn tham số, VAE 574 nghìn vì thêm một đầu cho log σ bình phương. Em xin mời anh Tân.

**[14]** *(anh Tân)* Siêu tham số được đặt trước mọi lượt chạy, theo bài gốc: AE và VAE dùng Adam mặc định với tốc độ học 10 mũ trừ 3; GAN dùng 2 nhân 10 mũ trừ 4 và β1 bằng 0,5 như bài DCGAN; batch 128, 30 epoch. Tập test chỉ dùng để báo cáo, không dùng để chọn. Xin mời em Nghĩa.

**[15]** *(em Nghĩa)* Bảng là kế hoạch: E1 khảo sát chiều ẩn, E2 nội suy, E3 so sánh ba họ, E4 bốn biến thể GAN, E5 đến E8 là phần mở rộng. Cả 59 lượt đã chạy xong, không lượt nào hỏng. Mỗi lượt đặt seed và bật chế độ tất định; các lượt chạy lại ở tài khoản Kaggle khác đều cho đúng cùng số. Em xin mời anh Long.

---

## Chương 3. Thí nghiệm, phân tích và thảo luận

**[16]** *(anh Long)* Chương 3: thí nghiệm, phân tích và thảo luận. Mục 3.1 trình bày kết quả từng thí nghiệm, mục 3.2 giải thích vì sao và nêu hạn chế.

**[17]** Sai số tái tạo của AE giảm đều khi tăng chiều ẩn, từ 0,0405 ở z bằng 2 xuống 0,000928 ở z bằng 128. VAE giảm tới z bằng 32 rồi dừng ở khoảng 0,006. Ở z bằng 128, VAE chỉ dùng khoảng 31 chiều. Ở z bằng 2, hai mô hình bằng nhau trong nhiễu.

**[18]** Nội suy giữa hai chữ số: độ tin cậy trung bình của VAE là 0,953, của AE là 0,948, chênh lệch nằm trong độ lệch giữa các seed. Điểm thấp nhất giữa đường của VAE còn thấp hơn, 0,631 so với 0,724. Vì vậy nhóm không kết luận VAE nội suy mượt hơn AE. Em xin mời chị Tươi.

**[19]** *(chị Tươi)* Ở z bằng 32, GAN có FID 12,2, VAE 38,2, AE 69,6, trung bình ba seed; FD-MNIST xếp cùng thứ tự. Hình bên phải là bốn biến thể GAN: bỏ BatchNorm làm FID tăng lên 25,7, khoảng 2,1 lần baseline; hai biến thể còn lại nằm trong nhiễu.

**[20]** Lưới ảnh ở cùng epoch 30 và cùng nhiễu: GAN nét nhất, VAE ra chữ số nhưng mờ, nhiều ảnh của AE không ra chữ số rõ. Hình khớp với thứ tự FID. Em xin mời anh Tân.

**[21]** *(anh Tân)* Không lượt nào trong 12 lượt GAN bị hỏng. Đường loss cho thấy khi D học nhanh, loss của D thấp và loss của G cao, tức D thắng thế. Cả bốn biến thể đều sinh đủ 10 chữ số, nên không thấy mode collapse. Em xin mời chị Tươi.

**[22]** *(chị Tươi)* Phần mở rộng kiểm xem kết luận có giữ không. Trên Fashion-MNIST và CelebA, GAN vẫn có FID thấp nhất; riêng Fashion-MNIST, FID và FD xếp AE, VAE ngược nhau nên nhóm báo cáo cả hai. Phát hiện bất thường cho AUROC trung bình 0,704, nhưng chữ số 1 chỉ 0,109, dưới mức ngẫu nhiên: chữ số lạ đơn giản lại được tái tạo tốt hơn chữ số quen. CGAN sinh đúng chữ số được yêu cầu ở 99,25% ảnh. Em xin mời anh Tân.

**[23]** *(anh Tân)* Bảng gom bốn giải thích. Một, KL dừng quanh 26 nat và VAE chỉ dùng 31 trên 128 chiều, nên KL giới hạn thông tin mã. Hai, ảnh giữa đường nội suy của VAE mờ vì decoder trả về nét trung bình, và điểm giữa đường có chuẩn nhỏ hơn mã điển hình. Ba, AE và VAE học bằng BCE từng pixel nên ra ảnh trung bình, còn D của GAN phạt ảnh mờ. Bốn, bỏ BatchNorm làm mất cơ chế giữ thang kích hoạt, ảnh epoch 1 có sọc. Cả bốn là suy luận của nhóm, chưa kiểm bằng thí nghiệm riêng. Xin mời em Nghĩa.

**[24]** *(em Nghĩa)* Nhóm nêu rõ bốn hạn chế. Mỗi cấu hình mới có ba seed, nên chênh lệch cỡ một độ lệch chuẩn không đủ để kết luận. FID dùng Inception của torchvision nên chỉ so sánh trong bài. Ngân sách cố định 30 epoch, siêu tham số không chọn lại cho từng mô hình. Histogram nhãn phụ thuộc sai số của bộ phân loại.

---

## Chương 4. Kết luận và hướng phát triển

**[25]** *(em Nghĩa)* Chương 4: kết luận và hướng phát triển. Phần cuối đối chiếu năm mục tiêu và nêu hướng phát triển.

**[26]** Bốn trên năm mục tiêu đạt. M1 không đạt vì ở z bằng 2 AE và VAE bằng nhau. M3 đạt theo định nghĩa nhưng chênh lệch nằm trong nhiễu. Hạn chế lớn nhất là mới ba seed mỗi cấu hình.

**[27]** Từ chính các kết quả này, nhóm đề xuất năm hướng, tất cả chưa làm. Mỗi hướng xuất phát từ một con số đo được.

---

## Tài liệu tham khảo và kết thúc

**[28 đến 29]** Tài liệu tham khảo, chỉ lướt qua.

**[30]** Nhóm em xin cảm ơn thầy và các bạn, và xin nhận câu hỏi.

---

## Phụ lục (chỉ mở khi được hỏi)

Slide 31 là mục lục phụ lục, bấm từng dòng để tới slide.

**[32]** *(anh Long)* Ảnh sinh theo z: AE ở z bằng 128 sinh ra nét rời, không thành chữ số, còn VAE vẫn ra chữ số. Nhóm suy luận Gaussian khớp lên mã 128 chiều của AE phủ cả vùng decoder chưa thấy, còn VAE ép mã về phân phối chuẩn.

**[33]** *(anh Long)* Đây là mã 2 chiều của 5 000 ảnh test, tô theo chữ số. Một số chữ số như 0, 1 và 7 thành cụm rõ, vùng giữa thì chồng lên nhau. Mã của VAE nằm gọn quanh gốc hơn mã của AE, đúng như số hạng KL kéo mã về phân phối chuẩn.

**[34]** *(anh Long)* Vì sao AE tái tạo tốt hơn VAE từ z bằng 32? Tách âm ELBO thành hai phần: KL tăng theo z rồi dừng quanh 26 nat ở z bằng 32 và 128, BCE cũng không giảm thêm. Nhóm suy luận KL đặt một ngân sách thông tin cho mã; khảo sát β trong E9 sẽ kiểm điều này.

**[35]** *(chị Tươi)* Ảnh CelebA 64 nhân 64 do mô hình sinh, không phải ảnh dữ liệu: VAE cho khuôn mặt cân đối nhưng mờ, DCGAN rõ tóc và mắt hơn nhưng nhiều mặt lệch. FID 119 và 92,5, một seed, 20 epoch.

**[36]** *(chị Tươi)* Với mô hình có nhãn, CGAN sinh đúng chữ số được yêu cầu ở 99,25% ảnh, CVAE ở 96,72%. Mỗi hàng của lưới là một chữ số.

**[37]** *(em Nghĩa)* Để trả lời câu hỏi đổi siêu tham số thì sao, nhóm thiết kế khảo sát 104 lượt chia cho bốn người: mỗi biến thể đổi đúng một thứ so với cấu hình gốc, chạy ba seed và chọn theo tập kiểm định 5 000 ảnh. Lần chạy thử cho thấy SGD với tốc độ 10 mũ trừ 2 phân kỳ ngay epoch đầu, vì hàm mất mát cộng trên 784 pixel. Khảo sát này đang chạy trên tài khoản của từng người; hạn chế là cách đổi từng tham số không thấy được tương tác giữa chúng.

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
