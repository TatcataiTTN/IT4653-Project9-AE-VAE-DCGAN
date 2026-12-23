# Kịch bản bản rút gọn 12 slide, Đề tài 9 (dùng khi cần trình bày ngắn)

*Bản rút gọn `Slide_rut_gon_12_slide.pdf` có 12 slide (đề bài quy định slide bảo vệ 8–12 slide); bản nộp chính là bộ đầy đủ 66 slide. Phần nói khoảng 14 phút nếu nói khoảng 140 từ mỗi phút; thời gian còn lại dành cho hỏi đáp. Bộ đầy đủ 66 slide là `Slide_bao_ve.pdf`, kịch bản ở `Kich_ban_bao_ve.md`. Mọi con số trên slide đọc từ `nhat_ky_thi_nghiem.csv`. Số trong ngoặc vuông là số slide.*

| Người nói | Phần phụ trách | Slide | Thời lượng |
|---|---|---|---|
| **Trương Tuấn Nghĩa** | Mở đầu, phân công; kết luận | 1, 2, 12 | khoảng 3 phút |
| **Đào Duy Tân** | Hàm mất mát của ba họ; GAN hỏng khi nào (E11); cân bằng G và D (E17) | 3, 8, 10 | khoảng 4 phút |
| **Trần Hoàng Long** | Chiều ẩn (E1); nội suy (E2); nội suy cầu (E16) | 4, 5, 9 | khoảng 3,5 phút |
| **Nguyễn Thu Tươi** | FID ba họ và biến thể GAN (E3, E4); ảnh sinh (E3); độ mờ của VAE (E18) | 6, 7, 11 | khoảng 3,5 phút |

Thứ tự nói: em Nghĩa [1, 2], anh Tân [3], anh Long [4, 5], chị Tươi [6, 7], anh Tân [8], anh Long [9], anh Tân [10], chị Tươi [11], em Nghĩa [12].

**Kiểm tra chéo.** Slide 8 (E11) do em Nghĩa thiết kế và chạy, anh Tân trình bày; em Nghĩa đã kiểm tra lời nói. Slide 9, 10, 11 (E16, E17, E18): mã và lượt chạy do em Nghĩa làm, người nói phụ trách giải thích và trả lời câu hỏi. Câu hỏi thường gặp của từng người ở `docs/cau-hoi-bao-ve.md`.

**[1]** *(em Nghĩa)* Em chào thầy và các bạn. Nhóm em gồm bốn thành viên, trình bày Đề tài 9: so sánh ba họ mô hình sinh ảnh là autoencoder, VAE và DCGAN trên MNIST, cùng một decoder và cùng ngân sách huấn luyện, kèm Fashion-MNIST và CelebA ở phần mở rộng.

**[2]** Mỗi người phụ trách một phần của đề bài và một thí nghiệm bổ sung. Anh Long làm AE và VAE, thêm E16 về nội suy cầu. Anh Tân làm DCGAN và các biến thể, thêm E17 về cân bằng G và D. Chị Tươi làm phần đo chất lượng và mở rộng, thêm E18 về độ mờ của VAE. Em làm bộ chạy, nhật ký, Fashion-MNIST và đợt kiểm chứng E10 đến E15, đồng thời viết mã và chạy các lượt E9 đến E18 trên Kaggle. Mỗi người kiểm tra chéo bài của một người khác, tỉ lệ đóng góp mỗi người 25%. Em xin mời anh Tân.

**[3]** *(anh Tân)* Bảng gom hàm mất mát của ba họ. AE chỉ tái tạo từng pixel bằng BCE. VAE cộng thêm KL với phân phối chuẩn, tổng bằng âm ELBO; để gradient đi qua phép lấy mẫu, nhóm viết z bằng μ cộng σ nhân ε, phần ngẫu nhiên tách khỏi tham số. GAN không có hàm tái tạo: D học phân biệt thật giả, G dùng dạng âm log D để không mất gradient khi D thắng. Ba hình dưới là loss thật theo epoch: BCE của AE giảm đều, KL của VAE đứng quanh 26 nat, còn loss của D và G đi ngang chứ không về mức cân bằng lý thuyết.

**[4]** *(anh Long)* E1 khảo sát chiều ẩn 2, 8, 32, 128 với ba seed, tổng 24 lượt. Ở z bằng 2, AE và VAE gần bằng nhau. Từ z bằng 32, sai số của AE tiếp tục giảm, còn VAE gần như đứng yên. Lý do là số hạng KL giới hạn lượng thông tin mã giữ lại: ở z bằng 128, VAE chỉ dùng khoảng 31 chiều, các chiều còn lại sập về prior. E10 kiểm giải thích này bằng cách đổi trọng số β của KL: số chiều VAE thực sự dùng đi theo β chứ không theo z.

**[5]** Đề bài yêu cầu nội suy tuyến tính giữa hai ảnh, đặt AE cạnh VAE. Hình là hai cặp ví dụ, AE trên, VAE dưới. Với tám cặp ảnh, độ tin cậy trung bình của hai mô hình ngang nhau, nhưng độ tin cậy thấp nhất giữa đường của VAE còn kém hơn AE: 0,631 so với 0,724. Vì vậy nhóm chưa kết luận được VAE nội suy mượt hơn AE, và đo lại trên 100 cặp ở E16, em sẽ nói ở slide 9. Em xin mời chị Tươi.

**[6]** *(chị Tươi)* Ở z bằng 32, FID trên 10 000 ảnh sinh là 12,2 cho GAN, 38,2 cho VAE và 69,6 cho AE; khoảng cách lớn hơn độ lệch chuẩn hàng chục lần. Bên phải là E4: trong ba thay đổi so với cấu hình DCGAN gốc, chỉ bỏ BatchNorm làm FID tăng rõ, gấp 2,1 lần; đổi tốc độ học của D hay làm mượt nhãn gần như không đổi FID. Không lượt nào của E4 hỏng. FID ở đây dùng Inception-v3 của torchvision nên chỉ so sánh tương đối trong bài.

**[7]** Lưới ảnh của ba mô hình ở cùng epoch 30, cùng seed, cùng nhiễu. Ảnh GAN nét, ảnh VAE mờ, ảnh AE đứt nét hoặc không ra chữ số. AE lấy mẫu từ một Gaussian khớp lên mã huấn luyện, nhưng mã của AE không có dạng Gaussian, nên nhiều điểm lấy mẫu rơi ra ngoài vùng decoder đã học. Em xin mời anh Tân.

**[8]** *(anh Tân)* Vì E4 không có lượt nào hỏng, E11 cố ý làm GAN hỏng để có bằng chứng cho phần bình luận bất ổn định mà đề bài yêu cầu. Bỏ cùng lúc BatchNorm và giá trị Adam của DCGAN, tức dùng lr 10 mũ trừ 3 và β1 bằng 0,9, thì cả ba seed sụp còn một kiểu ảnh, chỉ một lớp, FID 344; D thắng tuyệt đối sau vài trăm bước. Thêm phạt R1, tức phạt chuẩn gradient của D trên ảnh thật, cứu được cả ba seed: đủ 10 lớp, FID 62. Kiểu hỏng thứ hai là loss bão hòa: với D bằng sigma của logit a, đạo hàm theo a là âm sigma a, tiến về 0 khi D chắc chắn ảnh là giả, nên gradient của G nhỏ đi khoảng năm bậc. Em xin mời anh Long.

**[9]** *(anh Long)* E16 đo lại nội suy trên 100 cặp ảnh và năm seed. Nội suy tuyến tính kéo mã về gần gốc: ở giữa đường, chuẩn của mã VAE hụt 27%, gần mức 29% mà lý thuyết dự đoán cho hai vectơ Gauss độc lập. Nội suy cầu đi trên cung tròn nên giữ chuẩn, chỉ hụt 7%, và làm độ tin cậy thấp nhất của VAE tăng 0,019, khoảng tin cậy không chứa 0. Với AE thì không khác, vì Gaussian của AE chỉ là xấp xỉ khớp sau huấn luyện. Trên 100 cặp, VAE nhỉnh hơn AE một chút nhưng bước đi kém đều hơn. Em xin mời anh Tân.

**[10]** *(anh Tân)* E17 thử các cách cân bằng G và D thường dùng, mỗi lần đổi một thứ: D hẹp hoặc rộng gấp đôi, TTUR, β1 bằng 0 hoặc 0,9, và chuẩn hóa phổ ở D. Không biến thể nào tốt hơn cấu hình gốc rõ ràng, và không lượt nào hỏng. Đáng chú ý nhất là chuẩn hóa phổ: loss của D gần như phẳng, dao động giảm khoảng 9 lần, nhưng FID lại xấu đi từ 12,2 lên 17,9. Loss ổn định chưa chắc ảnh đã tốt, nên khi huấn luyện GAN cần theo dõi FID chứ không chỉ nhìn loss. Em xin mời chị Tươi.

**[11]** *(chị Tươi)* E18 hỏi ảnh VAE mờ là do bản chất của VAE hay do chọn hàm tái tạo. Nhóm thử bốn hàm: BCE, MSE, L1 và Gauss với σ học được. Chỉ đổi BCE sang L1, FID của VAE giảm từ 38,2 xuống 22,4 và ảnh nét gần gấp đôi. Lý do: BCE và MSE cho decoder trả về trung bình có điều kiện, tức một ảnh xám pha nhiều nét; L1 cho trung vị, mà pixel MNIST gần như chỉ đen hoặc trắng nên trung vị nét hơn. Với AE, FID gần như không đổi theo hàm tái tạo, từ 67,8 đến 71,6, nên lỗi của AE nằm ở bước lấy mẫu chứ không ở độ mờ. VAE tốt nhất vẫn kém GAN. Em xin mời em Nghĩa.

**[12]** *(em Nghĩa)* Tóm lại năm câu hỏi của nhóm. Chiều ẩn: AE tái tạo tốt hơn VAE từ z bằng 32 vì KL giới hạn thông tin. Xếp hạng: GAN tốt nhất, rồi VAE, rồi AE. Thứ hạng này vững khi tăng lên năm seed, với kiểm định hoán vị p bằng 0,0079 ở cả ba cặp; vững khi cho mỗi mô hình cùng 200 giây GPU; và vững khi chọn lại siêu tham số trên tập kiểm định ở E9. Thành phần quan trọng của DCGAN là BatchNorm; GAN hỏng khi dùng loss bão hòa hoặc bỏ các lựa chọn của DCGAN. Độ mờ của VAE phần lớn do hàm tái tạo, và nội suy cầu giúp VAE. Kế hoạch có 398 lượt, tất cả đều có trong nhật ký; báo cáo, mã và nhật ký ở kho GitHub của nhóm. Nhóm em xin cảm ơn thầy và các bạn đã lắng nghe.
