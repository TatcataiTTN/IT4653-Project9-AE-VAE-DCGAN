# Kịch bản báo cáo tiến độ 26/11/2026, nhóm 4 người

*Thời lượng dự kiến khoảng 10 phút. Số trong ngoặc vuông là số slide trong `tien_do_26-11.pdf` (12 slide). Mọi con số dưới đây đọc từ `nhat_ky_thi_nghiem.csv` lúc dựng slide (60 dòng: 24 lượt khảo sát chiều ẩn, 12 lượt GAN, 6 dòng nội suy và các lần đo). Phần mở rộng đang chạy; khi có số, slide được dựng lại và kịch bản cập nhật.*

| Người nói | Phần phụ trách | Slide | Thời lượng |
|---|---|---|---|
| **Trương Tuấn Nghĩa** | Mở đầu, tiến độ chung | 1, 2, 4 | khoảng 2 phút |
| **Trần Hoàng Long** | Thiết kế so sánh, Autoencoder và VAE | 3, 5, 6 | khoảng 3 phút |
| **Nguyễn Thu Tươi** | Cách đo FID, so sánh ba họ, phần mở rộng | 7 (nửa đầu) | khoảng 1,5 phút |
| **Đào Duy Tân** | GAN: bốn biến thể, đường loss, lưới ảnh | 7 (nửa sau), 8, 9 | khoảng 2,5 phút |
| **Trương Tuấn Nghĩa** | Tái lập, việc còn lại, kết thúc | 10, 11, 12 | khoảng 1 phút |

---

## Trương Tuấn Nghĩa: mở đầu và tiến độ

**[1]** Kính thưa thầy, thưa các bạn. Nhóm em làm Đề tài 9, mô hình sinh ảnh: so sánh Autoencoder, VAE và DCGAN. Nhóm gồm Trần Hoàng Long, Nguyễn Thu Tươi, Đào Duy Tân và em, Trương Tuấn Nghĩa.

**[2]** Tính theo thang điểm của đề, nhóm đã hoàn thành khoảng 65% công việc. Mỗi hạng mục có trọng số bằng điểm của tiêu chí trong đề; việc đã xong tính trọn, bản nháp tính một nửa, việc chưa bắt đầu tính 0, còn các lượt chạy tính theo số lượt đã có kết quả trên kế hoạch. Phần cài đặt và kết quả kỹ thuật đạt 35 trên 40, phần còn thiếu chủ yếu là báo cáo, slide cuối và tập bảo vệ. Nhóm có dùng Claude Code hỗ trợ viết mã, và đã khai trong README.

**[4]** Cả 36 lượt bắt buộc đã chạy xong: 24 lượt khảo sát chiều ẩn và 12 lượt GAN, mỗi cấu hình ba seed, không lượt nào hỏng. Phần mở rộng đang chạy trên Kaggle. Mọi lượt chạy trên GPU Tesla T4, PyTorch 2.11, chế độ tất định. Em xin mời bạn Long.

---

## Trần Hoàng Long: thiết kế so sánh, Autoencoder và VAE

**[3]** Ba mô hình dùng chung một decoder, từ véc tơ ẩn z dựng ra ảnh 28 nhân 28, và chỉ khác nhau ở hàm mục tiêu. Autoencoder chỉ cực tiểu sai số tái tạo. VAE thêm số hạng KL kéo phân phối của z về phân phối chuẩn, và lấy mẫu z qua reparameterization: z bằng mu cộng sigma nhân epsilon, nhờ vậy gradient đi được tới encoder. Cùng decoder, cùng 30 epoch, cùng seed 0, 1, 2, nên khác biệt đến từ hàm mục tiêu.

**[5]** Đây là sai số tái tạo trên tập test theo chiều ẩn, trung bình ba seed. Ở z bằng 2 hai mô hình gần như bằng nhau, cùng khoảng 0,0405. Từ z bằng 32 trở đi chúng tách ra: AE tiếp tục giảm, tới 0,000928 ở z bằng 128, còn VAE dừng ở khoảng 0,0061. Lý do là số hạng KL: ở z bằng 128, VAE chỉ dùng khoảng 31 chiều, các chiều còn lại bị kéo về phân phối chuẩn và không mang thông tin về ảnh.

**[6]** Với nội suy, nhóm lấy tám cặp ảnh test khác chữ số, nội suy 10 bước trong không gian ẩn rồi cho bộ phân loại đo độ tin cậy trên ảnh giải mã. Độ tin cậy trung bình của AE là 0,948, của VAE là 0,953; chênh lệch nằm trong độ lệch giữa ba seed. Điểm thấp nhất giữa đường của VAE lại thấp hơn: 0,631 so với 0,724. Vì vậy nhóm chưa thấy VAE nội suy mượt hơn AE như giả thuyết ban đầu. Trên hình, ảnh giữa đường của VAE mờ hơn, còn AE cho nét chồng lên nhau. Em xin mời bạn Tươi.

---

## Nguyễn Thu Tươi: cách đo và so sánh ba họ

**[7, hình bên trái]** FID đo khoảng cách giữa phân phối đặc trưng của 10 000 ảnh sinh và 10 000 ảnh test thật. Nhóm dùng Inception-v3 của torchvision, không phải bản TensorFlow của FID công bố, nên con số chỉ so sánh tương đối trong bài. Mọi mô hình dùng cùng số ảnh và cùng nhiễu lấy mẫu. Ở z bằng 32, GAN cho FID 12,2, VAE 38,2, AE 69,6, trung bình ba seed. Nhóm đo thêm khoảng cách Fréchet trên đặc trưng của bộ phân loại MNIST tự huấn luyện để kiểm chéo. Phần mở rộng gồm Fashion-MNIST, CelebA 64 nhân 64, phát hiện bất thường và sinh ảnh theo nhãn, đang chạy. Em xin mời bạn Tân.

---

## Đào Duy Tân: GAN

**[7, hình bên phải]** Bốn biến thể GAN, mỗi biến thể chỉ đổi một thứ so với baseline. Bỏ BatchNorm làm FID tăng từ 12,2 lên 25,7, khoảng 2,1 lần. Cho bộ phân biệt học nhanh hơn được 13,1, làm mượt nhãn thật về 0,9 được 12,5; hai mức này chênh với baseline chưa vượt độ lệch giữa các seed, nên nhóm chưa kết luận chúng tốt hơn hay kém hơn.

**[8]** Đây là đường loss của D và G, mỗi đường một seed. Không lượt nào trong 12 lượt bị hỏng. Khi bỏ BatchNorm, loss của G dao động mạnh ở đầu rồi mới ổn định. Khi D học nhanh, loss của D thấp hơn và loss của G cao hơn rõ, tức D đang thắng. Về mode collapse, bộ phân loại thấy đủ 10 trên 10 chữ số ở cả 12 lượt.

**[9]** Lưới ảnh ở cùng epoch 30, cùng seed 0. Ảnh của GAN nét nhất; VAE ra chữ số nhưng mờ; AE lấy z từ một phân phối Gaussian khớp với tập train nên nhiều ảnh không ra chữ số rõ ràng. Hình khớp với thứ tự FID. Em xin mời bạn Nghĩa.

---

## Trương Tuấn Nghĩa: tái lập và kế hoạch

**[10]** Đề yêu cầu cùng mã, cùng seed thì cùng con số. Nhóm chạy lại 7 lượt ở tài khoản Kaggle khác, cùng GPU và cùng phiên bản PyTorch: cả 7 trùng số đến chữ số cuối.

**[11]** Việc còn lại là báo cáo, slide cuối, kiểm tra README chạy lại được trên máy sạch và tập bảo vệ chéo. Phân công giữ như kế hoạch. Hạn nộp và ngày bảo vệ nhóm chờ thầy xác nhận.

**[12]** Nhóm em xin cảm ơn thầy và các bạn, và xin nhận câu hỏi.

---

## Câu hỏi dự kiến

| Câu hỏi | Ai trả lời | Trả lời ngắn |
|---|---|---|
| 65% tính thế nào? | Nghĩa | Trọng số lấy từ thang điểm của đề, trạng thái từng hạng mục ghi trong `tien_do.csv`, lượt chạy đếm từ nhật ký. Phần quy ước là bản nháp tính một nửa. |
| Vì sao VAE dừng giảm sai số từ z bằng 32? | Long | Số hạng KL phạt việc dùng thêm chiều; ở z bằng 128 chỉ khoảng 31 chiều có phương sai theo ảnh lớn hơn 0,01, các chiều khác sập về phân phối chuẩn. |
| Vì sao nội suy VAE không mượt hơn? | Long | Đo được: độ tin cậy trung bình gần bằng nhau, điểm thấp nhất của VAE thấp hơn. Một giải thích khả dĩ là ảnh giữa đường của VAE mờ nên bộ phân loại kém chắc chắn; nhóm chưa kiểm riêng. |
| Vì sao không dùng FID chuẩn? | Tươi | Kernel Kaggle chạy không có internet nên dùng trọng số Inception của torchvision; số chỉ so sánh trong bài, có thêm chỉ số trên bộ phân loại MNIST để kiểm chéo. |
| Vì sao bỏ BatchNorm làm FID tăng? | Tân | Đo được 25,7 so với 12,2, ba seed. Giải thích khả dĩ là BatchNorm giữ thang kích hoạt ổn định nên G và D học đều hơn; đây là suy luận, chưa kiểm riêng. |
| AE sinh ảnh bằng cách nào khi không có phân phối tiên nghiệm? | Long | Lấy z từ Gaussian có trung bình và hiệp phương sai của các mã trên tập train; vì phân bố mã thật không phải Gaussian nên nhiều mẫu rơi vào vùng decoder chưa học. |
