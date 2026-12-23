# BTL Học sâu – Đề tài 9: Mô hình sinh (Autoencoder → VAE → GAN)

Trường Công nghệ Thông tin và Truyền thông, Đại học Bách khoa Hà Nội. Môn Học sâu và ứng dụng (IT4653).

**Trạng thái (23/12/2026): đã xong, bản nộp.**
- **Mã:** AE, VAE, DCGAN, CVAE, CGAN, các chỉ số đánh giá và bộ chạy cho 18 thí nghiệm (E1 đến E18) đã hoàn thành. Có 78 kiểm thử.
- **Kế hoạch:** `ke_hoach_lan_chay.csv` có 398 lượt huấn luyện:
  - 59 lượt theo đề bài: 36 bắt buộc (E1, E4) và 23 mở rộng (E5 đến E8);
  - 339 lượt làm thêm: E9 khảo sát siêu tham số 104 lượt, E10 đến E15 kiểm chứng 163 lượt, E16 đến E18 đo trực tiếp 72 lượt.
- **Nhật ký:** `nhat_ky_thi_nghiem.csv` có 877 dòng, phủ đủ 398/398 lượt của kế hoạch. Trong đó 874 dòng `ok` và 3 dòng `diverged`; ba dòng này là các lượt E9 dùng SGD với lr 10⁻², phân kỳ ngay epoch đầu và được giữ lại như một kết quả. Số dòng nhiều hơn số lượt vì mỗi lần đo (FID, đo theo mốc epoch, chạy lại để kiểm tra tái lập) cũng ghi thêm một dòng.
- **Tài liệu nộp** (ở `tai_lieu_nop/`): báo cáo với thân bài 12 trang (chương 1 đến 4; đề bài quy định 8 đến 12 trang không tính phụ lục), chi tiết E9 đến E18 ở Phụ lục F; mục 1.2 có bảng phân công chi tiết từng thành viên; slide bảo vệ đầy đủ 66 slide (57 slide chính và 9 slide phụ lục) kèm kịch bản khoảng 31 phút. Có thêm bản rút gọn 12 slide (`Slide_rut_gon_12_slide.pdf`, tùy chọn) cho buổi trình bày ngắn.

Mọi lượt chính thức chạy trên GPU T4 của Kaggle, bằng các tài khoản của Nghĩa; tên kernel ghi ở `config_json.kaggle_kernel` của từng dòng nhật ký. README phải luôn khớp với mã thật: đề bài trừ 15 điểm nếu không chạy lại được mã theo README.

## Nhóm và phân công
| Họ tên | MSSV | GitHub | Phụ trách | Đọc kỹ mã ở | Kiểm tra chéo bài của |
|---|---|---|---|---|---|
| Trần Hoàng Long | 20251057M | `kirazero17` | Autoencoder và VAE: chiều ẩn (E1), nội suy và bản đồ ẩn (E2); đợt ba: giải thích và trình bày E16 (nội suy cầu); E9 phần VAE, AE | `src/ae_vae/` | Chị Tươi |
| Đào Duy Tân | 20251334M | `daoduytan280501` | DCGAN: bốn cấu hình (E4), mode collapse; đợt ba: giải thích và trình bày E17 (cân bằng G và D); E9 phần GAN | `src/gan/` | Anh Long |
| Trương Tuấn Nghĩa | 20251196M | `TatcataiTTN` | Kho mã, bộ chạy, nhật ký, bảng và hình tự động; Fashion-MNIST (E5); biên tập báo cáo và slide; đợt hai E10–E15 (thiết kế, mã, 163 lượt, phân tích); đợt ba và E9: viết mã, chạy 176 lượt trên Kaggle, bảng và hình | `src/runner.py`, `src/data.py`, `src/stats.py`, `tools/` | Anh Tân |
| Nguyễn Thu Tươi | 20261230M | `tuoinguyen261230m` | Đo chất lượng ảnh (FID, bộ phân loại, FD-MNIST); phần mở rộng: CelebA (E6), phát hiện bất thường (E7), sinh theo nhãn (E8); đợt ba: giải thích và trình bày E18 (độ mờ của VAE); E9 phần bất thường | `src/eval/` | Em Nghĩa |

Bảng trên khớp Bảng B.1 của báo cáo. Tỉ lệ đóng góp ở Bảng B.1: mỗi người 25%. Mỗi người phụ trách một phần của đề bài và thêm một thí nghiệm bổ sung (Long E16, Tân E17, Tươi E18, Nghĩa đợt hai E10–E15). Câu hỏi đọc mã của từng người ở `docs/HUONG_DAN_DOC_MA.md`, câu hỏi tập bảo vệ ở `docs/cau-hoi-bao-ve.md`.

## Mục tiêu
Nhóm so sánh Autoencoder, VAE và DCGAN trên cùng dữ liệu, với cùng một decoder và cùng ngân sách huấn luyện, để làm rõ đánh đổi giữa độ nét ảnh, khả năng sinh ảnh mới và độ ổn định khi huấn luyện. Năm mục tiêu đo được (M1 đến M5) đã được đặt trước khi chạy, ở mục 1.3 của báo cáo. Thiết kế từng thí nghiệm và đối chiếu với yêu cầu của đề nằm ở mục 2.3 (Bảng 2.3, danh mục thí nghiệm) và chương 3 của báo cáo.

## Kết quả chính và ý nghĩa
Mọi số dưới đây đọc từ `results/tong_hop/tong_hop.md`, `results/dot2/bang_dot2.md` và `results/dot3/bang_dot3.md`; ba file này sinh từ nhật ký bằng các lệnh ở mục "Sinh bảng và hình". Mặc định số là trung bình 3 seed, z = 32, sau 30 epoch.

| Câu hỏi | Kết quả đo | Ý nghĩa |
|---|---|---|
| Chiều ẩn ảnh hưởng thế nào tới tái tạo? (E1) | MSE của AE giảm đều từ 0,0405 (z = 2) xuống 0,000928 (z = 128). VAE giảm tới z = 32 (0,00618) rồi gần như đứng yên (0,00609 ở z = 128). Ở z = 2 hai mô hình ngang nhau trong nhiễu. | Thêm chiều ẩn chỉ giúp AE. VAE bị số hạng KL giới hạn lượng thông tin mã giữ lại; E10 xác nhận điều này: số chiều VAE thực sự dùng đi theo β chứ không theo z (khoảng 31 chiều ở cả z = 32 và z = 128 khi β = 1). |
| Họ nào sinh ảnh gần ảnh thật nhất? (E3, E12, E14, E9) | FID: GAN 12,2, VAE 38,2, AE 69,6. Thứ tự vững khi tăng lên 5 seed (kiểm định hoán vị chính xác p = 0,0079, mức nhỏ nhất có thể), khi so ở cùng 200 giây GPU, và khi chọn lại siêu tham số trên tập kiểm định (60 epoch: 8,6; 34,7; 70,2). | Khoảng cách đến từ hàm mục tiêu, không phải do chỉnh siêu tham số hay số epoch. Lưu ý thứ tự chỉ đúng từ epoch 5: ở epoch 1 GAN kém nhất. |
| GAN thắng vì từng ảnh đẹp hơn hay vì đa dạng hơn? (E12) | Recall của GAN cao nhất (0,913); precision cao nhất lại thuộc về VAE (0,804). | Ưu thế của GAN nằm ở độ phủ dữ liệu, trái với cách hiểu quen thuộc. Nhận xét này mới đo trên đặc trưng Inception. |
| Thành phần nào của DCGAN quan trọng? (E4) | Chỉ bỏ BatchNorm làm FID tăng rõ (25,7, gấp 2,11 lần); lr của D 10⁻³ và nhãn thật 0,9 nằm trong nhiễu. | BatchNorm là mẹo không thể bỏ của DCGAN trên bài này. |
| GAN hỏng khi nào? (E11, E13, E15) | Loss bão hòa làm gradient của G nhỏ đi khoảng 5 bậc độ lớn, và kết cục phụ thuộc seed (FID 325,7; 32,5; 351,7). Bỏ cùng lúc ba mẹo DCGAN làm cả 3 seed sụp còn 1 lớp; thêm phạt R1 thì cứu được (đủ 10 lớp, FID 62,1). Lưới 16 cặp lr của G và D: 0/48 lượt hỏng. | Các sự cố lý thuyết (gradient biến mất, mode collapse, bất ổn định) đều tái hiện được và có nguyên nhân rõ. Với đủ mẹo DCGAN, vùng tốc độ học ổn định trên MNIST rộng hơn dự đoán. |
| Cân bằng G và D có giúp không? (E17) | Không cách nào vượt cấu hình gốc. Chuẩn hóa phổ giảm dao động loss của D khoảng 9 lần nhưng FID kém hơn (17,9 so với 12,2); β₁ = 0,9 kém nhất (21,3). | Loss ổn định không có nghĩa là ảnh tốt; cần theo dõi FID hoặc precision và recall trong lúc huấn luyện. |
| Vì sao ảnh VAE mờ? (E18, E10) | Đổi hàm tái tạo từ BCE sang L1 làm FID của VAE giảm từ 38,2 xuống 22,4. MSE làm KL lấn át (chỉ 17,7 chiều hoạt động) và cho ảnh mờ nhất. β lớn cũng làm ảnh mờ và kém đa dạng. | Độ mờ một phần do chọn hàm tái tạo, không chỉ do bản chất VAE. Đây là thay đổi duy nhất trong các lần thử thu hẹp được khoảng cách với GAN. |
| VAE có nội suy mượt hơn AE không? (E2, E16) | Với 8 cặp (E2) thì chưa kết luận được. Với 100 cặp và 5 seed (E16), VAE nhỉnh hơn ở độ tin cậy thấp nhất (+0,012 khi nội suy tuyến tính) nhưng bước đi kém đều hơn (step_cv 0,231 so với 0,132). Nội suy cầu giúp VAE (+0,019), không giúp AE. | Không thể nói chung rằng VAE nội suy mượt hơn. Nội suy tuyến tính kéo mã vào gần gốc (chuẩn hụt khoảng 27% ở giữa đường); nội suy cầu giữ chuẩn nên hợp với VAE. |
| Phần mở rộng (E5 đến E8) | Fashion-MNIST: GAN vẫn tốt nhất (FID 22,6). CelebA 64×64, 1 seed: GAN 92,5, VAE 119. Phát hiện bất thường bằng AE: AUROC trung bình 0,704, riêng chữ số 1 chỉ 0,109. Sinh theo nhãn: độ chính xác theo nhãn CGAN 0,9925, CVAE 0,9672. | Thứ tự các họ giữ trên dữ liệu khó hơn. Sai số tái tạo không phải thước đo bất thường đáng tin: chữ số đơn giản lại được tái tạo tốt hơn cả chữ số quen. |

Bốn trên năm mục tiêu đặt trước đạt. M1 (AE tái tạo tốt hơn VAE ở mọi z) không đạt, vì ở z = 2 hai mô hình ngang nhau trong nhiễu.

**Hạn chế.**
- FID dùng Inception-v3 của torchvision, nên chỉ so được giữa các mô hình trong bài này.
- CelebA, CVAE và CGAN chỉ chạy một seed.
- Ô tốt nhất của E15 (FID 9,9) được chọn sau khi xem cả lưới, nên cần chạy lại với seed mới.
- Một số giải thích mới khớp với số đo, chưa có thí nghiệm riêng.

Chi tiết ở chương 3 và chương 4 của báo cáo.

## Danh mục thí nghiệm
| Mã | Câu hỏi | Lượt huấn luyện | Kết quả ở |
|---|---|---|---|
| E1 | Chiều ẩn z ∈ {2, 8, 32, 128} ảnh hưởng tới tái tạo của AE, VAE | 24 | `results/tong_hop/` |
| E2 | Nội suy và bản đồ ẩn 2D (dùng mô hình E1) | 0 | `results/E2/`, `results/tong_hop/` |
| E3 | Ba họ sinh ảnh tốt đến đâu (FID, FD-MNIST, dùng mô hình E1, E4) | 0 | `results/tong_hop/` |
| E4 | DCGAN baseline và ba cấu hình khác (bỏ BatchNorm, lr D 10⁻³, nhãn thật 0,9) | 12 | `results/tong_hop/` |
| E5 | Kết quả có giữ trên Fashion-MNIST | 9 | `results/tong_hop/` |
| E6 | VAE và GAN trên CelebA 64×64 (1 seed) | 2 | `results/tong_hop/` (không lưu ảnh CelebA) |
| E7 | AE phát hiện bất thường, mỗi lượt bỏ một chữ số khỏi tập huấn luyện | 10 | `results/tong_hop/` |
| E8 | Sinh theo nhãn: CVAE, CGAN | 2 | `results/tong_hop/` |
| E9 | Khảo sát siêu tham số trên tập kiểm định (đổi từng tham số quanh cấu hình gốc) | 104 | `results/dot3/` |
| E10 | VAE: đường rate–distortion theo β, tăng dần KL, free bits | 52 | `results/dot2/` |
| E11 | Tái hiện ba sự cố của GAN và R1 | 21 | `results/dot2/` |
| E12 | So sánh chính với 5 seed, đo ở epoch 1, 5, 10, 20, 30; precision, recall | 15 | `results/dot2/` |
| E13 | Tiến trình sụp đổ theo từng 100 bước (60 epoch) | 12 | `results/dot2/` (có GIF) |
| E14 | So sánh ở cùng 200 giây GPU | 15 | `results/dot2/` |
| E15 | Bản đồ lr của G × lr của D (lưới 4 × 4) | 48 | `results/dot2/` |
| E16 | Nội suy tuyến tính và nội suy cầu trên 100 cặp, 5 seed | 30 | `results/dot3/`, `results/E16/` |
| E17 | Cân bằng G và D: độ rộng D, TTUR, β₁, chuẩn hóa phổ | 18 | `results/dot3/` |
| E18 | Hàm tái tạo (BCE, MSE, L1, Gauss σ học) và độ mờ | 24 | `results/dot3/` |

Tổng 398 lượt huấn luyện. Thứ tự đánh số: E9 có trong kế hoạch từ đầu nhưng chạy cùng E16 đến E18, nên báo cáo trình bày E9 ở mục 3.3 và Phụ lục F.

## Cấu trúc thư mục
```
IT4653-Project9-AE-VAE-DCGAN/
├── README.md                    file này
├── requirements.txt             thư viện và phiên bản đã kiểm
├── .gitignore                   chặn dữ liệu, trọng số, khóa; KHÔNG chặn file CSV nhật ký
├── ke_hoach_lan_chay.csv        398 lượt huấn luyện (E1–E18), mỗi dòng một run_id; cột loai: bat_buoc (36), nang_cao (23), khao_sat (E9, 104), dot2 (E10–E18, 235)
├── nhat_ky_thi_nghiem.csv       NHẬT KÝ THẬT: 877 dòng, mỗi dòng 26 cột (cấu hình, commit, GPU, thời gian, chỉ số, trạng thái)
├── src/
│   ├── run_log.py               đặt seed + ghi/đọc nhật ký
│   ├── data.py                  nạp MNIST/Fashion-MNIST/CelebA, chia train/val/test cố định              (Nghĩa)
│   ├── runner.py                bộ chạy theo kế hoạch: train / eval / e2 / list / fidn / e16              (Nghĩa)
│   ├── hparams.py               đọc biến thể từ kế hoạch, bộ tối ưu, lịch tốc độ học (E9, E15, E17)
│   ├── budget.py                đồng hồ giây GPU (chỉ tính bước cập nhật) và các mốc đo (E14)
│   ├── stats.py                 khoảng tin cậy bootstrap, kiểm định Welch, kiểm định hoán vị chính xác
│   ├── sampling.py, viz.py      lưu/nạp checkpoint, sinh ảnh, vẽ lưới ảnh
│   ├── ae_vae/                  models.py (AE, VAE, CVAE, Decoder), train.py (β, tăng dần KL, free bits,
│   │                            hàm tái tạo BCE/MSE/L1/Gauss), latent.py (E2, nội suy lerp/slerp E16)     (Long)
│   ├── gan/                     models.py (Generator, Discriminator, độ rộng D, chuẩn hóa phổ),
│   │                            train.py (E4, E8 CGAN, loss bão hòa, D nhiều bước, R1)                    (Tân)
│   └── eval/                    classifier.py, fid.py, metrics.py, anomaly.py (E7), prdc.py (precision,
│                                recall, density, coverage), monitor.py (theo dõi trong lúc huấn luyện),
│                                sharpness.py (độ nét Laplacian)                                           (Tươi)
├── tools/make_kaggle_kernel.py  đóng gói repo thành một kernel Kaggle
├── tools/merge_logs.py          gộp nhật ký của nhiều kernel vào nhat_ky_thi_nghiem.csv                    (Nghĩa)
├── tools/make_tables.py         bảng và hình E1–E8 từ nhật ký → results/tong_hop/                          (Nghĩa)
├── tools/them_ke_hoach_dot2.py  thêm các lượt E10–E15 vào kế hoạch (chạy lại không thêm trùng)
├── tools/ve_hinh_dot2.py        bảng và hình E10–E15 → results/dot2/
├── tools/ve_hinh_dot3.py        bảng và hình E16–E18, E9 → results/dot3/
├── logs/                        nhật ký tải về từ từng kernel trước khi gộp
├── tests/                       pytest (78 kiểm thử): mô hình, KL, reparameterization, FID, dữ liệu, nhật ký,
│                                runner, đóng gói, thí nghiệm đợt hai và đợt ba, thống kê
├── results/                     mỗi lượt một thư mục: history.json, losses.csv, lưới ảnh (checkpoint .pt không commit);
│                                tong_hop/, dot2/, dot3/: bảng .md, số liệu .json, hình .png
├── docs/                        sieu-tham-so.md (siêu tham số, lý do, kết quả E9); cau-hoi-bao-ve.md;
│                                HUONG_DAN_DOC_MA.md; bien-ban-hop.md; so-do/ (7 sơ đồ draw.io)
├── tai_lieu_nop/                Bao_cao_DeTai9.pdf, Slide_bao_ve.pdf/.pptx (66 slide), Kich_ban_bao_ve.md, Slide_rut_gon_12_slide.pdf (tùy chọn), nguon/ (LaTeX, mã sinh slide)
├── tai_lieu_tu_hoc/             bốn bộ slide tự học, mỗi người một bộ; nguon/
└── .github/                     mẫu issue và pull request
```
Bảy sơ đồ draw.io về kiến trúc mô hình, UML lớp và luồng chạy ở [`docs/so-do/`](docs/so-do/). Nguồn LaTeX của báo cáo và mã sinh slide bảo vệ nằm trong `tai_lieu_nop/nguon/`; ai cũng sửa và dựng lại được bằng các lệnh ở mục "Dựng lại báo cáo và slide".

## Cài đặt và chạy lại
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests -q                                   # ~2 phút, CPU, dữ liệu giả, 78 kiểm thử (kiểm tra mã, không tạo số liệu)

# Thử nhanh không cần GPU và không cần tải dữ liệu (dữ liệu giả, 1 epoch, ghi vào nhật ký tạm, KHÔNG vào nhật ký chính thức)
python -m src.runner train --ids E1-AE-z2-s0 --fake-data --epochs 1 --cpu --log /tmp/thu_log.csv --results /tmp/thu_results

# Xem kế hoạch và lượt nào đã xong
python -m src.runner list --experiment E12

# Huấn luyện (cần GPU cho đủ 30 epoch; ví dụ trên Kaggle với dataset MNIST đã gắn)
python -m src.runner train --experiment E1 --model VAE --seeds 0,1,2 --data-dir <thư mục chứa MNIST>
python -m src.runner train --experiment E4 --seeds 0,1,2

# Phần mở rộng: E5 (Fashion-MNIST), E6 (CelebA 64x64), E7 (bất thường, AUROC tính ngay khi huấn luyện), E8 (CVAE, CGAN)
python -m src.runner train --experiment E7
python -m src.runner train --experiment E8 && python -m src.runner eval --experiment E8 --no-fid

# Đánh giá từ checkpoint: FD-MNIST + histogram nhãn (không cần trọng số), thêm FID nếu có trọng số Inception
python -m src.runner eval --experiment E1 --z 32 --no-fid
python -m src.runner eval --experiment E4 --inception-weights <inception_v3_google-0cc3c7bd.pth>
python -m src.runner e2                           # bản đồ ẩn 2D + nội suy (E2)

# Đợt hai và đợt ba: cùng một lệnh train/eval, chỉ đổi --experiment (cấu hình từng lượt đọc từ kế hoạch)
python -m src.runner train --experiment E10 --inception-weights <W>        # tương tự E11 đến E15, E17, E18
python -m src.runner train --experiment E9 --nguoi Long --inception-weights <W>   # E9 chia theo người: Long, Tân, Nghĩa, Tươi
python -m src.runner fidn --ids E1-AE-z32-s0 --inception-weights <W>      # FID theo số ảnh sinh (1 000 đến 20 000)
python -m src.runner e16 --inception-weights <W>                          # nội suy lerp và slerp trên checkpoint E12, E10
```
- Lượt đã có kết quả trong nhật ký tự bị bỏ qua, nên chạy lại sau khi bị ngắt là an toàn. Mọi lượt (kể cả lỗi hoặc GAN hỏng) đều ghi một dòng qua `log_run`.
- `--epochs` và `--fake-data` chỉ để chạy thử và **bị từ chối nếu ghi vào nhật ký chính thức**; phải kèm `--log <file khác>`.
- Dữ liệu: `--data-dir` hoặc biến `BTL_DATA_DIR`; tự tìm trong `/kaggle/input`; nếu không có thì thử tải qua torchvision (cần internet). Trên Kaggle gắn `hojjatk/mnist-dataset` (MNIST), `zalando-research/fashionmnist` (E5), `jessicali9530/celeba-dataset` (E6).
- **CelebA (E6):** chỉ cho nghiên cứu phi thương mại và không được sao chép hay phát hành lại bộ dữ liệu (theo trang gốc của MMLAB, CUHK): **không đưa ảnh CelebA lên repo**. E6 chỉ có FID (CelebA không có nhãn lớp nên không có bộ phân loại).
- Chạy trên Kaggle: `python3 tools/make_kaggle_kernel.py --help`. Kernel tắt internet nên FID cần dataset chứa `inception_v3_google-0cc3c7bd.pth` (torchvision). Thời gian thật trên T4: AE, VAE khoảng 100 giây mỗi lượt 30 epoch; GAN khoảng 224 giây; một lần đo FID khoảng 57 giây.
- Chỉ số tương tự FID: **FID** (Inception-v3 của torchvision, không phải bản TensorFlow của FID gốc, chỉ so sánh tương đối trong bài này) và **FD-MNIST** (cùng công thức, đặc trưng của bộ phân loại tự huấn luyện trên chính tập dữ liệu đó; chỉ số riêng của nhóm, ghi ở cột `fid_clf`). Mô hình có điều kiện (E8) có thêm `cond_acc` trong `config_json`; precision, recall, density, coverage, độ nét và entropy nhãn cũng nằm trong `config_json`.

**Gộp nhật ký của nhiều kernel**: đặt file tải về vào `logs/<ten>.csv`, rồi chạy
```bash
python -m tools.merge_logs logs/*.csv          # xem trước, không ghi
python -m tools.merge_logs logs/*.csv --write  # ghi vào nhat_ky_thi_nghiem.csv
```
Công cụ chỉ thêm dòng (không sửa, không xóa), từ chối `run_id` ngoài kế hoạch và lượt chạy thử (`epochs` khác kế hoạch), cho biết mỗi thí nghiệm xong bao nhiêu lượt, và **không ghi gì cả** nếu hai lần chạy cùng `run_id` cho số liệu khác nhau (mã thoát 2). Lượt chạy lại giống số cũ được giữ làm bằng chứng tái lập.

## Sinh bảng và hình
Không có số nào gõ tay; chạy lại cùng nhật ký cho đúng cùng bảng.
```bash
python -m tools.make_tables          # E1–E8 → results/tong_hop/tong_hop.md, các .csv và .png
python3 tools/ve_hinh_dot2.py        # E10–E15 → results/dot2/bang_dot2.md, so_lieu_dot2.json, hình, GIF
python3 tools/ve_hinh_dot3.py        # E16–E18, E9 → results/dot3/bang_dot3.md, so_lieu_dot3.json, hình
```
Mỗi bảng ghi số seed `n`. Bảng đợt hai và đợt ba có thêm khoảng tin cậy bootstrap 95% theo seed. Lượt GAN hỏng (theo ngưỡng đặt trước: FD cuối lớn hơn 1,5 lần mức tốt nhất, entropy nhãn dưới 2,5 bit, hoặc ít hơn 8 lớp) được đếm riêng, không bị bỏ.

## Dựng lại báo cáo và slide
```bash
sh tai_lieu_nop/nguon/bao_cao/build.sh             # luôn dùng build.sh, không gọi xelatex trực tiếp (cần các tệp số do script sinh)
cd tai_lieu_nop/nguon/slide
# bộ nộp 66 slide
python3 tien_do_26_11.py --bao-ve --out out_bv/deck.html && python3 fit_up.py out_bv/deck.html
python3 check_deck.py out_bv/deck.html            # kiểm tràn, chữ dưới 20 px, slide trống
python3 render.py out_bv/deck.html out_bv/png out_bv/deck.pdf
python3 xuat_pptx.py out_bv/deck.html ../../Slide_bao_ve.pptx ../../Kich_ban_bao_ve.md
cp out_bv/deck.pdf ../../Slide_bao_ve.pdf
# bản rút gọn 12 slide, tùy chọn
python3 tien_do_26_11.py --bao-ve --gon --out out_gon/deck.html && python3 fit_up.py out_gon/deck.html
python3 check_deck.py out_gon/deck.html
python3 render.py out_gon/deck.html out_gon/png out_gon/deck.pdf
cp out_gon/deck.pdf ../../Slide_rut_gon_12_slide.pdf
```
Slide cần Chrome và các gói trong `requirements-docs.txt` (`pip install -r requirements-docs.txt`, rồi `playwright install chromium`). Số trong báo cáo là macro `\num{...}` đọc từ nhật ký qua `gen_assets.py`, `gen_dot2.py`, `gen_dot3.py`.

Mọi script phải ghi nhật ký bằng `src/run_log.py`:
```python
from src.run_log import set_seed, log_run
set_seed(0)                       # random + numpy + torch, bật chế độ tất định
log_run(run_id="E1-VAE-z32-s0", experiment="E1", model="VAE", dataset="MNIST", latent_dim=32, seed=0,
        epochs=30, batch_size=128, lr=1e-3, config_json={"beta": 1}, recon_mse=..., kl=..., status="ok")
```
Cột nào không có trong `LOG_COLUMNS` bị từ chối; siêu tham số khác đưa vào `config_json`. Nếu một `run_id` có nhiều dòng thì dòng cuối là kết quả mới nhất.

## Nguồn tham khảo và phần nhóm tự viết
Theo quy định của đề bài, mọi mã tham khảo từ nguồn công khai phải được trích dẫn ở đây, kèm nêu rõ phần nào nhóm tự viết, phần nào kế thừa.
| Phần | Tự viết / kế thừa | Nguồn |
|---|---|---|
| `src/run_log.py`, `data.py`, `runner.py`, `hparams.py`, `budget.py`, `stats.py`, `sampling.py`, `viz.py`, `tools/`, `tests/` | Viết cùng trợ lý AI (xem Khai báo AI); nhóm phải đọc và giải thích được | — |
| `src/ae_vae/` | Viết cùng trợ lý AI; tuân theo Kingma & Welling 2014 (VAE), Burda et al. 2016 (chiều hoạt động), Higgins et al. 2017 (β-VAE), Bowman et al. 2016 (tăng dần KL), Kingma et al. 2016 (free bits), Rybkin et al. 2021 (σ học được), White 2016 (nội suy cầu) | arXiv:1312.6114, 1509.00519, 1511.06349, 1606.04934, 2006.13202, 1609.04468 |
| `src/gan/` | Viết cùng trợ lý AI; tuân theo Goodfellow 2014, Radford 2016 (DCGAN), Salimans 2016, Mescheder 2018 (R1), Miyato 2018 (chuẩn hóa phổ), Heusel 2017 (TTUR) | arXiv:1406.2661, 1511.06434, 1606.03498, 1801.04406, 1802.05957, 1706.08500 |
| `src/eval/` | Viết cùng trợ lý AI; công thức FID theo Heusel et al. 2017, Inception-v3 dùng trọng số của torchvision; precision và recall theo Kynkäänniemi et al. 2019, density và coverage theo Naeem et al. 2020 | arXiv:1706.08500, 1904.06991, 2002.09797 |
| Không sao chép mã của repo nào | Mọi hàm viết lại từ công thức trong bài báo; đối chiếu hàm Fréchet với `scipy`, AUROC với `scikit-learn` trong kiểm thử | — |

Tài liệu khoa học chính (nhóm đã tải và kiểm chứng từng file): Kingma & Welling, *Auto-Encoding Variational Bayes* (ICLR 2014, arXiv:1312.6114); Goodfellow et al., *Generative Adversarial Nets* (NeurIPS 2014, arXiv:1406.2661); Radford et al., DCGAN (ICLR 2016, arXiv:1511.06434); Salimans et al., *Improved Techniques for Training GANs* (NeurIPS 2016, arXiv:1606.03498); Heusel et al., FID và TTUR (NeurIPS 2017, arXiv:1706.08500); Arjovsky et al., *Wasserstein GAN* (arXiv:1701.07875); Mescheder et al., *Which Training Methods for GANs do actually Converge?* (ICML 2018, arXiv:1801.04406); Miyato et al., *Spectral Normalization for GANs* (ICLR 2018, arXiv:1802.05957); Lucic et al., *Are GANs Created Equal?* (NeurIPS 2018, arXiv:1711.10337); Higgins et al., β-VAE (ICLR 2017); Alemi et al., *Fixing a Broken ELBO* (ICML 2018, arXiv:1711.00464); Kynkäänniemi et al., *Improved Precision and Recall* (NeurIPS 2019, arXiv:1904.06991); Naeem et al., *Reliable Fidelity and Diversity Metrics* (ICML 2020, arXiv:2002.09797); Rybkin et al., *Calibrated Decoders* (ICML 2021, arXiv:2006.13202); Lucas et al., *Don't Blame the ELBO!* (NeurIPS 2019, arXiv:1911.02469); Huang et al., *The GAN is dead; long live the GAN!* (NeurIPS 2024, arXiv:2501.05441). Danh mục đầy đủ ở phần Tài liệu tham khảo của báo cáo; PDF không đẩy lên repo vì bản quyền.

## Khai báo sử dụng công cụ AI
Đề bài yêu cầu nêu rõ công cụ nào dùng cho việc gì; mỗi thành viên phải giải thích được phần mã của mình. Nhóm chịu trách nhiệm về mã và nội dung nộp. Phụ lục B của báo cáo dẫn tới bảng này.
| Công cụ | Dùng cho việc | Ngày | Ai dùng |
|---|---|---|---|
| Claude Code (Anthropic) | Đọc PDF đề bài; soạn kế hoạch thí nghiệm, kế hoạch công việc, bảng phân công (khung), quy trình nhóm, rubric tự chấm; dựng cấu trúc thư mục; soạn `README.md`, `requirements.txt`, `.gitignore`, mẫu issue/PR, `ke_hoach_lan_chay.csv`; viết và kiểm thử `src/run_log.py` | 22/11/2026 | Trương Tuấn Nghĩa |
| Claude Code (Anthropic) | Viết mã AE, VAE, DCGAN, đánh giá (FID, FD-MNIST, mode collapse), bộ chạy, đóng gói Kaggle và kiểm thử trong `src/`, `tools/`, `tests/`; chạy kiểm chứng trên Kaggle | 24/11/2026 | Trương Tuấn Nghĩa |
| Claude Code (Anthropic) | Viết công cụ gộp nhật ký (`tools/merge_logs.py`) và sinh bảng, hình (`tools/make_tables.py`); đóng gói và chạy các lượt chính thức E1–E8 trên Kaggle; soạn báo cáo và slide từ bộ mẫu của nhóm, điền số từ nhật ký | 25/11/2026 | Trương Tuấn Nghĩa |
| Claude Code (Anthropic) | Bốn bộ slide tự học; bảy sơ đồ draw.io sinh từ các lớp trong `src/`; hình kết quả; dựng và rút gọn slide bảo vệ, kịch bản, bản PPTX | 28/11 đến 07/12/2026 | Trương Tuấn Nghĩa |
| Claude Code (Anthropic) | Đợt hai E10–E15: viết mã (β, tăng dần KL, free bits, loss bão hòa, R1, theo dõi trong lúc huấn luyện, checkpoint theo epoch và giây GPU, precision/recall), kiểm thử, chạy 163 lượt trên Kaggle, `tools/ve_hinh_dot2.py`; viết mục 3.3 của báo cáo và slide | 16/12 đến 17/12/2026 | Trương Tuấn Nghĩa |
| Claude Code (Anthropic) | Đợt ba E16–E18 và E9: viết mã (nội suy cầu, độ rộng D, chuẩn hóa phổ, hàm tái tạo, độ nét), kiểm thử, chạy 176 lượt trên Kaggle, `tools/ve_hinh_dot3.py`; viết mục 3.4 của báo cáo và slide | 17/12 đến 18/12/2026 | Trương Tuấn Nghĩa |
| Claude Code (Anthropic) | Rà soát tính dễ hiểu và giọng văn của báo cáo và slide; kiểm định hoán vị chính xác trong `src/stats.py`; cập nhật README, `docs/`, sửa hình | 18/12 và 22/12/2026 | Trương Tuấn Nghĩa |
