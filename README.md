# BTL Học sâu – Đề tài 9: Mô hình sinh (Autoencoder → VAE → GAN)

Trường Công nghệ Thông tin và Truyền thông, Đại học Bách khoa Hà Nội. Môn Học sâu.

**Trạng thái (25/11/2026): mã AE, VAE, DCGAN, CVAE, CGAN, đánh giá (FID, FD-MNIST, mode collapse, AUROC bất thường) và bộ chạy cho các thí nghiệm E1 đến E8 đã xong, có 60 kiểm thử. Các lượt chạy chính thức đang được ghi vào `nhat_ky_thi_nghiem.csv` (phần bắt buộc đủ 36/36 lượt: khảo sát chiều ẩn 24/24, bốn biến thể GAN 12/12, kèm đo FID và nội suy; phần mở rộng 23/23 lượt. Bảng tổng hợp ở `results/tong_hop/tong_hop.md`). Chạy chính thức dùng tài khoản Kaggle của em Nghĩa, ghi ở `config_json.kaggle_kernel` của từng dòng.** README phải luôn khớp với mã thật (mã không chạy lại được theo README bị trừ 15 điểm).

## Nhóm và phân công
| Họ tên | MSSV | GitHub | Phụ trách | Đọc kỹ mã ở | Kiểm tra chéo bài của |
|---|---|---|---|---|---|
| Trần Hoàng Long | 20251057M | `kirazero17` | Autoencoder và VAE: huấn luyện, so sánh các chiều ẩn, nội suy giữa hai chữ số | `src/ae_vae/` | Chị Tươi |
| Đào Duy Tân | 20251334M | `daoduytan280501` | DCGAN: huấn luyện, thử 4 cách chỉnh, phân tích mode collapse | `src/gan/` | Anh Long |
| Trương Tuấn Nghĩa | 20251196M | `TatcataiTTN` | Repo, bộ chạy, nhật ký thí nghiệm, bảng và hình; thí nghiệm trên Fashion-MNIST; biên tập báo cáo và slide | `src/runner.py`, `src/data.py`, `tools/` | Anh Tân |
| Nguyễn Thu Tươi | 20261230M | `tuoinguyen261230m` | Đo chất lượng ảnh sinh (FID, bộ phân loại); phần mở rộng (CelebA, phát hiện bất thường, sinh theo nhãn) | `src/eval/` | Em Nghĩa |

Khảo sát siêu tham số (thí nghiệm E9, 104 lượt, mỗi người chạy phần của mình bằng `--nguoi <Tên>`): xem `docs/sieu-tham-so.md`.

Phân công là **đề xuất, chờ nhóm xác nhận** (muốn đổi thì nói trước khi chạy). Mỗi người chạy phần mình trên Kaggle của mình và đọc bảng câu hỏi của mình ở `docs/HUONG_DAN_DOC_MA.md`. Tỉ lệ đóng góp điền sau, theo bằng chứng.

## Mục tiêu
So sánh Autoencoder, VAE và DCGAN trên cùng dữ liệu và cùng ngân sách tính toán, làm rõ đánh đổi giữa độ nét ảnh và tính ổn định khi huấn luyện. Kế hoạch thí nghiệm (E1–E8, 59 lần chạy dự kiến) nằm trong `ke_hoach_lan_chay.csv`; thiết kế, lý do và đối chiếu với yêu cầu của PDF sẽ chép vào `docs/KE_HOACH.md` khi nhóm duyệt (chưa có).

## Cấu trúc thư mục
```
IT4653-Project9-AE-VAE-DCGAN/
├── README.md                    file này
├── requirements.txt             thư viện (chốt phiên bản bằng pip freeze ở cuối dự án)
├── .gitignore                   chặn dữ liệu, trọng số, khóa; KHÔNG chặn file CSV nhật ký
├── ke_hoach_lan_chay.csv        59 lần chạy dự kiến: 36 bắt buộc (E1, E4) + 23 nâng cao (E5–E8). Chỉ là kế hoạch.
├── nhat_ky_thi_nghiem.csv       NHẬT KÝ THẬT của mọi lượt chạy (hiện chỉ có dòng tiêu đề)
├── src/
│   ├── run_log.py               đặt seed + ghi/đọc nhật ký
│   ├── data.py                  nạp MNIST/Fashion-MNIST, chia train/val/test cố định          (Nghĩa)
│   ├── runner.py                bộ chạy theo kế hoạch: train / eval / e2 / list               (Nghĩa)
│   ├── sampling.py, viz.py      lưu/nạp checkpoint, sinh ảnh, vẽ lưới ảnh
│   ├── ae_vae/                  models.py (AE, VAE, CVAE, Decoder), train.py, latent.py (E2) (Long)
│   ├── gan/                     models.py (Generator, Discriminator), train.py (E4, E8 CGAN) (Tân)
│   └── eval/                    classifier.py, fid.py, metrics.py, anomaly.py (E7)           (Tươi)
├── tools/make_kaggle_kernel.py  đóng gói repo thành một kernel Kaggle
├── tools/merge_logs.py          gộp nhật ký của nhiều người vào nhat_ky_thi_nghiem.csv (Nghĩa)
├── tools/make_tables.py         sinh bảng (trung bình ± độ lệch chuẩn) và hình từ nhật ký, không gõ số tay (Nghĩa)
├── logs/                        mỗi người đặt nhật ký tải về từ kernel của mình: logs/<ten>.csv, rồi mở PR
├── tests/                       pytest: mô hình, KL, reparameterization, FID, dữ liệu, nhật ký, runner, đóng gói
├── results/                     kết quả từng lượt: history.json, losses.csv, lưới ảnh (checkpoint .pt không commit)
├── docs/                        bien-ban-hop.md (biên bản, mới nhất trên cùng); HUONG_DAN_DOC_MA.md (ai đọc gì, phải giải thích gì)
└── .github/                     mẫu issue và pull request
```
Bản PDF báo cáo, slide bảo vệ, slide báo cáo tiến độ 26/11 và kịch bản ở `tai_lieu_nop/`; câu hỏi tập bảo vệ ở `docs/cau-hoi-bao-ve.md`; slide tự học của từng người ở [`tai_lieu_tu_hoc/`](tai_lieu_tu_hoc/). Nguồn LaTeX của báo cáo, mã sinh slide bảo vệ và nguồn các bộ tự học nằm trong `nguon/` của hai thư mục đó, ai cũng sửa và dựng lại được (lệnh trong README của từng thư mục). Bảy sơ đồ draw.io về kiến trúc mô hình, UML lớp và luồng chạy ở [`docs/so-do/`](docs/so-do/). Script tái lập kết quả chính là `python -m src.runner` (xem mục Cài đặt và chạy lại).

## Cài đặt và chạy lại
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest tests -q                                   # ~2 phút, CPU, dữ liệu giả, 60 kiểm thử (kiểm tra mã, không tạo số liệu)

# Thử nhanh không cần GPU và không cần tải dữ liệu (dữ liệu giả, 1 epoch, ghi vào nhật ký tạm, KHÔNG vào nhật ký chính thức)
python -m src.runner train --ids E1-AE-z2-s0 --fake-data --epochs 1 --cpu --log /tmp/thu_log.csv --results /tmp/thu_results

# Xem kế hoạch và lượt nào đã xong
python -m src.runner list --experiment E1

# Huấn luyện (cần GPU cho đủ 30 epoch; ví dụ trên Kaggle với dataset MNIST đã gắn)
python -m src.runner train --experiment E1 --model VAE --seeds 0,1,2 --data-dir <thư mục chứa MNIST>
python -m src.runner train --experiment E4 --seeds 0,1,2

# Phần nâng cao: E5 (Fashion-MNIST), E6 (CelebA 64x64), E7 (bất thường, AUROC tính ngay khi huấn luyện), E8 (CVAE, CGAN)
python -m src.runner train --experiment E7
python -m src.runner train --experiment E8 && python -m src.runner eval --experiment E8 --no-fid

# Đánh giá từ checkpoint: FD-MNIST + histogram nhãn (không cần trọng số), thêm FID nếu có trọng số Inception
python -m src.runner eval --experiment E1 --z 32 --no-fid
python -m src.runner eval --experiment E4 --inception-weights <inception_v3_google-0cc3c7bd.pth>
python -m src.runner e2                           # bản đồ ẩn 2D + nội suy (E2)
```
- Lượt đã có kết quả trong nhật ký tự bị bỏ qua, nên chạy lại sau khi bị ngắt là an toàn. Mọi lượt (kể cả lỗi hoặc GAN hỏng) đều ghi một dòng qua `log_run`.
- `--epochs` và `--fake-data` chỉ để chạy thử và **bị từ chối nếu ghi vào nhật ký chính thức**; phải kèm `--log <file khác>`.
- Dữ liệu: `--data-dir` hoặc biến `BTL_DATA_DIR`; tự tìm trong `/kaggle/input`; nếu không có thì thử tải qua torchvision (cần internet). Trên Kaggle gắn `hojjatk/mnist-dataset` (MNIST), `zalando-research/fashionmnist` (E5), `jessicali9530/celeba-dataset` (E6).
- **CelebA (E6):** chỉ cho nghiên cứu phi thương mại và không được sao chép hay phát hành lại bộ dữ liệu (theo trang gốc của MMLAB, CUHK): **không đưa ảnh CelebA lên repo**. E6 chỉ có FID (CelebA không có nhãn lớp nên không có bộ phân loại).
- Chạy trên Kaggle: `python3 tools/make_kaggle_kernel.py --help`. Kernel tắt internet nên FID cần dataset chứa `inception_v3_google-0cc3c7bd.pth` (torchvision).
- Chỉ số tương tự FID: **FID** (Inception-v3 của torchvision, không phải bản TensorFlow của FID gốc, chỉ so sánh tương đối trong bài này) và **FD-MNIST** (cùng công thức, đặc trưng của bộ phân loại tự huấn luyện trên chính tập dữ liệu đó; chỉ số riêng của nhóm, ghi ở cột `fid_clf`). Mô hình có điều kiện (E8) có thêm `cond_acc` trong `config_json`.

**Gộp nhật ký của nhiều người** (mỗi người chạy trên tài khoản Kaggle của mình nên có file riêng): đặt file tải về vào `logs/<ten>.csv`, rồi em Nghĩa chạy
```bash
python -m tools.merge_logs logs/long.csv logs/tan.csv logs/tuoi.csv          # xem trước, không ghi
python -m tools.merge_logs logs/long.csv logs/tan.csv logs/tuoi.csv --write  # ghi vào nhat_ky_thi_nghiem.csv
```
Công cụ chỉ thêm dòng (không sửa, không xóa), từ chối `run_id` ngoài kế hoạch và lượt chạy thử (`epochs` khác kế hoạch), cho biết mỗi thí nghiệm xong bao nhiêu lượt, và **không ghi gì cả** nếu hai lần chạy cùng `run_id` cho số liệu khác nhau (mã thoát 2). Lượt chạy lại giống số cũ (người review chạy lại trên tài khoản của mình) được giữ làm bằng chứng.

**Sinh bảng và hình từ nhật ký** (không gõ số tay): `python -m tools.make_tables` đọc `nhat_ky_thi_nghiem.csv` và ghi vào `results/tong_hop/`: `tong_hop.md` (mọi bảng E1 đến E8, kèm tiến độ so với kế hoạch), mỗi bảng một file `.csv`, và các hình `.png` (sai số tái tạo theo z, FID của AE/VAE/GAN, FID và phân bố nhãn theo biến thể GAN, đường loss GAN, AUROC E7). Mỗi nhóm ghi số seed `n`, lượt GAN hỏng được đếm riêng, và đầu file có dòng **BẢN NHÁP** nếu nhật ký chưa đủ kế hoạch hoặc chưa đủ 3 seed. Chạy lại cùng nhật ký cho đúng cùng bảng.

Mọi script phải ghi nhật ký bằng `src/run_log.py`:
```python
from src.run_log import set_seed, log_run
set_seed(0)                       # random + numpy + torch, bật chế độ tất định
log_run(run_id="E1-VAE-z32-s0", experiment="E1", model="VAE", dataset="MNIST", latent_dim=32, seed=0,
        epochs=30, batch_size=128, lr=1e-3, config_json={"beta": 1}, recon_mse=..., kl=..., status="ok")
```
Cột nào không có trong `LOG_COLUMNS` bị từ chối; siêu tham số khác đưa vào `config_json`. Nếu một `run_id` có nhiều dòng thì dòng cuối là kết quả mới nhất.

## Nguồn tham khảo và phần nhóm tự viết
Theo quy định của PDF: mọi mã tham khảo từ nguồn công khai phải được trích dẫn ở đây, kèm nêu rõ phần nào nhóm tự viết, phần nào kế thừa.
| Phần | Tự viết / kế thừa | Nguồn |
|---|---|---|
| `src/run_log.py`, `data.py`, `runner.py`, `sampling.py`, `viz.py`, `tools/`, `tests/` | Viết cùng trợ lý AI (xem Khai báo AI); nhóm phải đọc và giải thích được | — |
| `src/ae_vae/` | Viết cùng trợ lý AI; tuân theo Kingma & Welling 2014 (VAE), Burda et al. 2016 (active units) | arXiv:1312.6114, 1509.00519 |
| `src/gan/` | Viết cùng trợ lý AI; tuân theo Goodfellow 2014, Radford 2016 (DCGAN), Salimans 2016, Mescheder 2018 (R1) | arXiv:1406.2661, 1511.06434, 1606.03498, 1801.04406 |
| `src/eval/` | Viết cùng trợ lý AI; công thức FID theo Heusel et al. 2017, Inception-v3 dùng trọng số của torchvision | arXiv:1706.08500 |
| Không sao chép mã của repo nào | Mọi hàm viết lại từ công thức trong bài báo; chưa đối chiếu đầu ra với cài đặt tham khảo nào (chỉ đối chiếu hàm Fréchet với `scipy` và `torch`) | — |

Tài liệu khoa học chính (nhóm đã tải và kiểm chứng từng file): Kingma & Welling, *Auto-Encoding Variational Bayes* (ICLR 2014, arXiv:1312.6114); Goodfellow et al., *Generative Adversarial Nets* (NeurIPS 2014, arXiv:1406.2661); Radford et al., DCGAN (ICLR 2016, arXiv:1511.06434); Salimans et al., *Improved Techniques for Training GANs* (NeurIPS 2016, arXiv:1606.03498); Heusel et al., FID và TTUR (NeurIPS 2017, arXiv:1706.08500); Arjovsky et al., *Wasserstein GAN* (arXiv:1701.07875); Mescheder et al., *Which Training Methods for GANs do actually Converge?* (ICML 2018, arXiv:1801.04406); Lucic et al., *Are GANs Created Equal?* (NeurIPS 2018, arXiv:1711.10337); Higgins et al., β-VAE (ICLR 2017); Lucas et al., *Don't Blame the ELBO!* (NeurIPS 2019, arXiv:1911.02469); Huang et al., *The GAN is dead; long live the GAN!* (NeurIPS 2024, arXiv:2501.05441); Dufour et al., *The FID Lottery* (bản tiền in 2026, arXiv:2606.20536). Danh sách đầy đủ 87 bài và ghi chú nằm ở thư mục tài liệu của nhóm (không đẩy lên repo vì bản quyền PDF).

## Khai báo sử dụng công cụ AI (BẢN NHÁP — nhóm phải cập nhật và chịu trách nhiệm về nội dung)
PDF yêu cầu mục này ở cuối báo cáo, nêu rõ công cụ nào dùng cho việc gì, và mỗi thành viên phải giải thích được mọi dòng mã.
| Công cụ | Dùng cho việc | Ngày | Ai dùng |
|---|---|---|---|
| Claude Code (Anthropic) | Đọc PDF đề bài; soạn kế hoạch thí nghiệm, kế hoạch công việc, bảng phân công (khung), quy trình nhóm, rubric tự chấm; dựng cấu trúc thư mục; soạn `README.md`, `requirements.txt`, `.gitignore`, mẫu issue/PR, `ke_hoach_lan_chay.csv`; viết và kiểm thử `src/run_log.py` | 22/11/2026 | Trương Tuấn Nghĩa |
| Claude Code (Anthropic) | Viết mã AE, VAE, DCGAN, đánh giá (FID, FD-MNIST, mode collapse), bộ chạy, đóng gói Kaggle và kiểm thử trong `src/`, `tools/`, `tests/`; chạy kiểm chứng trên Kaggle | 24/11/2026 | Trương Tuấn Nghĩa |
| Claude Code (Anthropic) | Viết công cụ gộp nhật ký (`tools/merge_logs.py`) và sinh bảng, hình (`tools/make_tables.py`); đóng gói và chạy các lượt chính thức trên Kaggle; soạn báo cáo và slide từ bộ mẫu của nhóm, điền số từ nhật ký | 25/11/2026 | Trương Tuấn Nghĩa |
| (thêm các dòng khi nhóm dùng thêm công cụ AI) | | | |
