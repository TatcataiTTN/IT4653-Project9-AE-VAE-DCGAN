# Hướng dẫn đọc mã: ai đọc gì, phải giải thích được gì

PDF đề bài: thành viên khai là đã làm mà không giải thích được mã sẽ bị hạ hệ số đóng góp, và phải nêu rõ công cụ AI đã dùng. Bộ mã này do trợ lý AI (Claude Code) **viết giúp nhóm** (đã ghi trong README, mục Khai báo AI). Vì vậy **trước khi nhận một vai, người đó phải đọc hết phần mã của vai mình, chạy lại và tự trả lời được các câu hỏi dưới đây** mà không nhìn tài liệu. Nếu không trả lời được, đừng khai là mình làm phần đó.

Chạy kiểm thử trước khi đọc (khoảng 1 phút, CPU, dữ liệu giả, không tạo số liệu thật): `pytest tests -q`. Riêng `tests/test_refactor_regression.py` giữ bản gốc của các lớp mô hình đã chạy trên GPU để chứng minh bản khái quát hóa (arch, điều kiện nhãn) không đổi số liệu MNIST.

## Anh Long, Autoencoder và VAE: `src/ae_vae/models.py`, `train.py`, `latent.py`
| Hỏi | Chỉ vào đâu |
|---|---|
| Kích thước tensor sau từng lớp của encoder và decoder là bao nhiêu, tính thế nào? | Docstring đầu `models.py` (công thức H_out của Conv và ConvTranspose) |
| Số tham số của AE, VAE ở z = 32? | `count_params`; `config_json.n_params` trong nhật ký. Đếm từ mã ngày 24/11/2026: z=32: AE 473 281, VAE 573 665, Generator 339 521, Discriminator 138 817; z=2: AE 191 011, VAE 197 285 |
| Reparameterization trick là gì, vì sao không thể lan truyền ngược qua phép lấy mẫu? | `VAE.reparameterize` (docstring); test `test_reparameterization_gradient_reaches_mu_and_logvar` |
| Viết công thức loss VAE; KL ở đây là KL của hai phân phối nào; vì sao có dạng đóng? | `kl_divergence`, `vae_loss`; test `test_kl_matches_closed_form` |
| Vì sao dùng BCE tổng theo pixel (không trung bình)? | Mô hình Bernoulli cho từng pixel: log-likelihood = −BCE cộng trên 784 pixel; trung bình sẽ làm KL "nặng" gấp 784 lần |
| `recon_mse`, `bce`, `kl`, `active_units` đo thế nào, vì sao `recon_mse` dùng z = mu? | Docstring đầu `train.py` |
| AE sinh ảnh từ đâu khi không có tiên nghiệm? | `src/sampling.py::fit_gaussian`, `generate` |
| Nội suy: lấy z của ảnh nào, `step_cv` là gì, vì sao bỏ hai đầu mút khi tính `min_conf`? | Docstring đầu `latent.py` |
| CVAE (E8) khác VAE ở đâu; nhãn đi vào encoder và decoder bằng cách nào; khi sinh ảnh chọn nhãn thế nào? | `models.py::CVAE` (docstring đầu file), `label_planes`, `one_hot`; test `test_conditional_models_use_labels` |
| Kiến trúc CelebA 64x64 (E6) khác MNIST ở đâu? | `ARCHS` trong `models.py`: 4 lớp stride 2 (64 -> 4), 3 kênh ảnh; loss BCE trên ảnh màu liên tục chỉ là hàm mất mát gần đúng (nêu trong docstring `train.py`) |

## Anh Tân, DCGAN: `src/gan/models.py`, `train.py`
| Hỏi | Chỉ vào đâu |
|---|---|
| Generator và Discriminator có kiến trúc gì; vì sao Generator dùng lại Decoder của AE/VAE? | `gan/models.py` (docstring); thiết kế công bằng ở KE_HOACH 3.1 |
| Hàm mục tiêu minimax là gì; vì sao G dùng loss "không bão hòa"? | Docstring đầu `gan/train.py` |
| Bốn biến thể E4 khác baseline đúng một điểm nào? | `VARIANTS`, `variant_config`; test `test_gan_variant_settings` |
| Khởi tạo trọng số theo bài báo nào? | `init_weights` (Radford et al. 2016) |
| Loss ghi theo bước ở đâu; vì sao ghi cả lần hỏng? | `losses.csv`; `status = "diverged"` |
| R1 là gì? E11 dùng biến thể nào? | Dòng `r1_gamma` trong vòng D; Mescheder et al. 2018. E11 dùng `r1_10` (γ = 10, đọc qua `hparams.parse_variant`); biến thể `r1_gp` (γ = 1) có trong mã nhưng không chạy |
| Vì sao mỗi bước D gọi D ba lần (thật, giả đã detach, giả cho G)? | Bước D cần gradient chỉ vào D nên dùng `fake.detach()`; bước G cần gradient đi qua D vào G |
| CGAN (E8) khác DCGAN ở đâu; vì sao ảnh giả dùng chung nhãn với batch ảnh thật? | Docstring đầu `gan/train.py`, `gan/models.py` (n_classes): D phải học khớp cặp (ảnh, nhãn), không chỉ thật hay giả |

## Em Nghĩa, hạ tầng: `src/data.py`, `src/run_log.py`, `src/runner.py`, `src/viz.py`, `tools/`
| Hỏi | Chỉ vào đâu |
|---|---|
| Chia train, val, test thế nào; vì sao `SPLIT_SEED` không phụ thuộc seed lần chạy? | `data.py` (docstring đầu), test `test_split_is_fixed_and_disjoint` |
| Làm sao biết một lượt đã chạy xong và bỏ qua? | `run_log.done_run_ids`; `status` ok và diverged là "xong", error thì chạy lại |
| Vì sao có chốt chặn `--epochs` và `--fake-data`? | `runner.guard_official_log`; nhật ký chính thức chỉ chứa cấu hình đúng kế hoạch |
| `set_seed` làm gì; vì sao cùng seed trên GPU vẫn có thể ra số khác nếu không bật cờ? | `run_log.set_seed`; số đo ở `11_Lam-viec/kaggle/pilot/KET_QUA.md` |
| Bằng chứng ai chạy lượt nào nằm ở đâu? | Cột `config_json.kaggle_kernel`, `git_commit`, `device` |
| Đóng gói kernel Kaggle làm gì? | `tools/make_kaggle_kernel.py` (docstring đầu) |
| Bảng trung bình ± độ lệch chuẩn được tính thế nào; độ lệch chuẩn chia cho n-1 hay n; lượt GAN hỏng có vào trung bình không? | `tools/make_tables.py` (docstring đầu: dòng cuối của mỗi `run_id`, độ lệch chuẩn mẫu, `diverged` đếm riêng); `tests/test_make_tables.py` so với số tính độc lập |
| Gộp nhật ký của bốn người thế nào; vì sao hai lần chạy cùng `run_id` mà số khác nhau thì KHÔNG được gộp tự động? | `tools/merge_logs.py` (docstring đầu: 5 quy tắc); `tests/test_merge_logs.py`. Lượt chạy lại trùng số là bằng chứng tái lập; lệch số nghĩa là mã khác, GPU khác hoặc số bị sửa nên phải có người xem |

## Chị Tươi, đánh giá: `src/eval/classifier.py`, `fid.py`, `metrics.py`
| Hỏi | Chỉ vào đâu |
|---|---|
| Công thức khoảng cách Fréchet; vì sao tính `Tr((S1 S2)^(1/2))` bằng cách đối xứng hóa? | `fid.py::frechet_distance`; test `test_matches_scipy_sqrtm` |
| FID ở đây khác FID chuẩn thế nào, nên đọc con số ra sao? | Docstring đầu `fid.py` (Inception của torchvision, không phải bản TF; chỉ so sánh tương đối trong bài này) |
| FD-MNIST là gì, vì sao không được gọi là FID? | Docstring đầu `fid.py`, cột `fid_clf` |
| Vì sao mọi mô hình dùng chung `N_EVAL = 10000` mẫu và `EVAL_SEED`? | `metrics.py`; Chong & Forsyth 2020 (FID thiên lệch theo số mẫu) |
| Mode collapse đo bằng gì, và hạn chế của cách đo? | Docstring đầu `metrics.py`: bộ phân loại vẫn gán nhãn cho ảnh rác; cần xem lưới ảnh |
| Bộ phân loại huấn luyện thế nào, độ chính xác bao nhiêu, ghi ở đâu? | `classifier.py`; `config_json.classifier_test_acc` của mỗi dòng eval |
| E7: điểm bất thường là gì, vì sao AUROC có thể dưới 0,5, vì sao bỏ chữ số khỏi cả train, val và test-bình-thường? | Docstring đầu `anomaly.py`; Nalisnick et al. 2019 (thư mục tài liệu C12); test `test_auroc_matches_sklearn_including_ties` |
| `cond_acc` (E8) đo gì, có bị chặn bởi độ chính xác bộ phân loại không? | `metrics.py::label_stats`: tỉ lệ ảnh sinh theo nhãn y mà bộ phân loại gán đúng y. Không bị chặn cứng: ảnh sinh có thể điển hình hơn ảnh test, nên CGAN đạt 0,9925 dù bộ phân loại chỉ đúng 0,9888 trên test. Chỉ số cho biết bộ phân loại đồng ý với nhãn, không bảo đảm ảnh đúng |
| Vì sao CelebA chỉ có FID, không có FD-clf hay histogram nhãn? | CelebA không có nhãn lớp để huấn luyện bộ phân loại (`runner.cmd_eval`) |

## Mã thêm cho đợt hai và đợt ba (E10 đến E18, E9)
Mã này do Nghĩa viết cùng trợ lý AI (16/12 đến 17/12/2026). Mỗi người đọc phần thuộc mô hình của mình, vì đây là phần sẽ được hỏi khi trình bày E16, E17, E18.

| Người | Hỏi | Chỉ vào đâu |
|---|---|---|
| Anh Long | β, tăng dần KL và free bits được cài thế nào; vì sao `kl` ghi vào nhật ký vẫn là KL thật khi có free bits? (E10) | `ae_vae/train.py::vae_loss` (docstring), tham số `beta`, `free_bits` |
| Anh Long | Nội suy cầu cài thế nào; vì sao đưa mã về tọa độ chuẩn hóa u = L⁻¹(z − m) trước khi nội suy; AE lấy m, L từ đâu? (E16) | `ae_vae/latent.py::interp_u`, `_prior`, `interp_experiment`; `choose_pairs_balanced` (50 cặp cùng số, 50 cặp khác số) |
| Anh Long | Lệnh nào chạy E16, dùng checkpoint nào? | `runner.py` lệnh `e16` (checkpoint E12 và β-VAE β = 4 của E10) |
| Anh Tân | Loss bão hòa và không bão hòa khác nhau ở đâu trong mã; D nhiều bước cài thế nào? (E11) | `gan/train.py::train_gan`, tham số `g_loss`, `d_steps` (docstring liệt kê từng tham số và thí nghiệm dùng nó) |
| Anh Tân | Phạt R1 tính ở đâu, γ bao nhiêu? (E11) | Dòng `r1_gamma` trong vòng cập nhật D; biến thể `r1_10` (γ = 10) của kế hoạch E11 |
| Anh Tân | Độ rộng D và chuẩn hóa phổ cài thế nào? (E17) | `gan/models.py`: tham số `width` của Discriminator, hàm `add_spectral_norm` |
| Anh Tân | Biến thể như `lrg_1e-4+lrd_4e-4` hay `b1_0.9` được đọc thành cấu hình thế nào? (E9, E15, E17) | `src/hparams.py::parse_variant`, `make_optimizer`, `set_epoch_lr` (lịch cosine) |
| Chị Tươi | Bốn hàm tái tạo BCE, MSE, L1, Gauss σ học được viết thế nào; ứng với phân phối nào của p(x \| z)? (E18) | `ae_vae/train.py::recon_loss` (docstring) |
| Chị Tươi | Độ nét (phương sai Laplacian) tính thế nào? (E18, E10) | `src/eval/sharpness.py::sharpness` |
| Chị Tươi | Precision, recall, density, coverage tính thế nào, k bằng bao nhiêu? (E12) | `src/eval/prdc.py::prdc` (k = 5, theo Kynkäänniemi 2019 và Naeem 2020) |
| Chị Tươi | "FD nhẹ" và phân bố nhãn trong lúc huấn luyện được đo thế nào? (E11, E13) | `src/eval/monitor.py::Monitor` |
| Em Nghĩa | Đồng hồ giây GPU chỉ tính phần nào, vì sao phải đồng bộ CUDA? (E14) | `src/budget.py::BudgetClock` |
| Em Nghĩa | Khoảng tin cậy bootstrap, kiểm định Welch, kiểm định hoán vị chính xác (E12) | `src/stats.py`: `mean_ci`, `welch`, `permutation_p` (liệt kê đủ cách chia khi số cách chia ≤ 50 000) |
| Em Nghĩa | Cờ "GAN hỏng" theo ngưỡng đặt trước được tính ở đâu? | `tools/ve_hinh_dot2.py::gan_flags` |

## Điều mã này chưa làm
- Tìm ngẫu nhiên siêu tham số và EMA trọng số của G chưa có trong mã (xem `docs/sieu-tham-so.md`, mục 4).
- Precision và recall mới tính trên đặc trưng Inception, chưa tính trên đặc trưng của bộ phân loại MNIST.
- Kiến trúc là lựa chọn của nhóm, đặt trước khi chạy; ai trình bày phần nào phải giải thích được từng lớp của phần đó.
