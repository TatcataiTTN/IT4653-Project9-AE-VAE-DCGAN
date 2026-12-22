# Biên bản họp và checkpoint

Một file, **mới nhất trên cùng**, mã `CP-NNN` tăng dần. Mỗi lần thêm tài liệu quan trọng hoặc họp nhóm: thêm một mục ở đầu, trong cùng commit. Mục "Đã kiểm chứng" chỉ ghi điều đã chạy hoặc đo thật; điều chưa kiểm chứng đưa vào "Việc cần làm" kèm người và hạn. Đây là bằng chứng cho bảng phân công (người × tuần × bằng chứng).

---

## CP-009 · 22/12/2026 · Bản nộp: 18 thí nghiệm, phân công cuối và tỉ lệ đóng góp

**Ai tham gia:** Trương Tuấn Nghĩa (chốt bản nộp, làm cùng trợ lý AI Claude Code).

**Đã kiểm chứng**
- Nhật ký 877 dòng, phủ đủ 398/398 lượt kế hoạch; 3 lượt E9 dùng SGD lr 10⁻² phân kỳ, giữ trong nhật ký. 78 kiểm thử qua.
- Báo cáo 57 trang (thân bài 30 trang), biên dịch không lỗi; slide bảo vệ 66 slide (57 chính, 9 phụ lục), kiểm tra tự động không báo lỗi.
- README và `docs/` cập nhật đủ E1–E18.

**Quyết định**
- Phân công cuối, giống slide "Phân công" và Bảng B.1. Mỗi người phụ trách một phần của đề bài và thêm một thí nghiệm bổ sung: anh Long E16 (nội suy cầu), anh Tân E17 (cân bằng G và D), chị Tươi E18 (độ mờ của VAE), em Nghĩa đợt hai E10–E15. Mã và lượt chạy của đợt ba cùng E9 do em Nghĩa viết và chạy; ba bạn giải thích và trình bày phần của mình.
- Tỉ lệ đóng góp: mỗi người 25%.

**Việc cần làm**
| Việc | Người | Hạn |
|---|---|---|
| Đọc phần của mình trong báo cáo, slide và `docs/cau-hoi-bao-ve.md` | Anh Long, anh Tân, chị Tươi | trước buổi bảo vệ |
| Tập bảo vệ chéo | cả nhóm | trước buổi bảo vệ |

---

## CP-008 · 27/11/2026 · Đủ 59/59 lượt, báo cáo và slide đủ nội dung

**Ai tham gia:** Trương Tuấn Nghĩa (biên tập báo cáo và slide, làm cùng trợ lý AI Claude Code).

**Đã kiểm chứng**
- Nhật ký chính thức 132 dòng, đủ 59/59 lượt kế hoạch (36 bắt buộc, 23 mở rộng), không lượt nào lỗi hay hỏng. Phần mở rộng chạy lại ở tài khoản Kaggle thứ hai: 36 dòng trùng số; một FID (CelebA, VAE) lệch tương đối 3·10⁻⁹, gộp với sai số cho phép 1e-8.
- Clone sạch từ GitHub: 60 kiểm thử qua, lệnh thử nhanh trong README chạy được trên CPU, `merge_logs` cho đủ 59/59. `requirements.txt` sửa theo các thư viện mã thật sự dùng. Chưa kiểm cài đặt từ đầu trong môi trường mới.
- Báo cáo theo mẫu, thân bài 12 trang, biên dịch không lỗi; 4 trên 5 mục tiêu đạt (M1 không đạt vì ở z = 2 AE và VAE bằng nhau trong nhiễu). Slide bảo vệ 12 slide và slide tiến độ 13 slide, kiểm tra tự động không báo lỗi.

**Việc cần làm**
| Việc | Người | Hạn |
|---|---|---|
| Đọc phần của mình trong báo cáo và slide, báo chỗ sai | Anh Long, anh Tân, chị Tươi | trước buổi bảo vệ |
| Tập bảo vệ chéo theo `docs/cau-hoi-bao-ve.md` | cả nhóm | trước buổi bảo vệ |
| Điền tỉ lệ đóng góp (Phụ lục B của báo cáo) | cả nhóm | trước khi nộp |
| Chuyển kho mã sang công khai hoặc mời giảng viên; thử clone khi chưa đăng nhập | Em Nghĩa | trước khi nộp |

---

## CP-007 · 25/11/2026 · Đủ phần bắt buộc (36/36 lượt)

**Đã kiểm chứng**
- Kernel `nghiatruongtuan/btl-e1`: 24 lượt AE và VAE (z = 2, 8, 32, 128; seed 0, 1, 2), 6 lần đo FID ở z = 32 và 6 dòng nội suy; 36 dòng đều `ok`. Gộp bằng `tools/merge_logs.py` (không lệch, không từ chối); nhật ký chính thức có 60 dòng. Bảng ở `results/tong_hop/tong_hop.md`.
- FID ở z = 32 (trung bình ± độ lệch, 3 seed): GAN 12,2 ± 0,8; VAE 38,2 ± 1,0; AE 69,6 ± 1,0.
- Hai điểm sát nhiễu: ở z = 2 sai số tái tạo của AE và VAE gần như bằng nhau; độ tin cậy trung bình dọc đường nội suy của VAE (0,953 ± 0,003) nhỉnh hơn AE (0,948 ± 0,009) trong phạm vi độ lệch, còn độ tin cậy thấp nhất của VAE thấp hơn (0,631 so với 0,724).

**Việc cần làm**
| Việc | Người | Hạn |
|---|---|---|
| Đọc bảng của phần mình, kiểm tra số trong báo cáo và slide khớp nhật ký | Anh Long (AE, VAE), anh Tân (GAN), chị Tươi (FID) | Ngày 5 |

---

## CP-006 · 25/11/2026 · Kết quả chính thức đầu tiên (E4)

**Ai tham gia:** Trương Tuấn Nghĩa (làm cùng trợ lý AI Claude Code). Chưa họp nhóm.

**Đã kiểm chứng**
- 12 trên 12 lượt E4 (bốn biến thể GAN, mỗi biến thể ba seed) chạy xong trên Kaggle, GPU T4, ở hai kernel (`nghiatruongtuan/btl-e4-a`, `trngtunngha/btl-e4-b`); 12 lượt huấn luyện và 12 lần đo FID đều `ok`, không lượt nào `diverged`. Nhật ký của hai kernel gộp bằng `tools/merge_logs.py` (24 dòng, không lệch, không từ chối) vào `nhat_ky_thi_nghiem.csv`; kết quả từng lượt (lưới ảnh, đường loss, history) ở `results/`.
- Các lượt này chạy bằng tài khoản Kaggle của em Nghĩa; tài khoản thật ghi ở `config_json.kaggle_kernel` của từng dòng.

**Điều chưa làm hoặc chưa biết**
- E1 và phần mở rộng (E5 đến E8) đang chạy; chưa có trong nhật ký lúc ghi.
- Chưa có lượt chạy lại của một người khác để xác nhận tái lập trên kết quả chính thức này.

**Việc cần làm**
| Việc | Người | Hạn |
|---|---|---|
| Chạy lại một lượt E4 trên tài khoản Kaggle của mình, đặt log vào `logs/`; `merge_logs` sẽ ghi "chạy lại xác nhận" nếu số trùng | Đào Duy Tân | Ngày 4 |

---

## CP-005 · 25/11/2026 · Công cụ gộp nhật ký

**Ai tham gia:** Trương Tuấn Nghĩa (làm cùng trợ lý AI Claude Code). Chưa họp nhóm.

**Đã kiểm chứng**
- Thêm `tools/merge_logs.py` (gộp nhật ký của nhiều người vào `nhat_ky_thi_nghiem.csv`) và `tests/test_merge_logs.py`. Toàn bộ bộ kiểm thử: **52 qua** (40 cũ và 12 mới), CPU, dữ liệu giả, 146 giây.
- Thử trên 7 file nhật ký kiểm chứng thật (E1 đến E8, 51 dòng; ghi vào file tạm, **không** vào nhật ký chính thức, vẫn chỉ có dòng tiêu đề). 7 lượt chạy lại ở tài khoản khác đều được xác nhận trùng số (sai số tương đối 1e-9), kể cả 3 lượt chạy bằng mã mới sau khi sửa mô hình. Công cụ ban đầu báo lệch nhầm vì mã mới ghi thêm khóa `arch` trong `config_json`; đã sửa quy tắc (khóa chỉ có ở một bên chỉ ghi chú).
- Trạng thái lời mời GitHub lúc ghi: đã vào repo: `kirazero17` (anh Long), `tuoinguyen261230m` (chị Tươi); còn chờ chấp nhận: `daoduytan280501` (anh Tân).

**Điều chưa làm hoặc chưa biết**
- Công cụ mới thử trên log kiểm chứng của một người; chưa thử với log thật của từng bạn.
- Chưa có script sinh bảng và hình từ nhật ký (việc C4).

**Việc cần làm**
| Việc | Người | Hạn |
|---|---|---|
| Mỗi người sau khi chạy: tải `nhat_ky_thi_nghiem.csv` của kernel, đặt vào `logs/<ten>.csv`, mở PR | Anh Long, anh Tân, chị Tươi, em Nghĩa | Ngày 2 đến 4 |
| Chạy `python -m tools.merge_logs logs/*.csv` (xem trước), xử lý mọi dòng "LỆCH" hoặc "TỪ CHỐI", rồi `--write` | Em Nghĩa | Ngày 4 |

---

## CP-004 · 25/11/2026 · Tạo repo, đẩy mã lên và mời nhóm

**Ai tham gia:** Trương Tuấn Nghĩa (làm cùng trợ lý AI Claude Code). Ba thành viên còn lại gửi tên GitHub trong chat nhóm sáng 25/11; chưa họp.

**Đã kiểm chứng**
- Em Nghĩa tạo repo rỗng (private) `TatcataiTTN/IT4653-Project9-AE-VAE-DCGAN`. Commit đầu `ccf568b` gồm 38 file (khung repo, mã E1 đến E8, 40 kiểm thử, tài liệu), `git push` thành công, nhánh `main` khớp `origin/main`.
- Trước khi đẩy đã quét: không có khóa API, không có ảnh, không có checkpoint hay dữ liệu CelebA trong file được commit.
- Đã gửi lời mời Collaborator quyền ghi cho `tuoinguyen261230m`, `daoduytan280501`, `kirazero17`; cả ba tài khoản tồn tại. Danh sách lời mời đang chờ liệt kê đủ ba người: **chưa ai chấp nhận**.
- Commit đầu dùng email dạng noreply của GitHub (không dùng email cá nhân).

**Quyết định chờ nhóm duyệt**
- Cách gán vai A, B, C, D (đề xuất theo thứ tự MSSV, chưa theo năng lực) và việc em Nghĩa kiêm trưởng nhóm.

**Việc cần làm**
| Việc | Người | Hạn |
|---|---|---|
| Chấp nhận lời mời GitHub (email hoặc trang GitHub), `git clone`, đặt `git config user.name` và `user.email` đúng tài khoản của mình, chạy `pytest tests -q` | Anh Long, anh Tân, chị Tươi | Ngày 0 |
| Gửi tên người dùng Kaggle cho em Nghĩa | Anh Long, anh Tân, chị Tươi | Ngày 1 |
| Xác nhận từng người đã chấp nhận lời mời và push được một nhánh thử | Em Nghĩa | Ngày 1 |

---

## CP-003 · 25/11/2026 · Mã thật cho E1 đến E8 và chạy kiểm chứng trên GPU

**Ai tham gia:** Trương Tuấn Nghĩa (làm cùng trợ lý AI Claude Code, trợ lý viết mã). Ba thành viên còn lại chưa xem mã và chưa review; chưa có buổi họp nhóm.

**Đã kiểm chứng**
- Mã thật (`src/`) cho E1 đến E8 viết xong; 40 kiểm thử tự động qua trên CPU với dữ liệu giả (`pytest`, khoảng 2 phút).
- Chạy trên Kaggle (GPU Tesla T4, PyTorch 2.11, chế độ tất định), **1 seed, không ghi vào nhật ký chính thức**: E1 đến E4 (24 lượt) và E5 đến E8 (4 kernel), tất cả trạng thái `ok`, không lỗi. Số liệu và nhận xét ở `11_Lam-viec/kaggle/KET_QUA_KIEM_CHUNG.md`.
- Tái lập: cùng mã, cùng seed giữa các tài khoản Kaggle khác nhau cho kết quả trùng từng chữ số (kể cả DCGAN 30 epoch). Sau khi sửa mô hình để thêm E5 đến E8, chạy lại 3 lượt cũ trên GPU vẫn cho đúng số cũ (recon_mse 0.039896931800063776 và 0.006072403514628508, loss_d 0.8287376165390015).
- Quan sát ở seed 0, **chưa là kết luận**: E2 nội suy VAE không mượt hơn AE (H2 chưa được ủng hộ); E7 AUROC dao động từ 0.11 (chữ số 1) đến 0.90 (chữ số 8); E5 hai thước đo (FID và FD-phân loại) xếp AE và VAE ngược nhau.

**Điều chưa làm hoặc chưa biết**
- Chưa chạy chính thức 3 seed; `nhat_ky_thi_nghiem.csv` vẫn chỉ có dòng tiêu đề.
- Biến thể `r1_gp` (E4), cột `active_units`, độ đo FD-phân loại, thiết kế E6 (30 000 ảnh đầu, cắt 140 thu 64) và E7 (điểm = MSE) là đề xuất của trợ lý AI, **chờ nhóm duyệt**.
- Ảnh CelebA không đưa lên repo (giấy phép CelebA). Hình sinh ra từ mô hình có đưa vào báo cáo hay không do nhóm quyết.
- Mã chưa được người thứ hai đọc; xem `docs/HUONG_DAN_DOC_MA.md` để mỗi vai tự đọc và hỏi lại.

**Việc cần làm**
| Việc | Người | Hạn |
|---|---|---|
| Mỗi vai đọc phần mã của mình theo `HUONG_DAN_DOC_MA.md`, ghi câu chưa hiểu vào issue | (nhóm điền) | Ngày 1 |
| Duyệt hoặc bỏ các đề xuất nêu trên; chốt ngưỡng "GAN hỏng" trước khi xem kết quả chính thức | (nhóm điền) | Ngày 1 |
| Chạy chính thức theo `Chia-viec-theo-tai-khoan-Kaggle.md` (phần bắt buộc trước, E5 đến E8 sau) | từng vai | Ngày 2 đến 4 |

---

## CP-002 · 24/11/2026 · Tổng quan tài liệu và chạy thăm dò trên Kaggle

**Ai tham gia:** Trương Tuấn Nghĩa (làm cùng trợ lý AI Claude Code). Ba thành viên còn lại chưa xem; chưa có buổi họp nhóm.

**Đã kiểm chứng**
- Đã tải 87 bài báo và kiểm từng file bằng `pdftotext` (tên bài, tác giả khớp); bắt được 1 ID arXiv ghi nhầm trước khi tải. 1 bài (β-VAE gốc) phải lấy từ bản sao ở máy chủ đại học vì OpenReview chặn tải tự động.
- Chạy thăm dò (mã dùng một lần, 3 epoch, 1 seed) trên 3 tài khoản Kaggle, GPU Tesla T4, PyTorch 2.11: AE/VAE khoảng 2 giây mỗi epoch, DCGAN khoảng 8 đến 13 giây mỗi epoch, Inception-v3 178 giây cho 10 000 ảnh.
- Cùng mã, cùng seed trên 3 tài khoản cho kết quả giống hệt đến từng chữ số khi bật chế độ tất định; không bật thì kết quả lệch giữa hai lần chạy.
- Số liệu thăm dò **không phải kết quả thí nghiệm**, không ghi vào `nhat_ky_thi_nghiem.csv` (vẫn chỉ có dòng tiêu đề).

**Quyết định chờ nhóm duyệt**
- Thêm biến thể `r1_gp` vào E4 (12 lên 15 lượt), cột `active_units` vào nhật ký, và khoảng cách Fréchet trên đặc trưng bộ phân loại MNIST (gọi rõ là độ đo riêng của nhóm).
- Mỗi người chạy phần của mình trên tài khoản Kaggle của chính mình; nhật ký ghi `kaggle_kernel`.

**Việc cần làm**
| Việc | Người | Hạn |
|---|---|---|
| Mỗi người xác nhận có tài khoản Kaggle, bật được GPU, xem hạn mức tuần | (nhóm điền) | Ngày 0 |
| Tạo repo, mời Collaborator, mỗi người đặt `git config` đúng tài khoản | (nhóm điền) | Ngày 0 |
| Tải trọng số Inception, tạo dataset `btl-eval-weights` | vai D | Ngày 1 |

---

## CP-001 · 22/11/2026 · Dựng khung thư mục và kế hoạch

**Ai tham gia:** Trương Tuấn Nghĩa (làm cùng trợ lý AI Claude Code). Ba thành viên còn lại **chưa xem** các tài liệu này; chưa có buổi họp nhóm.

**Đã kiểm chứng**
- `src/run_log.py`: `set_seed` và `log_run` chạy được trên file CSV tạm; `nhat_ky_thi_nghiem.csv` thật chỉ có dòng tiêu đề (chưa có lần chạy nào).
- `ke_hoach_lan_chay.csv`: 59 dòng (36 bắt buộc, 23 nâng cao). Đây là **kế hoạch**, không phải kết quả.

**Đã rõ:** nhóm 4 người, mỗi người một vai A, B, C, D. Nguồn: Trương Tuấn Nghĩa nói lớp đông nên PDF là bản cũ, mỗi nhóm cần 4 người; chưa có văn bản của giảng viên.

**Quyết định (chờ nhóm duyệt, chưa chốt)**
- Đề tài 9; dữ liệu chính MNIST; seed {0,1,2}; 30 epoch; chiều ẩn {2, 8, 32, 128}.
- Cách chia việc theo lát dọc (vai A, B, C, D) và review vòng tròn B←A, C←B, D←C, A←D.

**Việc cần làm**
| Việc | Người | Hạn |
|---|---|---|
| Hỏi giảng viên: các quy định của PDF cũ có đổi không (phạt nộp muộn, đề tài nhiều nhóm cùng chọn, số trang, số slide, thang hệ số); Đề tài 9 đã đăng ký; hạn nộp và ngày bảo vệ | (nhóm điền) | Ngày 0 |
| Chốt tên repo, chủ sở hữu, nhận vai A/B/C/D | (nhóm điền) | Ngày 0 |
