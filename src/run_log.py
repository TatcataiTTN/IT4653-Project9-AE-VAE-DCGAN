"""Đặt seed và ghi nhật ký thí nghiệm (nhat_ky_thi_nghiem.csv).

PDF đề bài yêu cầu: kết quả tái lập được, và mỗi lượt chạy phải có dòng nhật ký (ngày giờ, cấu hình, seed, kết quả).
Mọi script huấn luyện/đánh giá phải ghi nhật ký bằng `log_run(...)`, không ghi tay, để số liệu trong báo cáo luôn khớp log.

Ví dụ:
    from src.run_log import set_seed, log_run
    set_seed(0)
    ...
    log_run(run_id="E1-VAE-z32-s0", experiment="E1", model="VAE", dataset="MNIST", latent_dim=32, seed=0,
            epochs=30, batch_size=128, lr=1e-3, train_time_s=95.2, recon_mse=0.0123, kl=24.5, status="ok")
"""
import csv, datetime, json, os, random, subprocess

LOG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "nhat_ky_thi_nghiem.csv")

# Thứ tự cột cố định; `config_json` chứa mọi siêu tham số khác (kiến trúc, optimizer, biến thể của thí nghiệm...).
LOG_COLUMNS = [
    "run_id", "timestamp_utc", "experiment", "model", "dataset", "latent_dim", "seed", "epochs", "batch_size", "lr",
    "config_json", "git_commit", "device", "torch_version", "train_time_s",
    "recon_mse", "bce", "kl", "active_units", "auroc", "fid", "fid_clf", "loss_g_last", "loss_d_last", "status", "notes",
]


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Đặt seed cho random / numpy / torch và (mặc định) bật chế độ tất định của PyTorch."""
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")      # cần cho thuật toán tất định trên GPU
            torch.use_deterministic_algorithms(True, warn_only=True)         # warn_only: báo thay vì dừng nếu có phép toán không tất định
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def _git_commit() -> str:
    if os.environ.get("BTL_GIT_COMMIT"):          # kernel Kaggle không có git: script đóng gói truyền hash vào đây
        return os.environ["BTL_GIT_COMMIT"]
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5,
                              cwd=os.path.dirname(LOG_PATH)).stdout.strip()
    except Exception:
        return ""


def _environment() -> dict:
    env = {"device": "cpu", "torch_version": ""}
    try:
        import torch
        env["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            env["device"] = torch.cuda.get_device_name(0)
    except ImportError:
        pass
    return env


def log_run(path: str = None, **fields) -> dict:
    """Thêm một dòng vào nhật ký. Tạo file kèm dòng tiêu đề nếu chưa có. Trường lạ bị từ chối để tránh sai cột."""
    path = path or LOG_PATH
    unknown = set(fields) - set(LOG_COLUMNS)
    if unknown:
        raise ValueError(f"Cột không có trong nhật ký: {sorted(unknown)}. Đưa siêu tham số khác vào config_json.")
    if not fields.get("run_id"):
        raise ValueError("run_id là bắt buộc")
    row = {c: "" for c in LOG_COLUMNS}
    row.update(_environment())
    row["timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
    row["git_commit"] = _git_commit()
    row.update(fields)
    if isinstance(row["config_json"], dict):
        row["config_json"] = json.dumps(row["config_json"], ensure_ascii=False, sort_keys=True)
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    if not new_file:                                # tránh ghi lệch cột nếu file có tiêu đề cũ
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), [])
        if header != LOG_COLUMNS:
            raise ValueError(f"Tiêu đề cột của {path} khác LOG_COLUMNS; không ghi để tránh lệch cột.")
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if new_file:
            w.writeheader()
        w.writerow(row)
    return row


def read_log(path: str = None) -> list:
    """Đọc nhật ký thành danh sách dict (rỗng nếu chưa có file). File chỉ được thêm dòng, nên nếu một run_id
    xuất hiện nhiều lần thì dòng CUỐI là kết quả mới nhất."""
    path = path or LOG_PATH
    if not os.path.exists(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def done_run_ids(path: str = None, statuses=("ok", "diverged")) -> set:
    """Các run_id đã có kết quả hợp lệ. 'diverged' (GAN hỏng) vẫn tính là đã chạy vì E4 cần ghi cả lần hỏng;
    'error' (lỗi chương trình) thì không, nên sẽ được chạy lại."""
    last = {}
    for r in read_log(path):
        last[r["run_id"]] = r["status"]
    return {k for k, s in last.items() if s in statuses}
