"""Thí nghiệm E7: phát hiện bất thường bằng sai số tái tạo của Autoencoder (vai D).

Quy trình: huấn luyện AE (z = 32) CHỈ trên 9 chữ số (bỏ chữ số `d`), rồi chấm điểm bất thường cho ảnh test bằng sai số tái tạo.
Ảnh test của chữ số `d` là "bất thường" (dương tính), 9 chữ số còn lại là "bình thường". Giả thuyết: AE chưa từng thấy chữ số `d`
nên tái tạo nó tệ, sai số lớn hơn.
    điểm      MSE trung bình trên pixel giữa ảnh và ảnh tái tạo (giải mã từ z = Enc(x))   [cột `auroc`]
    auroc     xác suất một ảnh bất thường có điểm cao hơn một ảnh bình thường ngẫu nhiên (0,5 = đoán mò, 1 = tách hoàn hảo)
    auroc_bce cùng chỉ số, nhưng điểm là BCE mỗi ảnh (ghi trong config_json)
Lưu ý quan trọng khi đọc kết quả: AUROC có thể DƯỚI 0,5. Chữ số đơn giản (ví dụ 1) tái tạo dễ ngay cả khi AE chưa thấy nó
(ít nét hơn), nên chữ số 1 bị loại có thể cho sai số THẤP hơn chữ số bình thường. Đây là hiện tượng đã biết (Nalisnick et al. 2019,
"Do Deep Generative Models Know What They Don't Know?"), cần báo cáo đúng số liệu chứ không chỉnh để đẹp.
"""
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from src.sampling import load_checkpoint


def exclude_digit(data, digit: int):
    """Bản sao của `data` đã bỏ chữ số `digit` khỏi train, val và test (dùng để huấn luyện và đo trên 'bình thường')."""
    k = lambda y: y != digit                     # noqa: E731
    return replace(data, x_train=data.x_train[k(data.y_train)], y_train=data.y_train[k(data.y_train)],
                   x_val=data.x_val[k(data.y_val)], y_val=data.y_val[k(data.y_val)],
                   x_test=data.x_test[k(data.y_test)], y_test=data.y_test[k(data.y_test)])


def auroc(score_pos, score_neg) -> float:
    """AUROC = P(điểm dương > điểm âm) + 0,5 * P(bằng nhau), tính bằng hạng (Mann-Whitney U). Hạng trung bình khi có điểm trùng."""
    pos, neg = np.asarray(score_pos, dtype=np.float64), np.asarray(score_neg, dtype=np.float64)
    ranks = rankdata(np.concatenate([neg, pos]))
    n_pos, n_neg = len(pos), len(neg)
    return float((ranks[n_neg:].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


@torch.no_grad()
def reconstruction_errors(model, x: torch.Tensor, batch: int = 1000):
    """Sai số tái tạo từng ảnh: (MSE trung bình trên pixel, BCE cộng trên pixel), tại z = Enc(x)."""
    model.eval()
    mse, bce = [], []
    for i in range(0, len(x), batch):
        xb = x[i:i + batch]
        logits = model.decode(model.encode(xb))
        mse.append((torch.sigmoid(logits) - xb).pow(2).flatten(1).mean(1).cpu())
        bce.append(F.binary_cross_entropy_with_logits(logits, xb, reduction="none").flatten(1).sum(1).cpu())
    return torch.cat(mse).numpy(), torch.cat(bce).numpy()


def evaluate_anomaly(ckpt_path: str, full_data, digit: int, device) -> dict:
    """Chấm điểm toàn bộ tập test (đủ 10 chữ số) bằng AE đã huấn luyện không có chữ số `digit`."""
    kind, model, _ = load_checkpoint(ckpt_path, device)
    assert kind == "AE", "E7 dùng AE thường"
    mse, bce = reconstruction_errors(model, full_data.x_test)
    is_anom = (full_data.y_test == digit).cpu().numpy()
    return {"digit": digit, "auroc": auroc(mse[is_anom], mse[~is_anom]), "auroc_bce": auroc(bce[is_anom], bce[~is_anom]),
            "mse_normal": float(mse[~is_anom].mean()), "mse_anomaly": float(mse[is_anom].mean()),
            "n_normal": int((~is_anom).sum()), "n_anomaly": int(is_anom.sum())}
