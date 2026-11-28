"""Chỉ số mode collapse và đánh giá một mô hình đã huấn luyện (vai D).

Mode collapse: GAN chỉ sinh được vài kiểu ảnh. Đo bằng bộ phân loại MNIST: phân loại 10 000 ảnh sinh ra rồi đếm nhãn.
    hist            số ảnh của từng lớp 0..9
    n_classes       số lớp có tỉ lệ >= PRESENT_SHARE (mặc định 1%)
    entropy_bits    entropy của phân bố nhãn, tối đa log2(10) = 3.32 khi đều tuyệt đối
    mean_conf       xác suất lớp lớn nhất trung bình (ảnh rác/mờ thường có độ tin cậy thấp)
CẢNH BÁO: các ngưỡng "coi là hỏng" (ví dụ n_classes < 8) là quyết định của nhóm, chưa chốt; mã chỉ ghi số đo, không tự phán hỏng.
Bộ phân loại nhìn ảnh rác vẫn có thể gán nhãn, nên cần xem lưới ảnh bằng mắt song song với histogram.
"""
import math

import torch

from src.data import make_generator
from src.eval.fid import classifier_features, fd_to_real, stats
from src.sampling import CONDITIONAL, balanced_labels, generate, load_checkpoint

PRESENT_SHARE = 0.01
N_EVAL = 10000          # cùng số mẫu cho mọi mô hình (FID thiên lệch theo số mẫu)
EVAL_SEED = 777         # cùng nhiễu lấy mẫu cho mọi mô hình


@torch.no_grad()
def label_stats(clf, imgs01: torch.Tensor, batch: int = 2000, labels: torch.Tensor = None) -> dict:
    """Thống kê nhãn do bộ phân loại gán. `labels` (chỉ mô hình có điều kiện, E8): thêm `cond_acc` = tỉ lệ ảnh được phân loại
    ĐÚNG nhãn đã yêu cầu khi sinh (tối đa 1; không bị chặn bởi độ chính xác test của bộ phân loại, vì ảnh sinh có thể điển hình hơn ảnh test)."""
    clf.eval()
    probs = torch.cat([torch.softmax(clf(imgs01[i:i + batch]), 1) for i in range(0, len(imgs01), batch)])
    pred = probs.argmax(1)
    hist = torch.bincount(pred, minlength=10).cpu()
    share = hist.double() / hist.sum()
    ent = -sum(float(p) * math.log2(float(p)) for p in share if p > 0)
    out = {"hist": hist.tolist(), "n_classes": int((share >= PRESENT_SHARE).sum()), "entropy_bits": ent,
           "mean_conf": float(probs.max(1).values.mean())}
    if labels is not None:
        out["cond_acc"] = float((pred == labels.to(pred.device)).float().mean())
    return out


def real_stats_cached(name: str, x_real: torch.Tensor, extractor, cache_path: str):
    """Thống kê (m, S) của ảnh thật, tính một lần rồi lưu lại."""
    import os
    import numpy as np
    if cache_path and os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["m"], z["s"]
    m, s = stats(extractor(x_real))
    if cache_path:
        os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
        np.savez(cache_path, m=m, s=s)
    return m, s


def evaluate_checkpoint(ckpt_path: str, clf, device, real_clf_stats, inception=None, real_inc_stats=None,
                        n: int = N_EVAL, real_clf_val=None, real_inc_val=None) -> dict:
    """Sinh `n` ảnh từ checkpoint rồi tính: (nếu có bộ phân loại) FD-MNIST và thống kê nhãn, (nếu có Inception) FID.
    Mô hình có điều kiện (CVAE, CGAN) sinh nhãn cân bằng và được đo thêm `cond_acc`. CelebA không có bộ phân loại: chỉ có FID.
    `real_clf_val`, `real_inc_val` (E9): thống kê ảnh của tập KIỂM ĐỊNH; nếu có thì đo thêm `fid_clf_val`, `fid_val` trên cùng ảnh sinh,
    để chọn siêu tham số theo tập kiểm định thay vì tập test."""
    kind, model, ck = load_checkpoint(ckpt_path, device)
    labels = balanced_labels(n, device) if kind in CONDITIONAL else None
    imgs = generate(kind, model, ck, n, make_generator(EVAL_SEED, device), device, labels=labels)
    out = {"kind": kind, "z_dim": ck["z_dim"], "n": n}
    if clf is not None:
        f = classifier_features(clf, imgs)
        out["fid_clf"] = fd_to_real(f, real_clf_stats)
        if real_clf_val is not None:
            out["fid_clf_val"] = fd_to_real(f, real_clf_val)
        out.update(label_stats(clf, imgs, labels=labels))
    if inception is not None:
        f = inception(imgs)
        out["fid"] = fd_to_real(f, real_inc_stats)
        if real_inc_val is not None:
            out["fid_val"] = fd_to_real(f, real_inc_val)
    return out
