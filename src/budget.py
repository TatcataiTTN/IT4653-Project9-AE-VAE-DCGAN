"""Đồng hồ ngân sách tính toán cho E14 (so sánh AE, VAE, GAN ở cùng số giây GPU).

Chỉ tính thời gian của các BƯỚC CẬP NHẬT trọng số: đồng hồ dừng khi đo trên tập kiểm định, lưu ảnh hay lưu checkpoint,
để mọi mô hình được so ở cùng lượng tính toán dùng cho học. Trên GPU phải gọi torch.cuda.synchronize() trước khi đọc giờ,
vì các phép toán CUDA chạy bất đồng bộ (không đồng bộ thì đồng hồ chỉ đo thời gian xếp lệnh).
"""
import time

import torch


class BudgetClock:
    def __init__(self, marks, device):
        self.marks = sorted(float(m) for m in marks)
        self.cuda = getattr(device, "type", str(device)) == "cuda"
        self.used, self.t, self.next = 0.0, None, 0

    def _sync(self):
        if self.cuda:
            torch.cuda.synchronize()

    def start(self):
        self._sync()
        self.t = time.time()

    def pause(self):
        if self.t is not None:
            self._sync()
            self.used += time.time() - self.t
            self.t = None

    def elapsed(self) -> float:
        if self.t is None:
            return self.used
        self._sync()
        return self.used + time.time() - self.t

    def crossed(self) -> list:
        """Các mốc vừa vượt qua kể từ lần gọi trước (thường rỗng)."""
        used, out = self.elapsed(), []
        while self.next < len(self.marks) and used >= self.marks[self.next]:
            out.append(self.marks[self.next])
            self.next += 1
        return out

    def done(self) -> bool:
        return self.next >= len(self.marks)


def budget_marks(total: float) -> list:
    """Mốc lưu checkpoint của E14: 1/8, 1/4, 1/2 và toàn bộ ngân sách (200 giây -> 25, 50, 100, 200)."""
    return [total / 8, total / 4, total / 2, total]
