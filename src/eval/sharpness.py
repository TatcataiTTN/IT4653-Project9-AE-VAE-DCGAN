"""Độ nét của ảnh (E10, E18): phương sai của ảnh sau bộ lọc Laplacian, và tỉ lệ năng lượng ở tần số cao.

Ảnh mờ (VAE thường bị) có cạnh nhòe, nên Laplacian (đạo hàm bậc hai) cho giá trị nhỏ, phương sai nhỏ. So với giá trị của ảnh
thật cùng bộ dữ liệu để có mốc: tỉ số < 1 nghĩa là mờ hơn ảnh thật.
"""
import torch
import torch.nn.functional as F

_LAP = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]]).view(1, 1, 3, 3)


@torch.no_grad()
def sharpness(imgs01: torch.Tensor, batch: int = 2000) -> dict:
    lap_var, hf = [], []
    for i in range(0, len(imgs01), batch):
        x = imgs01[i:i + batch].float()
        if x.shape[1] > 1:
            x = x.mean(1, keepdim=True)
        lap = F.conv2d(x, _LAP.to(x.device), padding=1)
        lap_var.append(lap.flatten(1).var(1))
        spec = torch.fft.fftshift(torch.fft.fft2(x[:, 0]).abs().pow(2), dim=(-2, -1))
        h, w = spec.shape[-2:]
        yy, xx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
        far = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2).float().sqrt() > min(h, w) / 4
        hf.append(spec[:, far].sum(1) / spec.flatten(1).sum(1))
    return {"lap_var": float(torch.cat(lap_var).mean()), "hf_ratio": float(torch.cat(hf).mean())}
