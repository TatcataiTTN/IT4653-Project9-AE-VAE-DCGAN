"""Hàm vẽ dùng chung (vai C): lưới ảnh, hình ghép."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def save_grid(imgs01, path: str, title: str = "", ncols: int = 8, dpi: int = 100) -> None:
    """Lưu lưới ảnh. `imgs01`: tensor/ndarray (N,C,H,W) hoặc (N,H,W), C = 1 (xám) hoặc 3 (RGB), giá trị trong [0,1]."""
    a = np.asarray(imgs01.detach().cpu() if hasattr(imgs01, "detach") else imgs01)
    if a.ndim == 3:
        a = a[:, None]
    n, c, h, w = a.shape
    nrows = int(np.ceil(n / ncols))
    cell = 0.65 if h <= 32 else 1.0
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * cell, nrows * cell + (0.4 if title else 0)))
    for k, ax in enumerate(np.atleast_1d(axs).ravel()):
        ax.axis("off")
        if k < n:
            if c == 1:
                ax.imshow(a[k, 0], cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(np.clip(a[k].transpose(1, 2, 0), 0, 1))
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout(pad=0.2)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
