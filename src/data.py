"""Nạp MNIST / Fashion-MNIST / CelebA 64x64 thành tensor nằm sẵn trên thiết bị (vai C).

Quy ước dùng cho MỌI thí nghiệm (để so sánh công bằng):
- Ảnh float32 trong [0, 1], dạng (N, 1, 28, 28). Nhãn kiểu long.
- Chia tập CỐ ĐỊNH: 60 000 ảnh huấn luyện gốc -> 55 000 train + 5 000 val, bằng hoán vị với SPLIT_SEED.
  SPLIT_SEED không phụ thuộc seed của lần chạy, nên mọi mô hình ở mọi seed thấy cùng train/val/test.
- Tập test là 10 000 ảnh test chính thức, không dùng để chọn gì cả.
- Toàn bộ dữ liệu chép lên GPU một lần (MNIST nhỏ), nên không cần DataLoader; xáo thứ tự bằng torch.Generator có seed.

CelebA64 (thí nghiệm E6): lấy 30 000 ảnh ĐẦU TIÊN theo tên file (000001.jpg ...), cắt giữa 140x140 (phần khuôn mặt của ảnh căn
chỉnh 178x218), thu về 64x64 RGB, giá trị [0,1]. Chia theo thứ tự tên file: 19 000 train, 1 000 val, 10 000 test (không dùng phân
hoạch chính thức vì chỉ lấy một phần nhỏ). Không có nhãn (y = 0). Giấy phép CelebA: CHỈ cho nghiên cứu phi thương mại và KHÔNG
được sao chép/phát hành lại bất kỳ phần nào của bộ dữ liệu (trang gốc MMLAB, CUHK): không đưa ảnh CelebA lên repo.
"""
import glob
import os
import struct
from dataclasses import dataclass

import numpy as np
import torch

SPLIT_SEED = 12345
N_VAL = 5000
DATASETS = ("MNIST", "FashionMNIST", "CelebA64")
ARCH_OF = {"MNIST": "mnist", "FashionMNIST": "mnist", "CelebA64": "celeba"}      # kiến trúc mô hình theo dữ liệu
CELEBA_N, CELEBA_N_VAL, CELEBA_N_TEST = 30000, 1000, 10000
CELEBA_CROP, CELEBA_SIZE = 140, 64


@dataclass
class Dataset:
    name: str
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_val: torch.Tensor
    y_val: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor

    def sizes(self) -> dict:
        return {"train": len(self.x_train), "val": len(self.x_val), "test": len(self.x_test)}


def get_device(prefer_cuda: bool = True) -> torch.device:
    return torch.device("cuda" if prefer_cuda and torch.cuda.is_available() else "cpu")


def read_idx(path: str) -> np.ndarray:
    """Đọc file định dạng IDX (định dạng gốc của MNIST): 4 byte magic, các chiều (big-endian), rồi dữ liệu uint8."""
    with open(path, "rb") as f:
        magic, = struct.unpack(">I", f.read(4))
        ndim = magic & 0xFF
        dims = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims)


def _find_idx(stem: str, dataset: str, roots) -> str:
    """Tìm file IDX theo tên. Bộ MNIST công khai trên Kaggle có hai kiểu tên (`train-images.idx3-ubyte` và thư mục
    `train-images-idx3-ubyte/`); MNIST và Fashion-MNIST dùng chung tên file nên phân biệt bằng chữ 'fashion' trong đường dẫn."""
    want_fashion = dataset == "FashionMNIST"
    names = {stem, stem.replace("-idx", ".idx")}
    for root in roots:
        if not root or not os.path.isdir(root):
            continue
        for n in names:
            for c in glob.glob(os.path.join(root, "**", n), recursive=True):
                if os.path.isfile(c) and (("fashion" in c.lower()) == want_fashion):
                    return c
    raise FileNotFoundError(f"Không thấy {stem} của {dataset} trong {list(roots)}")


def _fake_raw(n_train: int, n_test: int):
    """Dữ liệu giả có cấu trúc nhẹ (mỗi lớp một 'mẫu' + nhiễu) CHỈ để chạy thử mã; tuyệt đối không dùng làm kết quả."""
    g = np.random.RandomState(0)
    protos = g.rand(10, 28, 28)

    def make(n):
        y = g.randint(0, 10, n)
        x = np.clip(protos[y] * 0.7 + g.rand(n, 28, 28) * 0.3, 0, 1)
        return (x * 255).astype(np.uint8), y.astype(np.uint8)

    return make(n_train) + make(n_test)


def _load_celeba_image(path: str):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w, h = im.size
    left, top = (w - CELEBA_CROP) // 2, (h - CELEBA_CROP) // 2
    im = im.crop((left, top, left + CELEBA_CROP, top + CELEBA_CROP)).resize((CELEBA_SIZE, CELEBA_SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def load_celeba(data_dir: str = None, device=None, fake: bool = False) -> Dataset:
    """CelebA 64x64 (xem docstring đầu file). `fake=True`: ảnh giả 3x64x64 cỡ nhỏ để kiểm thử mã."""
    device = device or get_device()
    if fake:
        g = np.random.RandomState(0)
        base = g.rand(6, 1, 1, 3)
        arr = np.clip(base[g.randint(0, 6, 1500)] * 0.7 + g.rand(1500, CELEBA_SIZE, CELEBA_SIZE, 3) * 0.3, 0, 1)
        arr = (arr * 255).astype(np.uint8)
        n_val, n_test = 100, 400
    else:
        from concurrent.futures import ThreadPoolExecutor
        first = None
        for root in (data_dir, os.environ.get("BTL_DATA_DIR"), "/kaggle/input", "./data"):
            if root and os.path.isdir(root):
                hits = glob.glob(os.path.join(root, "**", "000001.jpg"), recursive=True)
                if hits:
                    first = os.path.dirname(hits[0])
                    break
        if first is None:
            raise FileNotFoundError("Không thấy thư mục ảnh CelebA (img_align_celeba/000001.jpg). Gắn dataset jessicali9530/celeba-dataset.")
        paths = [os.path.join(first, f"{i:06d}.jpg") for i in range(1, CELEBA_N + 1)]
        with ThreadPoolExecutor(8) as ex:
            arr = np.stack(list(ex.map(_load_celeba_image, paths)))
        n_val, n_test = CELEBA_N_VAL, CELEBA_N_TEST
    n = len(arr)
    n_train = n - n_val - n_test
    x = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div(255)               # (N,3,64,64) trong [0,1]
    y = torch.zeros(n, dtype=torch.long)
    sl = lambda a, b: (x[a:b].contiguous().to(device), y[a:b].to(device))        # noqa: E731
    (xt, yt), (xv, yv), (xe, ye) = sl(0, n_train), sl(n_train, n_train + n_val), sl(n_train + n_val, n)
    return Dataset("CelebA64", xt, yt, xv, yv, xe, ye)


def load_dataset(name: str = "MNIST", data_dir: str = None, device=None, fake: bool = False) -> Dataset:
    """Trả về Dataset đã chia train/val/test. `fake=True` dùng dữ liệu giả cỡ nhỏ (để kiểm thử mã)."""
    if name not in DATASETS:
        raise ValueError(f"dataset phải là một trong {DATASETS}, nhận {name!r}")
    device = device or get_device()
    if name == "CelebA64":
        return load_celeba(data_dir, device, fake)
    if fake:
        xtr, ytr, xte, yte = _fake_raw(3000, 600)
        n_val = 300
    else:
        roots = [data_dir, os.environ.get("BTL_DATA_DIR"), "/kaggle/input", "./data"]
        try:
            files = {s: _find_idx(s, name, roots) for s in
                     ("train-images-idx3-ubyte", "train-labels-idx1-ubyte", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte")}
            xtr, ytr = read_idx(files["train-images-idx3-ubyte"]), read_idx(files["train-labels-idx1-ubyte"])
            xte, yte = read_idx(files["t10k-images-idx3-ubyte"]), read_idx(files["t10k-labels-idx1-ubyte"])
        except FileNotFoundError:
            import torchvision                      # dự phòng: tải qua torchvision (cần internet)
            cls = getattr(torchvision.datasets, name)
            root = data_dir or "./data"
            tr, te = cls(root, train=True, download=True), cls(root, train=False, download=True)
            xtr, ytr, xte, yte = tr.data.numpy(), tr.targets.numpy(), te.data.numpy(), te.targets.numpy()
        n_val = N_VAL
    assert xtr.shape[1:] == (28, 28) and len(xtr) == len(ytr) and len(xte) == len(yte), (xtr.shape, xte.shape)
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(xtr))
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    def img(a):
        return torch.from_numpy(np.ascontiguousarray(a)).float().div(255).unsqueeze(1).to(device)

    def lab(a):
        return torch.from_numpy(np.ascontiguousarray(a)).long().to(device)

    return Dataset(name, img(xtr[train_idx]), lab(ytr[train_idx]), img(xtr[val_idx]), lab(ytr[val_idx]), img(xte), lab(yte))


def make_generator(seed: int, device) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    return g


def iterate_batches(n: int, batch_size: int, gen: torch.Generator, device):
    """Sinh các chỉ số mini-batch theo thứ tự ngẫu nhiên (mỗi epoch một hoán vị mới). Bỏ batch cuối thiếu để
    kích thước batch luôn cố định (cần cho BatchNorm của GAN)."""
    perm = torch.randperm(n, generator=gen, device=device)
    for i in range(0, n - batch_size + 1, batch_size):
        yield perm[i:i + batch_size]
