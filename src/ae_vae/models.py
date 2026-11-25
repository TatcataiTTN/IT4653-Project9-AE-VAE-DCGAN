"""Autoencoder, VAE và Conditional VAE tích chập (vai A).

Hai kiến trúc (`arch`), cùng một khuôn:
    "mnist"  ảnh 1x28x28 (MNIST, Fashion-MNIST):  encoder 32->64 kênh, decoder 128->64, bản đồ đặc trưng 7x7
    "celeba" ảnh 3x64x64 (CelebA, thí nghiệm E6):  encoder 32->64->128->256, decoder 256->128->64->32, bản đồ đặc trưng 4x4

Kích thước feature map của "mnist" (B = batch):
    Encoder:  (B,1,28,28) --Conv4x4,s2,p1--> (B,32,14,14) --ReLU--Conv4x4,s2,p1--> (B,64,7,7) --ReLU--Flatten--> (B,3136)
              --Linear--> mu (B,z)         [VAE: thêm đầu Linear thứ hai cho logvar (B,z)]
    Decoder:  z (B,z) --Linear--> (B,6272) --view--> (B,128,7,7) --BN?--ReLU--ConvT4x4,s2,p1--> (B,64,14,14)
              --BN?--ReLU--ConvT4x4,s2,p1--> (B,1,28,28) = LOGIT (chưa qua hàm kích hoạt)
Với "celeba" mỗi lớp stride 2 giảm một nửa: 64 -> 32 -> 16 -> 8 -> 4 (encoder) và 4 -> 8 -> 16 -> 32 -> 64 (decoder).

Công thức của lớp tích chập: H_out = (H_in + 2*pad - kernel)/stride + 1 = (28 + 2 - 4)/2 + 1 = 14, rồi 7.
Công thức của ConvTranspose: H_out = (H_in - 1)*stride - 2*pad + kernel = (7 - 1)*2 - 2 + 4 = 14, rồi 28.

Decoder được dùng LẠI NGUYÊN VẸN làm Generator của DCGAN (xem src/gan/models.py): AE, VAE và GAN khác nhau ở hàm mục tiêu,
không phải ở dung lượng mô hình (thiết kế công bằng, KE_HOACH mục 3.1). Đầu ra là logit: AE/VAE áp dụng sigmoid (ảnh [0,1]),
Generator áp dụng tanh (ảnh [-1,1]).

CVAE (thí nghiệm E8): nhãn y (one-hot) được đưa vào CẢ HAI phía: encoder nhận thêm 10 kênh ảnh (mỗi kênh là bản đồ hằng 0 hoặc 1
của một lớp), decoder nhận [z, one_hot(y)]. Khi sinh ảnh: lấy z ~ N(0, I) và chọn nhãn tùy ý.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLASSES = 10

ARCHS = {
    "mnist": {"in_ch": 1, "size": 28, "enc": (32, 64), "dec": (128, 64), "disc": (64, 128), "hw": 7},
    "celeba": {"in_ch": 3, "size": 64, "enc": (32, 64, 128, 256), "dec": (256, 128, 64, 32), "disc": (64, 128, 256, 512), "hw": 4},
}


def one_hot(y: torch.Tensor, n: int = N_CLASSES) -> torch.Tensor:
    return F.one_hot(y, n).float()


def label_planes(y: torch.Tensor, size: int, n: int = N_CLASSES) -> torch.Tensor:
    """Nhãn thành n kênh ảnh (B,n,size,size): kênh y = 1 ở mọi pixel, các kênh khác = 0."""
    return one_hot(y, n).view(len(y), n, 1, 1).expand(-1, -1, size, size)


class Encoder(nn.Module):
    def __init__(self, z_dim: int, variational: bool, arch: str = "mnist", extra_ch: int = 0):
        super().__init__()
        a = ARCHS[arch]
        layers, prev = [], a["in_ch"] + extra_ch
        for c in a["enc"]:
            layers += [nn.Conv2d(prev, c, 4, 2, 1), nn.ReLU()]
            prev = c
        self.conv = nn.Sequential(*layers, nn.Flatten())
        feat = a["enc"][-1] * a["hw"] * a["hw"]
        self.mu = nn.Linear(feat, z_dim)
        self.logvar = nn.Linear(feat, z_dim) if variational else None

    def forward(self, x):
        h = self.conv(x)
        return self.mu(h), (self.logvar(h) if self.logvar is not None else None)


class Decoder(nn.Module):
    """z -> logit ảnh. `use_bn=False` bỏ BatchNorm (biến thể `no_bn` của thí nghiệm E4)."""

    def __init__(self, z_dim: int, use_bn: bool = True, arch: str = "mnist"):
        super().__init__()
        a = ARCHS[arch]
        norm = (lambda c: nn.BatchNorm2d(c)) if use_bn else (lambda c: nn.Identity())
        self.first, self.hw = a["dec"][0], a["hw"]
        self.fc = nn.Linear(z_dim, self.first * self.hw * self.hw)
        layers = [norm(self.first), nn.ReLU()]
        for prev, c in zip(a["dec"][:-1], a["dec"][1:]):
            layers += [nn.ConvTranspose2d(prev, c, 4, 2, 1), norm(c), nn.ReLU()]
        layers.append(nn.ConvTranspose2d(a["dec"][-1], a["in_ch"], 4, 2, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, z):
        return self.net(self.fc(z).view(-1, self.first, self.hw, self.hw))


class AE(nn.Module):
    """Autoencoder thường: z = Enc(x), x_hat = Dec(z). Chỉ có số hạng tái tạo, KHÔNG có ràng buộc lên z."""
    kind = "AE"

    def __init__(self, z_dim: int, arch: str = "mnist"):
        super().__init__()
        self.z_dim = z_dim
        self.encoder = Encoder(z_dim, variational=False, arch=arch)
        self.decoder = Decoder(z_dim, arch=arch)

    def encode(self, x, y=None):                       # `y` bị bỏ qua: giữ chung giao diện với CVAE
        return self.encoder(x)[0]

    def decode(self, z, y=None):
        return self.decoder(z)

    def forward(self, x, y=None):
        z = self.encode(x)
        return self.decode(z), z


class VAE(nn.Module):
    """VAE: q(z|x) = N(mu(x), diag(exp(logvar(x)))), tiên nghiệm p(z) = N(0, I)."""
    kind = "VAE"

    def __init__(self, z_dim: int, arch: str = "mnist"):
        super().__init__()
        self.z_dim = z_dim
        self.encoder = Encoder(z_dim, variational=True, arch=arch)
        self.decoder = Decoder(z_dim, arch=arch)

    def encode(self, x, y=None):
        return self.encoder(x)            # (mu, logvar)

    def decode(self, z, y=None):
        return self.decoder(z)

    @staticmethod
    def reparameterize(mu, logvar):
        """Reparameterization trick: z = mu + sigma * eps, eps ~ N(0, I).

        Vì sao cần: phép LẤY MẪU z ~ N(mu, sigma^2) là ngẫu nhiên, không có đạo hàm theo mu và sigma, nên gradient không
        thể chảy ngược qua nó. Viết lại z = mu + sigma * eps tách tính ngẫu nhiên sang eps (không phụ thuộc tham số);
        khi đó z là hàm KHẢ VI của mu và logvar, và dz/dmu = 1, dz/dsigma = eps.
        """
        eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    def forward(self, x, y=None):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar


class CVAE(VAE):
    """VAE có điều kiện nhãn (E8): q(z|x,y) và p(x|z,y). Decoder nhận z ghép one-hot(y)."""
    kind = "CVAE"

    def __init__(self, z_dim: int, arch: str = "mnist"):
        nn.Module.__init__(self)
        self.z_dim, self.arch = z_dim, arch
        self.encoder = Encoder(z_dim, variational=True, arch=arch, extra_ch=N_CLASSES)
        self.decoder = Decoder(z_dim + N_CLASSES, arch=arch)

    def encode(self, x, y=None):
        return self.encoder(torch.cat([x, label_planes(y, x.shape[-1])], 1))

    def decode(self, z, y=None):
        return self.decoder(torch.cat([z, one_hot(y)], 1))

    def forward(self, x, y=None):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, y), mu, logvar


VARIATIONAL = ("VAE", "CVAE")


def build_model(kind: str, z_dim: int, arch: str = "mnist") -> nn.Module:
    return {"AE": AE, "VAE": VAE, "CVAE": CVAE}[kind](z_dim, arch)


def count_params(*modules) -> int:
    return sum(p.numel() for m in modules for p in m.parameters())
