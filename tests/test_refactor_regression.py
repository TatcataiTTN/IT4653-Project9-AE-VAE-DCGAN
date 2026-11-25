"""Bảo đảm việc khái quát hóa mô hình (arch, điều kiện nhãn) KHÔNG làm đổi số liệu của MNIST.

Các lớp tham chiếu bên dưới là bản gốc đã được chạy và kiểm chứng trên GPU Kaggle ngày 24/11/2026 (E1, E4: cùng mã, cùng seed trên
hai tài khoản cho kết quả giống hệt). Cùng seed thì bản mới phải cho cùng tên tham số, cùng giá trị khởi tạo và cùng đầu ra.
"""
import torch
import torch.nn as nn

from src.ae_vae.models import AE, VAE
from src.gan.models import Discriminator, Generator


class RefEncoder(nn.Module):
    def __init__(s, z, var):
        super().__init__()
        s.conv = nn.Sequential(nn.Conv2d(1, 32, 4, 2, 1), nn.ReLU(), nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(), nn.Flatten())
        s.mu = nn.Linear(64 * 7 * 7, z)
        s.logvar = nn.Linear(64 * 7 * 7, z) if var else None

    def forward(s, x):
        h = s.conv(x)
        return s.mu(h), (s.logvar(h) if s.logvar is not None else None)


class RefDecoder(nn.Module):
    def __init__(s, z, use_bn=True):
        super().__init__()
        norm = (lambda c: nn.BatchNorm2d(c)) if use_bn else (lambda c: nn.Identity())
        s.fc = nn.Linear(z, 128 * 7 * 7)
        s.net = nn.Sequential(norm(128), nn.ReLU(), nn.ConvTranspose2d(128, 64, 4, 2, 1), norm(64), nn.ReLU(), nn.ConvTranspose2d(64, 1, 4, 2, 1))

    def forward(s, z):
        return s.net(s.fc(z).view(-1, 128, 7, 7))


class RefDiscriminator(nn.Module):
    def __init__(s, use_bn=True):
        super().__init__()
        norm = (lambda c: nn.BatchNorm2d(c)) if use_bn else (lambda c: nn.Identity())
        s.net = nn.Sequential(nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2), nn.Conv2d(64, 128, 4, 2, 1), norm(128), nn.LeakyReLU(0.2),
                              nn.Flatten(), nn.Linear(128 * 7 * 7, 1))

    def forward(s, x):
        return s.net(x).squeeze(1)


class RefAE(nn.Module):
    def __init__(s, z):
        super().__init__()
        s.encoder, s.decoder = RefEncoder(z, False), RefDecoder(z)


class RefVAE(nn.Module):
    def __init__(s, z):
        super().__init__()
        s.encoder, s.decoder = RefEncoder(z, True), RefDecoder(z)


class RefGenerator(nn.Module):
    def __init__(s, z, use_bn=True):
        super().__init__()
        s.decoder = RefDecoder(z, use_bn)

    def forward(s, z):
        return torch.tanh(s.decoder(z))


def _same_params(a, b):
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))


def test_ae_vae_identical_to_reference():
    x = torch.rand(4, 1, 28, 28)
    for z in (2, 32):
        torch.manual_seed(1); ref = RefAE(z); torch.manual_seed(1); new = AE(z)
        _same_params(ref, new)
        ref.eval(); new.eval()
        assert torch.equal(ref.decoder(ref.encoder(x)[0]), new(x)[0])
        torch.manual_seed(1); ref = RefVAE(z); torch.manual_seed(1); new = VAE(z)
        _same_params(ref, new)
        ref.train(); new.train()
        torch.manual_seed(5)
        mu, lv = ref.encoder(x); out_ref = ref.decoder(mu + torch.exp(0.5 * lv) * torch.randn_like(mu))
        torch.manual_seed(5)
        out_new, mu2, _ = new(x)
        assert torch.equal(mu, mu2) and torch.equal(out_ref, out_new)


def test_gan_identical_to_reference():
    for bn in (True, False):
        torch.manual_seed(2); ref = RefGenerator(32, bn); torch.manual_seed(2); new = Generator(32, bn)
        _same_params(ref, new)
        z = torch.randn(4, 32)
        ref.eval(); new.eval()
        assert torch.equal(ref(z), new(z))
        torch.manual_seed(3); ref = RefDiscriminator(bn); torch.manual_seed(3); new = Discriminator(bn)
        _same_params(ref, new)
        x = torch.rand(4, 1, 28, 28)
        ref.eval(); new.eval()
        assert torch.equal(ref(x), new(x))
