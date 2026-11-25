"""DCGAN cho ảnh 1x28x28 hoặc 3x64x64 (vai B); có bản điều kiện nhãn CGAN cho E8.

Generator   = Decoder của AE/VAE (src/ae_vae/models.py) + tanh:  z (B,z) -> ảnh trong [-1,1].
              "mnist":  Linear -> (128,7,7) -> [BN] ReLU -> ConvT -> (64,14,14) -> [BN] ReLU -> ConvT -> (1,28,28) -> tanh.
Discriminator ("mnist"):  (B,1,28,28) --Conv4x4,s2--> (64,14,14) LeakyReLU(0.2) --Conv4x4,s2--> (128,7,7) [BN] LeakyReLU(0.2)
              --Flatten--> Linear -> 1 logit (B,). Không có sigmoid ở cuối; dùng BCE-with-logits cho ổn định số học.
              "celeba": 4 lớp Conv stride 2 (64,128,256,512 kênh), 64 -> 32 -> 16 -> 8 -> 4.

Khởi tạo trọng số theo bài báo DCGAN (Radford et al. 2016): Conv/Linear ~ N(0, 0.02), BatchNorm: weight ~ N(1, 0.02), bias = 0.
Ảnh thật được đưa về [-1,1] (x*2-1) để khớp với tanh của Generator.

CGAN (E8, Mirza & Osindero 2014): `n_classes > 0`. Generator nhận [z, one_hot(y)]; Discriminator nhận ảnh ghép thêm 10 kênh nhãn.
Với n_classes = 0 (mặc định) hai lớp này hoạt động y hệt DCGAN không điều kiện.
"""
import torch
import torch.nn as nn

from src.ae_vae.models import ARCHS, Decoder, label_planes, one_hot


def init_weights(m: nn.Module) -> None:
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


class Generator(nn.Module):
    def __init__(self, z_dim: int, use_bn: bool = True, arch: str = "mnist", n_classes: int = 0):
        super().__init__()
        self.z_dim, self.n_classes = z_dim, n_classes
        self.decoder = Decoder(z_dim + n_classes, use_bn=use_bn, arch=arch)      # cùng lớp với decoder của AE/VAE

    def forward(self, z, y=None):
        if self.n_classes:
            z = torch.cat([z, one_hot(y, self.n_classes)], 1)
        return torch.tanh(self.decoder(z))


class Discriminator(nn.Module):
    def __init__(self, use_bn: bool = True, arch: str = "mnist", n_classes: int = 0):
        super().__init__()
        a = ARCHS[arch]
        self.n_classes, self.size = n_classes, a["size"]
        norm = (lambda c: nn.BatchNorm2d(c)) if use_bn else (lambda c: nn.Identity())
        layers, prev = [], a["in_ch"] + n_classes
        for i, c in enumerate(a["disc"]):
            layers.append(nn.Conv2d(prev, c, 4, 2, 1))
            if i > 0:
                layers.append(norm(c))
            layers.append(nn.LeakyReLU(0.2))
            prev = c
        layers += [nn.Flatten(), nn.Linear(a["disc"][-1] * a["hw"] * a["hw"], 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x, y=None):
        if self.n_classes:
            x = torch.cat([x, label_planes(y, self.size, self.n_classes)], 1)
        return self.net(x).squeeze(1)
