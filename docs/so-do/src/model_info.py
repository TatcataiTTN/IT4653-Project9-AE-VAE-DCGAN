"""Chạy thử từng mô hình (CPU, đầu vào ngẫu nhiên) để lấy kích thước tensor sau từng lớp và số tham số. Ghi model_info.json."""
import json, sys
REPO = sys.argv[1]
sys.path.insert(0, REPO)
import torch, torch.nn as nn
from src.ae_vae.models import AE, VAE, CVAE, count_params
from src.gan.models import Generator, Discriminator
from src.eval.classifier import Classifier
torch.manual_seed(0)
Z = 32
def trace(seq, x):
    out = []
    for m in seq:
        x = m(x)
        out.append({"layer": type(m).__name__, "repr": repr(m), "shape": list(x.shape[1:]), "params": sum(p.numel() for p in m.parameters())})
    return out
B = 2
x = torch.rand(B, 1, 28, 28)
info = {}
vae = VAE(Z); ae = AE(Z)
enc = trace(vae.encoder.conv, x)
h = vae.encoder.conv(x)
info["encoder"] = {"conv": enc, "mu": {"shape": [Z], "params": sum(p.numel() for p in vae.encoder.mu.parameters())},
                   "logvar": {"shape": [Z], "params": sum(p.numel() for p in vae.encoder.logvar.parameters())}, "flat": list(h.shape[1:])}
dec = vae.decoder
zz = torch.randn(B, Z)
fc = dec.fc(zz)
info["decoder"] = {"fc": {"shape": list(fc.shape[1:]), "params": sum(p.numel() for p in dec.fc.parameters())},
                   "view": [dec.first, dec.hw, dec.hw], "net": trace(dec.net, fc.view(-1, dec.first, dec.hw, dec.hw))}
info["params"] = {"AE": count_params(ae), "VAE": count_params(vae), "AE_enc": count_params(ae.encoder), "VAE_enc": count_params(vae.encoder),
                  "dec": count_params(vae.decoder), "CVAE": count_params(CVAE(Z)), "G": count_params(Generator(Z)), "D": count_params(Discriminator()),
                  "G_nobn": count_params(Generator(Z, use_bn=False)), "D_nobn": count_params(Discriminator(use_bn=False)),
                  "CG": count_params(Generator(Z, n_classes=10)), "CD": count_params(Discriminator(n_classes=10)), "clf": count_params(Classifier())}
D = Discriminator()
info["disc"] = trace(D.net, x * 2 - 1)
c = Classifier()
info["clf"] = trace(c.conv, x) + trace(c.fc, c.conv(x)) + trace([c.out], c.fc(c.conv(x)))
cv = CVAE(Z)
y = torch.tensor([3, 7])
info["cvae"] = {"enc_in_ch": cv.encoder.conv[0].in_channels, "dec_in": cv.decoder.fc.in_features,
                "enc_first_params": sum(p.numel() for p in cv.encoder.conv[0].parameters())}
CDis = Discriminator(n_classes=10)
info["cgan"] = {"d_in_ch": CDis.net[0].in_channels, "g_in": Generator(Z, n_classes=10).decoder.fc.in_features}
json.dump(info, open("model_info.json", "w"), indent=1, ensure_ascii=False)
for k, v in info["params"].items(): print(k, v)
print("enc", [(l["layer"], l["shape"], l["params"]) for l in enc]); print("dec", [(l["layer"], l["shape"], l["params"]) for l in info["decoder"]["net"]])
print("disc", [(l["layer"], l["shape"], l["params"]) for l in info["disc"]]); print("clf", [(l["layer"], l["shape"], l["params"]) for l in info["clf"]])
print(info["cvae"], info["cgan"], info["decoder"]["fc"], info["encoder"]["mu"])
