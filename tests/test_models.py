"""Kiểm thử mô hình AE/VAE/DCGAN: kích thước, reparameterization, KL, dùng chung decoder."""
import torch

from src.ae_vae.models import AE, VAE, Decoder
from src.ae_vae.train import kl_divergence, vae_loss
from src.gan.models import Discriminator, Generator


def test_shapes_ae_vae():
    x = torch.rand(5, 1, 28, 28)
    for z in (2, 8, 32, 128):
        logits, code = AE(z)(x)
        assert logits.shape == (5, 1, 28, 28) and code.shape == (5, z)
        logits, mu, lv = VAE(z)(x)
        assert logits.shape == (5, 1, 28, 28) and mu.shape == lv.shape == (5, z)


def test_kl_nonnegative_and_zero_at_prior():
    assert kl_divergence(torch.zeros(4, 7), torch.zeros(4, 7)).item() == 0.0
    g = torch.Generator().manual_seed(0)
    for _ in range(20):
        mu, lv = torch.randn(16, 5, generator=g) * 2, torch.randn(16, 5, generator=g)
        assert kl_divergence(mu, lv).item() >= 0.0


def test_kl_matches_closed_form():
    """KL(N(mu, s^2) || N(0,1)) = log(1/s) + (s^2 + mu^2)/2 - 1/2 cho một chiều."""
    mu, s = torch.tensor([[1.5]]), torch.tensor([[0.7]])
    expected = (-torch.log(s) + (s ** 2 + mu ** 2) / 2 - 0.5).item()
    assert abs(kl_divergence(mu, 2 * torch.log(s)).item() - expected) < 1e-6


def test_reparameterization_gradient_reaches_mu_and_logvar():
    model = VAE(8)
    x = torch.rand(6, 1, 28, 28)
    logits, mu, lv = model(x)
    loss, _, _ = vae_loss(logits, x, mu, lv)
    loss.backward()
    assert model.encoder.mu.weight.grad.abs().sum() > 0
    assert model.encoder.logvar.weight.grad.abs().sum() > 0


def test_reparameterize_statistics():
    torch.manual_seed(0)
    mu, lv = torch.full((20000, 1), 2.0), torch.full((20000, 1), 2 * torch.log(torch.tensor(0.5)).item())
    z = VAE.reparameterize(mu, lv)
    assert abs(z.mean().item() - 2.0) < 0.02 and abs(z.std().item() - 0.5) < 0.02


def test_generator_shares_decoder_class_and_ranges():
    g = Generator(32)
    assert isinstance(g.decoder, Decoder)
    assert sum(p.numel() for p in g.decoder.parameters()) == sum(p.numel() for p in AE(32).decoder.parameters())
    out = g(torch.randn(4, 32))
    assert out.shape == (4, 1, 28, 28) and out.min() >= -1 and out.max() <= 1
    assert Discriminator()(out).shape == (4,)


def test_no_bn_variant_has_no_batchnorm():
    has_bn = lambda m: any(isinstance(x, torch.nn.BatchNorm2d) for x in m.modules())
    assert has_bn(Generator(8, True)) and has_bn(Discriminator(True))
    assert not has_bn(Generator(8, False)) and not has_bn(Discriminator(False))
