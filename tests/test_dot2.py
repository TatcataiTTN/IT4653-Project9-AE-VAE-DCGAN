"""Kiểm thử phần mã đợt 2 (E10 đến E15) trên CPU, dữ liệu giả."""
import math
import os

import pytest
import torch

from src.ae_vae.train import kl_divergence, train_ae_vae, vae_loss
from src.data import load_dataset
from src.eval.metrics import inception_score
from src.eval.prdc import prdc
from src.eval.sharpness import sharpness
from src.gan.train import train_dcgan
from src.hparams import parse_variant
from src.stats import mean_ci, permutation_p, welch


@pytest.fixture(scope="module")
def fake():
    return load_dataset("MNIST", fake=True, device=torch.device("cpu"))


def test_parse_new_keys():
    assert parse_variant("gloss_sat+lrd_1e-3") == {"gloss": "sat", "lrd": 1e-3}
    assert parse_variant("bn_0+lr_1e-3+b1_0.9+r1_10") == {"bn": 0, "lr": 1e-3, "b1": 0.9, "r1": 10.0}
    assert parse_variant("budget_200") == {"budget": 200.0}
    with pytest.raises(ValueError):
        parse_variant("gloss_xyz")


def test_vae_loss_free_bits_and_default_unchanged():
    torch.manual_seed(0)
    logits, x = torch.randn(8, 1, 28, 28), torch.rand(8, 1, 28, 28)
    mu, lv = torch.randn(8, 4) * 0.01, torch.zeros(8, 4)
    loss, bce, kl = vae_loss(logits, x, mu, lv, 1.0)
    assert torch.equal(kl, kl_divergence(mu, lv))                       # không đổi so với E1
    loss_fb, _, kl_fb = vae_loss(logits, x, mu, lv, 1.0, free_bits=0.5)
    assert torch.allclose(kl_fb, kl, atol=1e-6)                         # KL ghi nhật ký vẫn là KL thật
    assert float(loss_fb - bce) == pytest.approx(4 * 0.5, abs=1e-6)     # KL gần 0 nên mỗi chiều bị nâng lên sàn 0,5


def test_budget_checkpoints_and_stop(fake, tmp_path):
    res = train_ae_vae("AE", 8, 0, fake, epochs=200, device=torch.device("cpu"), out_dir=str(tmp_path), log=lambda *a: None,
                       snapshot_epochs=(), budget_s=16)
    marks = sorted(f for f in os.listdir(tmp_path) if f.startswith("model_b"))
    assert marks == ["model_b002.pt", "model_b004.pt", "model_b008.pt", "model_b016.pt"] and len(res["budget_log"]) == 4
    assert res["epochs_done"] < 200 and res["update_time_s"] >= 16


def test_gan_saturating_dsteps_diag(fake, tmp_path):
    calls = []
    res = train_dcgan("baseline", 8, 0, fake, epochs=1, device=torch.device("cpu"), out_dir=str(tmp_path), log=lambda *a: None,
                      g_loss="sat", d_steps=3, use_bn=False, r1_gamma=1.0, monitor=lambda G: calls.append(1) or {"entropy_bits": 1.0,
                      "fd_light": 1.0, "n_classes": 1}, diag_every=2)
    assert res["config"]["g_loss"] == "sat" and res["config"]["d_steps"] == 3 and res["config"]["use_bn"] is False
    assert os.path.exists(tmp_path / "losses_diag.csv") and calls
    with pytest.raises(ValueError):
        train_dcgan("baseline", 8, 0, fake, epochs=1, device=torch.device("cpu"), g_loss="bad")


def test_metrics_helpers():
    assert inception_score(torch.eye(10).repeat(50, 1))[0] == pytest.approx(10, rel=1e-6)
    r = torch.randn(400, 6)
    p = prdc(r, r[torch.randperm(400)] * 0.2, device="cpu")
    assert p["precision"] > 0.9 and p["recall"] < 0.2                 # ảnh sinh dồn vào giữa: nét nhưng không phủ
    x = torch.rand(8, 1, 28, 28)
    assert sharpness(x)["lap_var"] > sharpness(torch.nn.functional.avg_pool2d(x, 3, 1, 1))["lap_var"]
    m, lo, hi = mean_ci([1.0, 2.0, 3.0, 4.0, 5.0])
    assert lo <= m <= hi and m == 3
    t, df, pv = welch([12.9, 12.3, 11.3], [26.0, 23.5, 27.5])
    assert pv == pytest.approx(0.00306, abs=1e-4)                       # khớp scipy.stats.ttest_ind(equal_var=False)
    assert permutation_p([1, 2, 3], [10, 11, 12], n_perm=2000) < 0.15


def test_merge_accepts_checkpoint_eval_ids():
    from tools.merge_logs import check_row
    plan = {"E12-VAE-z32-ckpt1-s0": {"epochs": "30", "experiment": "E12"}}
    row = {"run_id": "E12-VAE-z32-ckpt1-s0-ep05-eval", "status": "ok", "epochs": ""}
    assert check_row(row, plan) is None
    assert check_row(dict(row, run_id="E12-VAE-z32-ckpt1-s0-b025-eval"), plan) is None
    assert check_row(dict(row, run_id="E12-VAE-z32-ckpt1-s9-ep05-eval"), plan) is not None


def test_e17_e18_variants_parse_and_build():
    import torch
    from src.gan.models import Discriminator, add_spectral_norm, init_weights
    hp = parse_variant("dw_0.5+sn_1")
    assert hp == {"dw": 0.5, "sn": 1}
    assert parse_variant("recon_gauss") == {"recon": "gauss"}
    with pytest.raises(ValueError):
        parse_variant("recon_huber")
    D = Discriminator(use_bn=False, width=2.0)
    D.apply(init_weights)
    add_spectral_norm(D)
    assert D.net[0].out_channels == 128
    assert D(torch.rand(3, 1, 28, 28)).shape == (3,)


def test_recon_losses_and_default_unchanged():
    import torch
    from src.ae_vae.train import bce_loss, recon_loss, vae_loss
    torch.manual_seed(0)
    logits, x = torch.randn(4, 1, 28, 28), torch.rand(4, 1, 28, 28)
    mu, lv = torch.randn(4, 8), torch.randn(4, 8)
    assert torch.equal(vae_loss(logits, x, mu, lv)[0], vae_loss(logits, x, mu, lv, recon="bce")[0])
    assert torch.equal(recon_loss(logits, x, "bce"), bce_loss(logits, x))
    m = torch.sigmoid(logits)
    assert torch.allclose(recon_loss(logits, x, "mse"), (m - x).pow(2).sum() / 4)
    ls = torch.zeros(())
    assert torch.allclose(recon_loss(logits, x, "gauss", ls), 0.5 * (m - x).pow(2).sum() / 4)


def test_slerp_keeps_norm_and_endpoints():
    import torch
    from src.ae_vae.latent import choose_pairs_balanced, interp_u
    g = torch.Generator().manual_seed(0)
    u1, u2 = torch.randn(5, 32, generator=g), torch.randn(5, 32, generator=g)
    t = torch.linspace(0, 1, 11)
    for m in ("lerp", "slerp"):
        p = interp_u(u1, u2, t, m)
        assert torch.allclose(p[:, 0], u1, atol=1e-5) and torch.allclose(p[:, -1], u2, atol=1e-5)
    mid_l = interp_u(u1, u2, t, "lerp")[:, 5].norm(dim=1)
    mid_s = interp_u(u1, u2, t, "slerp")[:, 5].norm(dim=1)
    assert (mid_s > mid_l).all()
    y = torch.arange(1000) % 10
    pairs = choose_pairs_balanced(y, 5, 5, seed=1)
    assert all(y[a] == y[b] for a, b in pairs[:5]) and all(y[a] != y[b] for a, b in pairs[5:])
    assert pairs == choose_pairs_balanced(y, 5, 5, seed=1)
