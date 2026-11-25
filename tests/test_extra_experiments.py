"""Kiểm thử E6 (CelebA 64x64), E7 (bất thường), E8 (CVAE, CGAN) trên dữ liệu GIẢ cỡ nhỏ (CPU)."""
import json

import numpy as np
import pytest
import torch

from src import runner
from src.ae_vae.models import CVAE, VAE, build_model, label_planes, one_hot
from src.data import ARCH_OF, load_dataset
from src.eval.anomaly import auroc, exclude_digit
from src.eval.metrics import evaluate_checkpoint, label_stats
from src.gan.models import Discriminator, Generator
from src.run_log import read_log

CPU = torch.device("cpu")


# ---------------------------------------------------------------- E7
def test_auroc_matches_sklearn_including_ties():
    from sklearn.metrics import roc_auc_score
    rng = np.random.RandomState(0)
    for _ in range(5):
        pos, neg = rng.randint(0, 20, 50).astype(float), rng.randint(0, 20, 200).astype(float)      # nhiều điểm trùng
        y = np.r_[np.ones(50), np.zeros(200)]
        assert abs(auroc(pos, neg) - roc_auc_score(y, np.r_[pos, neg])) < 1e-12
    assert auroc([5, 6], [1, 2]) == 1.0 and auroc([1, 2], [5, 6]) == 0.0 and auroc([1, 1], [1, 1]) == 0.5


def test_exclude_digit_removes_it_everywhere():
    d = load_dataset("MNIST", device=CPU, fake=True)
    e = exclude_digit(d, 3)
    for y in (e.y_train, e.y_val, e.y_test):
        assert (y != 3).all()
    assert len(e.x_train) == int((d.y_train != 3).sum()) and len(e.x_train) < len(d.x_train)


def test_runner_e7_logs_auroc(tmp_path):
    log = str(tmp_path / "l.csv")
    args = ["--plan", runner.DEFAULT_PLAN, "--log", log, "--results", str(tmp_path / "r"), "--fake-data", "--cpu", "--epochs", "1"]
    assert runner.main(["train", "--ids", "E7-AE-z32-heldout_3-s0", *args]) == 0
    r = read_log(log)[0]
    assert r["status"] == "ok" and 0.0 <= float(r["auroc"]) <= 1.0
    cfg = json.loads(r["config_json"])
    assert cfg["heldout_digit"] == 3 and cfg["n_anomaly"] > 0 and cfg["n_normal"] > cfg["n_anomaly"]


# ---------------------------------------------------------------- E8
def test_conditional_models_use_labels():
    x, y = torch.rand(6, 1, 28, 28), torch.randint(0, 10, (6,))
    m = CVAE(8)
    logits, mu, lv = m(x, y)
    assert logits.shape == x.shape and mu.shape == (6, 8)
    z = torch.randn(6, 8)
    m.eval()
    assert not torch.equal(m.decode(z, y), m.decode(z, (y + 1) % 10))                # nhãn khác -> ảnh khác
    assert label_planes(y, 28).shape == (6, 10, 28, 28) and one_hot(y).sum() == 6
    g, d = Generator(8, n_classes=10), Discriminator(n_classes=10)
    g.eval()
    img = g(z, y)
    assert img.shape == x.shape and d(img, y).shape == (6,)
    assert not torch.equal(g(z, y), g(z, (y + 1) % 10))


def test_label_stats_cond_acc():
    class Id(torch.nn.Module):                       # "bộ phân loại" đọc nhãn từ pixel đầu tiên
        def forward(self, x):
            return torch.nn.functional.one_hot((x[:, 0, 0, 0] * 9).round().long(), 10).float() * 10
    imgs = torch.zeros(20, 1, 28, 28)
    labels = torch.arange(20) % 10
    imgs[:, 0, 0, 0] = labels.float() / 9
    assert label_stats(Id(), imgs, labels=labels)["cond_acc"] == 1.0
    assert label_stats(Id(), imgs, labels=(labels + 1) % 10)["cond_acc"] == 0.0


def test_runner_e8_train_and_eval(tmp_path):
    log = str(tmp_path / "l.csv")
    args = ["--plan", runner.DEFAULT_PLAN, "--log", log, "--results", str(tmp_path / "r"), "--fake-data", "--cpu", "--epochs", "1"]
    assert runner.main(["train", "--experiment", "E8", *args]) == 0
    assert {r["run_id"]: r["status"] for r in read_log(log)} == {"E8-CVAE-z32-s0": "ok", "E8-CGAN-z32-s0": "ok"}
    assert runner.main(["eval", "--experiment", "E8", "--no-fid", *args]) == 0
    ev = [r for r in read_log(log) if r["run_id"].endswith("-eval")]
    assert len(ev) == 2 and all(r["status"] == "ok" and r["experiment"] == "E8" for r in ev)
    assert all(0.0 <= json.loads(r["config_json"])["cond_acc"] <= 1.0 for r in ev)


# ---------------------------------------------------------------- E6
def test_celeba_architecture_shapes():
    x = torch.rand(3, 3, 64, 64)
    for kind in ("AE", "VAE"):
        m = build_model(kind, 16, "celeba")
        out = m(x)[0]
        assert out.shape == x.shape
    g, d = Generator(10, arch="celeba"), Discriminator(arch="celeba")
    g.eval()
    img = g(torch.randn(3, 10))
    assert img.shape == x.shape and d(img).shape == (3,)
    assert isinstance(VAE(4, "celeba").encoder.conv[-2], torch.nn.ReLU)


def test_celeba_fake_dataset_and_arch_mapping():
    d = load_dataset("CelebA64", device=CPU, fake=True)
    assert d.x_train.shape[1:] == (3, 64, 64) and d.x_test.shape[1:] == (3, 64, 64) and len(d.x_test) == 400
    assert 0 <= d.x_train.min() and d.x_train.max() <= 1
    assert ARCH_OF == {"MNIST": "mnist", "FashionMNIST": "mnist", "CelebA64": "celeba"}


def test_runner_e6_train_and_eval_with_stub_extractor(tmp_path):
    log = str(tmp_path / "l.csv")
    args = ["--plan", runner.DEFAULT_PLAN, "--log", log, "--results", str(tmp_path / "r"), "--fake-data", "--cpu", "--epochs", "1"]
    assert runner.main(["train", "--experiment", "E6", *args]) == 0
    rows = read_log(log)
    assert {r["run_id"]: r["status"] for r in rows} == {"E6-DCGAN-z100-s0": "ok", "E6-VAE-z128-s0": "ok"}
    assert all(json.loads(r["config_json"])["arch"] == "celeba" for r in rows)
    # CelebA chỉ có FID: không dùng --no-fid được
    with pytest.raises(SystemExit):
        runner.main(["eval", "--experiment", "E6", "--no-fid", *args])
    # đánh giá checkpoint bằng bộ trích đặc trưng giả (không cần trọng số Inception)
    from src.eval.fid import stats
    data = load_dataset("CelebA64", device=CPU, fake=True)
    stub = lambda x: x.flatten(1)[:, :48]                                     # noqa: E731
    real = stats(stub(data.x_test))
    ev = evaluate_checkpoint(str(tmp_path / "r" / "E6-VAE-z128-s0" / "model.pt"), None, CPU, None, stub, real, n=200)
    assert ev["kind"] == "VAE" and ev["fid"] >= 0 and "fid_clf" not in ev
