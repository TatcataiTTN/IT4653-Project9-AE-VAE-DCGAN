"""Kiểm thử huấn luyện và bộ chạy end-to-end trên dữ liệu GIẢ cỡ nhỏ (CPU, vài giây). Không tạo ra số liệu thật."""
import os

import pytest
import torch

from src import runner
from src.ae_vae.train import train_ae_vae
from src.data import load_dataset
from src.gan.train import VARIANTS, train_dcgan
from src.run_log import LOG_PATH, read_log

CPU = torch.device("cpu")


@pytest.fixture(scope="module")
def data():
    return load_dataset("MNIST", device=CPU, fake=True)


def test_ae_vae_train_and_determinism(data):
    r = {}
    for kind in ("AE", "VAE"):
        a = train_ae_vae(kind, 4, seed=3, data=data, epochs=2, device=CPU, snapshot_epochs=(), log=lambda *_: None)
        b = train_ae_vae(kind, 4, seed=3, data=data, epochs=2, device=CPU, snapshot_epochs=(), log=lambda *_: None)
        assert a["status"] == "ok" and a["metrics"]["recon_mse"] == b["metrics"]["recon_mse"]      # cùng seed -> cùng số (CPU)
        assert a["history"][-1]["train_bce"] < a["history"][0]["train_bce"]                         # loss giảm
        r[kind] = a
    assert r["VAE"]["metrics"]["kl"] >= 0 and r["AE"]["metrics"]["kl"] is None
    c = train_ae_vae("VAE", 4, seed=4, data=data, epochs=2, device=CPU, snapshot_epochs=(), log=lambda *_: None)
    assert c["metrics"]["recon_mse"] != r["VAE"]["metrics"]["recon_mse"]                            # khác seed -> khác số


@pytest.mark.parametrize("variant", list(VARIANTS))
def test_every_gan_variant_runs(data, variant, tmp_path):
    r = train_dcgan(variant, 8, seed=0, data=data, epochs=1, device=CPU, out_dir=str(tmp_path), snapshot_epochs=(1,), log=lambda *_: None)
    assert r["status"] == "ok" and r["loss_d_last"] > 0
    for f in ("model.pt", "losses.csv", "history.json", "samples_epoch01.png"):
        assert os.path.exists(tmp_path / f), f
    assert len(open(tmp_path / "losses.csv").read().splitlines()) == 1 + (len(data.x_train) // 128)   # một dòng mỗi bước


def test_gan_variant_settings(data):
    from src.gan.train import variant_config
    assert variant_config("baseline") == {"use_bn": True, "lr_d": 2e-4, "real_label": 1.0, "r1_gamma": 0.0}
    assert variant_config("no_bn")["use_bn"] is False
    assert variant_config("lr_d_1e-3")["lr_d"] == 1e-3
    assert variant_config("label_smooth_0.9")["real_label"] == 0.9
    with pytest.raises(ValueError):
        variant_config("khong_co")


def _args(tmp_path, *extra):
    return ["--plan", runner.DEFAULT_PLAN, "--log", str(tmp_path / "log.csv"), "--results", str(tmp_path / "res"),
            "--fake-data", "--cpu", "--epochs", "1", *extra]


def test_runner_end_to_end_skip_and_eval(tmp_path):
    ids = "E1-AE-z2-s0,E1-VAE-z32-s0,E4-DCGAN-z32-baseline-s0"
    assert runner.main(["train", "--ids", ids, *_args(tmp_path)]) == 0
    rows = read_log(str(tmp_path / "log.csv"))
    assert {r["run_id"] for r in rows} == set(ids.split(",")) and all(r["status"] == "ok" for r in rows)
    assert all(r["device"] == "cpu" and r["torch_version"] for r in rows)
    assert runner.main(["train", "--ids", ids, *_args(tmp_path)]) == 0                      # lần hai: bỏ qua hết
    assert len(read_log(str(tmp_path / "log.csv"))) == 3
    assert runner.main(["eval", "--ids", ids, "--no-fid", *_args(tmp_path)]) == 0
    ev = [r for r in read_log(str(tmp_path / "log.csv")) if r["run_id"].endswith("-eval")]
    assert len(ev) == 3 and all(r["fid_clf"] and r["fid"] == "" for r in ev)
    exp = {r["run_id"]: r["experiment"] for r in ev}
    assert exp == {"E1-AE-z2-s0-eval": "E1", "E1-VAE-z32-s0-eval": "E3", "E4-DCGAN-z32-baseline-s0-eval": "E3"}   # chỉ z=32 và GAN baseline thuộc E3
    assert runner.main(["e2", *_args(tmp_path, "--seeds", "0")]) == 0                           # thiếu checkpoint thì chỉ cảnh báo


def test_runner_refuses_short_runs_in_official_log():
    with pytest.raises(SystemExit):
        runner.main(["train", "--ids", "E1-AE-z2-s0", "--fake-data", "--dry-run", "--log", LOG_PATH])
    with pytest.raises(SystemExit):
        runner.main(["train", "--ids", "E1-AE-z2-s0", "--epochs", "1", "--dry-run"])


def test_runner_rejects_unknown_run_id(tmp_path):
    with pytest.raises(SystemExit):
        runner.main(["train", "--ids", "E9-khong-co", "--dry-run", "--log", str(tmp_path / "l.csv")])


def test_unimplemented_experiments_are_skipped_not_run(tmp_path):
    assert runner.main(["train", "--experiment", "E7", "--dry-run", "--log", str(tmp_path / "l.csv")]) == 0
