"""Kiểm thử khảo sát siêu tham số E9: đọc biến thể, bộ tối ưu, lịch tốc độ học, bộ chạy và lệnh fidn (CPU, dữ liệu giả)."""
import json
import math

import pytest
import torch

from src import runner
from src.hparams import make_optimizer, parse_variant, set_epoch_lr
from src.run_log import read_log
from tools import merge_logs as ml


def test_parse_variant():
    assert parse_variant("") == {} and parse_variant("baseline") == {}
    assert parse_variant("lrg_1e-4+lrd_4e-4") == {"lrg": 1e-4, "lrd": 4e-4}
    assert parse_variant("opt_sgd+lr_1e-2") == {"opt": "sgd", "lr": 1e-2}
    assert parse_variant("bs_64") == {"bs": 64} and parse_variant("beta_0.5") == {"beta": 0.5}
    assert parse_variant("heldout_3") == {"heldout": 3} and parse_variant("ep_60") == {"ep": 60}
    for bad in ("momentum_0.9", "opt_lbfgs", "sched_step", "lr"):
        with pytest.raises(ValueError):
            parse_variant(bad)


def _one_step(make):
    torch.manual_seed(0)
    m = torch.nn.Linear(4, 3)
    opt = make(m.parameters())
    x = torch.randn(8, 4)
    loss = m(x).pow(2).mean()
    loss.backward()
    opt.step()
    return [p.detach().clone() for p in m.parameters()]


def test_default_adam_is_identical_to_old_code():
    """Cấu hình gốc phải cho đúng số như mã cũ (torch.optim.Adam mặc định), để lượt E1/E4 đã chạy vẫn tái lập."""
    a = _one_step(lambda p: torch.optim.Adam(p, lr=1e-3))
    b = _one_step(lambda p: make_optimizer(p, "adam", 1e-3))
    assert all(torch.equal(x, y) for x, y in zip(a, b))
    c = _one_step(lambda p: torch.optim.Adam(p, 2e-4, betas=(0.5, 0.999)))
    d = _one_step(lambda p: make_optimizer(p, "adam", 2e-4, 0.5))
    assert all(torch.equal(x, y) for x, y in zip(c, d))


def test_other_optimizers_and_schedule():
    m = torch.nn.Linear(2, 2)
    assert isinstance(make_optimizer(m.parameters(), "adamw", 1e-3), torch.optim.AdamW)
    sgd = make_optimizer(m.parameters(), "sgd", 1e-2)
    assert isinstance(sgd, torch.optim.SGD) and sgd.param_groups[0]["momentum"] == 0.9
    assert isinstance(make_optimizer(m.parameters(), "rmsprop", 1e-3), torch.optim.RMSprop)
    assert set_epoch_lr(sgd, 1.0, 1, 10) == 1.0                       # không lịch: giữ nguyên
    assert set_epoch_lr(sgd, 1.0, 1, 10, "cos") == pytest.approx(1.0)
    assert set_epoch_lr(sgd, 1.0, 6, 10, "cos") == pytest.approx(0.5)
    assert set_epoch_lr(sgd, 1.0, 10, 10, "cos") == pytest.approx(0.5 * (1 + math.cos(math.pi * 0.9)))
    assert sgd.param_groups[0]["lr"] == pytest.approx(0.5 * (1 + math.cos(math.pi * 0.9)))


def _args(tmp_path):
    return ["--plan", runner.DEFAULT_PLAN, "--log", str(tmp_path / "l.csv"), "--results", str(tmp_path / "r"), "--fake-data", "--cpu", "--epochs", "1"]


def test_plan_e9_rows_are_parseable():
    plan = ml.read_plan()
    e9 = [r for r in plan.values() if r["experiment"] == "E9"]
    assert len(e9) == 104
    for r in e9:
        hp = parse_variant(r["variant"])
        assert hp.get("ep", int(r["epochs"])) == int(r["epochs"]) and hp.get("z", int(r["latent_dim"])) == int(r["latent_dim"])


def test_runner_e9_train_eval_and_fidn(tmp_path):
    ids = "E9-VAE-z32-opt_sgd+lr_1e-2-s0,E9-VAE-z32-beta_4-s0,E9-DCGAN-z32-lrg_1e-4+lrd_4e-4-s0,E9-AE-z8-heldout_3-s0,E9-VAE-z32-ep_60-s0"
    assert runner.main(["train", "--ids", ids, *_args(tmp_path)]) == 0
    rows = {r["run_id"]: r for r in read_log(str(tmp_path / "l.csv"))}
    assert all(rows[i]["status"] == "ok" for i in ids.split(","))
    sgd = json.loads(rows["E9-VAE-z32-opt_sgd+lr_1e-2-s0"]["config_json"])
    assert sgd["optimizer"] == "sgd" and float(rows["E9-VAE-z32-opt_sgd+lr_1e-2-s0"]["lr"]) == 1e-2 and sgd["val_neg_elbo"] > 0
    assert json.loads(rows["E9-VAE-z32-beta_4-s0"]["config_json"])["beta"] == 4.0
    gan = json.loads(rows["E9-DCGAN-z32-lrg_1e-4+lrd_4e-4-s0"]["config_json"])
    assert gan["lr_d"] == 4e-4 and gan["lr_g"] == 1e-4 and float(rows["E9-DCGAN-z32-lrg_1e-4+lrd_4e-4-s0"]["lr"]) == 1e-4
    assert rows["E9-AE-z8-heldout_3-s0"]["auroc"] != ""
    # đo: E9 có thêm FD trên tập kiểm định để chọn cấu hình
    assert runner.main(["eval", "--ids", "E9-VAE-z32-beta_4-s0,E9-DCGAN-z32-lrg_1e-4+lrd_4e-4-s0", "--no-fid", *_args(tmp_path)]) == 0
    rows = {r["run_id"]: r for r in read_log(str(tmp_path / "l.csv"))}
    ev = json.loads(rows["E9-VAE-z32-beta_4-s0-eval"]["config_json"])
    assert ev["fid_clf_val"] is not None and rows["E9-VAE-z32-beta_4-s0-eval"]["fid_clf"] != ""
    # fidn: FD theo số ảnh sinh
    assert runner.main(["fidn", "--ids", "E9-VAE-z32-beta_4-s0", "--sizes", "100,200", "--no-fid", *_args(tmp_path)]) == 0
    rows = {r["run_id"]: r for r in read_log(str(tmp_path / "l.csv"))}
    assert rows["E9-VAE-z32-beta_4-s0-fidn100"]["experiment"] == "E9" and rows["E9-VAE-z32-beta_4-s0-fidn200"]["fid_clf"] != ""


def test_merge_accepts_fidn_ids_only_for_planned_runs():
    plan = ml.read_plan()
    ok = {"run_id": "E1-VAE-z32-s0-fidn5000", "status": "ok", "epochs": ""}
    bad = {"run_id": "E1-VAE-z999-s0-fidn5000", "status": "ok", "epochs": ""}
    assert ml.check_row(ok, plan) is None and ml.check_row(bad, plan)


def test_make_tables_builds_e9_tables(tmp_path):
    from src.run_log import log_run
    from tools import make_tables as mt
    p = str(tmp_path / "log.csv")
    kw = dict(dataset="MNIST", batch_size=128, epochs=30, lr=1e-3)
    for s in (0, 1, 2):
        log_run(p, run_id=f"E1-VAE-z32-s{s}", experiment="E1", model="VAE", latent_dim=32, seed=s, recon_mse=0.006, status="ok",
                config_json={"val_mse": 0.0061, "val_neg_elbo": 100.0 + s}, **kw)
        log_run(p, run_id=f"E9-VAE-z32-beta_4-s{s}", experiment="E9", model="VAE", latent_dim=32, seed=s, recon_mse=0.009, status="ok",
                config_json={"variant": "beta_4", "val_mse": 0.0090, "val_neg_elbo": 110.0 + s}, **kw)
    log_run(p, run_id="E1-VAE-z32-s0-fidn1000", experiment="E9", model="VAE", latent_dim=32, seed=0, fid_clf=150.0, status="ok", dataset="MNIST")
    tabs = {t["name"]: t for t in mt.make_tables(*mt.build_records(read_log(p)))}
    raw = {r["variant"]: r for r in tabs["E9_VAE"]["raw"]}
    assert raw["beta_4"]["val_neg_elbo_mean"] == pytest.approx(111.0)
    assert any(k.startswith("(gốc)") for k in raw)
    res = mt.write_all(read_log(p), str(tmp_path / "o"), ml.read_plan(), str(tmp_path), source="log.csv")
    assert "E9_fid_theo_n" in {t["name"] for t in res["tables"]}


def test_nguoi_filter_selects_each_persons_rows():
    import argparse
    plan = list(ml.read_plan().values())
    def pick(n):
        a = argparse.Namespace(ids=None, experiment="E9", model=None, variant=None, z=None, seeds=None, nguoi=n)
        return runner.select_rows(plan, a)
    counts = {n: len(pick(n)) for n in ("Long", "Tân", "Nghĩa", "Tươi")}
    assert counts == {"Long": 42, "Tân": 27, "Nghĩa": 15, "Tươi": 20} and sum(counts.values()) == 104


def test_eval_skips_diverged_runs(tmp_path):
    """Lượt phân kỳ không có mô hình dùng được: eval và fidn bỏ qua, không ghi dòng error."""
    from src.run_log import log_run
    log = str(tmp_path / "l.csv")
    log_run(log, run_id="E9-VAE-z32-opt_sgd+lr_1e-2-s0", experiment="E9", model="VAE", dataset="MNIST", latent_dim=32, seed=0,
            epochs=30, status="diverged")
    a = ["--plan", runner.DEFAULT_PLAN, "--log", log, "--results", str(tmp_path / "r"), "--fake-data", "--cpu"]
    assert runner.main(["eval", "--ids", "E9-VAE-z32-opt_sgd+lr_1e-2-s0", "--no-fid", *a]) == 0
    assert runner.main(["fidn", "--ids", "E9-VAE-z32-opt_sgd+lr_1e-2-s0", "--sizes", "100", "--no-fid", *a]) == 0
    assert [r["run_id"] for r in read_log(log)] == ["E9-VAE-z32-opt_sgd+lr_1e-2-s0"]
