"""Kiểm thử tools/make_tables.py: bảng phải khớp số tính độc lập từ nhật ký, không gõ tay."""
import csv
import os
import statistics

import pytest

from src.run_log import LOG_COLUMNS, log_run
from tools import make_tables as mt
from tools.merge_logs import read_csv_strict, read_plan

PLAN = read_plan()
Z = {2: 0.040, 8: 0.0145, 32: 0.0031, 128: 0.00097}


def build_log(path, with_eval=True, seeds=(0, 1, 2)):
    """Nhật ký giả có cấu trúc đúng như runner ghi: E1 (AE/VAE × 4 z × seeds), E4 (4 biến thể × seeds), dòng -eval, E2."""
    kw = dict(dataset="MNIST", batch_size=128, epochs=30, lr=1e-3)
    for m in ("AE", "VAE"):
        for z, base in Z.items():
            for s in seeds:
                mse = base * (1 + 0.05 * s) * (1.5 if m == "VAE" else 1)
                log_run(path, run_id=f"E1-{m}-z{z}-s{s}", experiment="E1", model=m, latent_dim=z, seed=s, recon_mse=mse, bce=100 + s,
                        kl=(5 + s) if m == "VAE" else "", active_units=min(z, 30 + s), status="ok", config_json={"kaggle_kernel": "a/k"}, **kw)
                if with_eval and z == 32:
                    log_run(path, run_id=f"E1-{m}-z32-s{s}-eval", experiment="E3", model=m, latent_dim=32, seed=s, dataset="MNIST",
                            fid=40 + 10 * s + (30 if m == "AE" else 0), fid_clf=100 + s, status="ok",
                            config_json={"source_run": f"E1-{m}-z32-s{s}", "n_classes": 10, "entropy_bits": 3.2, "hist": [1000] * 10})
    for v in mt.VARIANT_ORDER:
        for s in seeds:
            rid = f"E4-DCGAN-z32-{v}-s{s}"
            diverged = v == "no_bn" and s == 2
            log_run(path, run_id=rid, experiment="E4", model="DCGAN", latent_dim=32, seed=s, loss_d_last=0.8 + s / 10, loss_g_last=1.6,
                    status="diverged" if diverged else "ok", config_json={"variant": v, "kaggle_kernel": "b/k"}, **{**kw, "lr": 2e-4})
            if with_eval and not diverged:
                log_run(path, run_id=rid + "-eval", experiment="E3" if v == "baseline" else "E4", model="DCGAN", latent_dim=32, seed=s,
                        dataset="MNIST", fid=13 + s + (13 if v == "no_bn" else 0), fid_clf=33.0, status="ok",
                        config_json={"source_run": rid, "variant": v, "n_classes": 10 - (s == 1 and v == "no_bn"), "entropy_bits": 3.3,
                                     "hist": [900 + 20 * i for i in range(10)]})
    for m, mc in (("AE", 0.958), ("VAE", 0.951)):
        for s in seeds:
            log_run(path, run_id=f"E2-interp-{m}-z32-s{s}", experiment="E2", model=m, latent_dim=32, seed=s, dataset="MNIST", status="ok",
                    config_json={"mean_conf": mc, "min_conf": 0.7, "step_cv": 0.2 + s / 100})


def test_mean_std_and_format():
    ms = mt.mean_std([1.0, 2.0, 4.0])
    assert ms["n"] == 3 and ms["mean"] == pytest.approx(7 / 3) and ms["std"] == pytest.approx(statistics.stdev([1, 2, 4]))
    assert mt.mean_std([]) is None and mt.mean_std([None, 5.0])["std"] is None
    assert mt.fmt(None) == "—" and mt.fmt({"n": 1, "mean": 5.0, "std": None}) == "5.00 (n=1)"
    assert mt.fmt({"n": 3, "mean": 0.00317, "std": 0.00004}) == "0.00317 ± 0.00004"
    assert mt.fmt({"n": 3, "mean": 68.44, "std": 0.31}) == "68.4 ± 0.3"


def test_tables_match_independent_computation(tmp_path):
    p = str(tmp_path / "log.csv")
    build_log(p)
    rows = read_csv_strict(p)
    recs, e2 = mt.build_records(rows)
    tables = {t["name"]: t for t in mt.make_tables(recs, e2)}
    # E1: recon_mse của AE z=2 tính độc lập từ các dòng CSV
    ref = [float(r["recon_mse"]) for r in rows if r["run_id"].startswith("E1-AE-z2-s")]
    raw = [x for x in tables["E1_tai_tao"]["raw"] if x["model"] == "AE" and x["latent_dim"] == 2][0]
    assert raw["recon_mse_mean"] == pytest.approx(statistics.fmean(ref)) and raw["recon_mse_std"] == pytest.approx(statistics.stdev(ref))
    assert raw["n_seed"] == 3 and raw["n_ok"] == 3
    # E3: AE, VAE (E1 z=32) và DCGAN baseline (E4); các biến thể khác của E4 KHÔNG lẫn vào
    e3 = {x["model"]: x for x in tables["E3_fid"]["raw"]}
    assert set(e3) == {"AE", "VAE", "DCGAN"}
    assert e3["DCGAN"]["fid_mean"] == pytest.approx(statistics.fmean([13, 14, 15]))
    assert e3["AE"]["fid_mean"] == pytest.approx(statistics.fmean([70, 80, 90]))
    # E4: lượt hỏng được đếm, không bị loại lặng lẽ; FID chỉ tính trên các lượt đo được
    e4 = {x["variant"]: x for x in tables["E4_gan"]["raw"]}
    assert e4["no_bn"]["n_chay"] == 3 and e4["no_bn"]["n_ok"] == 2
    assert e4["no_bn"]["fid_mean"] == pytest.approx(statistics.fmean([26, 27]))
    assert e4["no_bn"]["n_classes_min"] == 9
    assert e4["baseline"]["n_ok"] == 3
    # E2 và thứ tự dòng
    e2t = {x["model"]: x for x in tables["E2_noi_suy"]["raw"]}
    assert e2t["AE"]["mean_conf_mean"] == pytest.approx(0.958)
    assert [r[0] for r in tables["E4_gan"]["rows"]] == mt.VARIANT_ORDER
    assert [r[0] for r in tables["E1_tai_tao"]["rows"]][:2] == ["AE", "AE"]


def test_last_row_wins_and_single_seed_is_flagged(tmp_path):
    p = str(tmp_path / "log.csv")
    kw = dict(experiment="E1", model="AE", dataset="MNIST", latent_dim=2, seed=0, epochs=30, batch_size=128, lr=1e-3)
    log_run(p, run_id="E1-AE-z2-s0", status="error", notes="lỗi", **kw)
    log_run(p, run_id="E1-AE-z2-s0", status="ok", recon_mse=0.04, **kw)          # chạy lại thành công: dòng cuối thắng
    recs, _ = mt.build_records(read_csv_strict(p))
    t = mt.make_tables(recs, [])[0]
    assert t["raw"][0]["n_ok"] == 1 and t["raw"][0]["recon_mse_mean"] == 0.04 and t["raw"][0]["recon_mse_std"] is None
    assert "(n=1)" in t["rows"][0][-4] and t["short"]


def test_write_all_outputs_banner_and_is_deterministic(tmp_path):
    p = str(tmp_path / "log.csv")
    build_log(p)
    out1, out2 = str(tmp_path / "o1"), str(tmp_path / "o2")
    r1 = mt.write_all(read_csv_strict(p), out1, PLAN, str(tmp_path / "results"), source="log.csv")
    mt.write_all(read_csv_strict(p), out2, PLAN, str(tmp_path / "results"), source="log.csv")
    md = open(os.path.join(out1, "tong_hop.md"), encoding="utf-8").read()
    assert md == open(os.path.join(out2, "tong_hop.md"), encoding="utf-8").read()          # chạy lại ra đúng bảng
    assert "BẢN NHÁP" in md and "E1 24/24" in md and "E4 12/12" in md and "E5 0/9" in md      # tiến độ so với kế hoạch
    assert "| Mô hình | z | n seed | đạt |" in md
    for name in ("E1_tai_tao", "E3_fid", "E4_gan", "E2_noi_suy"):
        assert os.path.getsize(os.path.join(out1, name + ".csv")) > 0
    assert {os.path.basename(f) for f in r1["figures"]} >= {"E1_tai_tao_theo_z.png", "E3_fid.png", "E4_fid_bien_the.png", "E4_phan_bo_nhan.png"}
    assert all(os.path.getsize(f) > 1000 for f in r1["figures"])


def test_loss_figure_reads_losses_csv_when_present(tmp_path):
    p = str(tmp_path / "log.csv")
    build_log(p)
    res = tmp_path / "results"
    for v in mt.VARIANT_ORDER:
        d = res / f"E4-DCGAN-z32-{v}-s0"
        d.mkdir(parents=True)
        with open(d / "losses.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "loss_d", "loss_g"])
            for i in range(300):
                w.writerow([i, 1.0 + 0.001 * i, 1.5])
    r = mt.write_all(read_csv_strict(p), str(tmp_path / "o"), PLAN, str(res), source="log.csv")
    assert "E4_duong_loss.png" in {os.path.basename(f) for f in r["figures"]}


def test_empty_log_and_cli(tmp_path, capsys):
    p = str(tmp_path / "log.csv")
    with open(p, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(LOG_COLUMNS)
    out = str(tmp_path / "o")
    assert mt.main(["--log", p, "--out", out, "--results", str(tmp_path)]) == 0
    assert "NHẬT KÝ RỖNG" in open(os.path.join(out, "tong_hop.md"), encoding="utf-8").read()
    assert mt.main(["--log", str(tmp_path / "khong_co.csv"), "--out", out]) == 3 and "LỖI" in capsys.readouterr().out


def test_e6_e7_e8_single_seed_not_flagged_and_e7_summary(tmp_path):
    p = str(tmp_path / "log.csv")
    for d in range(10):
        log_run(p, run_id=f"E7-AE-z32-heldout_{d}-s0", experiment="E7", model="AE", dataset="MNIST", latent_dim=32, seed=0, epochs=30,
                auroc=0.5 + d / 20, status="ok", config_json={"variant": f"heldout_{d}"})
    log_run(p, run_id="E8-CGAN-z32-s0", experiment="E8", model="CGAN", dataset="MNIST", latent_dim=32, seed=0, epochs=30, status="ok",
            config_json={"variant": ""})
    log_run(p, run_id="E8-CGAN-z32-s0-eval", experiment="E8", model="CGAN", dataset="MNIST", latent_dim=32, seed=0, fid=6.4, fid_clf=6.1,
            status="ok", config_json={"source_run": "E8-CGAN-z32-s0", "cond_acc": 0.9925})
    recs, e2 = mt.build_records(read_csv_strict(p))
    tabs = {t["name"]: t for t in mt.make_tables(recs, e2)}
    assert not tabs["E7_bat_thuong"]["short"] and not tabs["E8_dieu_kien"]["short"]
    assert tabs["E7_bat_thuong"]["rows"][-1][0] == "trung bình các chữ số"
    assert tabs["E7_bat_thuong"]["raw"][-1]["auroc_mean"] == pytest.approx(statistics.fmean([0.5 + d / 20 for d in range(10)]))
    assert tabs["E8_dieu_kien"]["raw"][0]["cond_acc_mean"] == pytest.approx(0.9925)


def test_source_line_has_no_absolute_path(tmp_path):
    p = str(tmp_path / "log.csv")
    build_log(p, with_eval=False, seeds=(0,))
    out = str(tmp_path / "o")
    assert mt.main(["--log", p, "--out", out, "--results", str(tmp_path)]) == 0
    md = open(os.path.join(out, "tong_hop.md"), encoding="utf-8").read()
    assert "Nguồn: `log.csv`" in md and str(tmp_path) not in md
