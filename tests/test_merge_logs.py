"""Kiểm thử tools/merge_logs.py (chỉ dùng thư viện chuẩn, chạy được không cần GPU)."""
import csv
import os

import pytest

from src.run_log import LOG_COLUMNS, log_run
from tools import merge_logs as ml

PLAN = ml.read_plan()


def row(path, run_id="E1-AE-z2-s0", **kw):
    f = dict(run_id=run_id, experiment="E1", model="AE", dataset="MNIST", latent_dim=2, seed=0, epochs=30, batch_size=128,
             lr=1e-3, recon_mse=0.0398969, active_units=2, status="ok", train_time_s=100.0,
             config_json={"kaggle_kernel": "nguoi-a/k1", "n_params": 191011, "sec_per_epoch": 3.3})
    f.update(kw)
    return log_run(path, **f)


def test_merge_appends_keeps_existing_and_is_idempotent(tmp_path):
    main, a = str(tmp_path / "main.csv"), str(tmp_path / "a.csv")
    row(main, "E1-AE-z8-s0", latent_dim=8)
    row(a, "E1-AE-z2-s0")
    row(a, "E1-VAE-z2-s0", model="VAE", kl=6.7)
    before = ml.read_csv_strict(main)
    merged, rep = ml.merge(before, ml.read_csv_strict(a), PLAN)
    assert merged[:1] == before and len(merged) == 3
    assert [r["run_id"] for r in merged] == ["E1-AE-z8-s0", "E1-AE-z2-s0", "E1-VAE-z2-s0"]
    assert rep["added"] == ["E1-AE-z2-s0", "E1-VAE-z2-s0"]
    again, rep2 = ml.merge(merged, ml.read_csv_strict(a), PLAN)          # gộp lại cùng file: không đổi gì
    assert again == merged and len(rep2["duplicate"]) == 2 and not rep2["added"]


def test_rerun_with_same_numbers_is_reproduced_and_kept(tmp_path):
    main, b = str(tmp_path / "main.csv"), str(tmp_path / "b.csv")
    row(main)
    row(b, train_time_s=95.0, config_json={"kaggle_kernel": "nguoi-b/k9", "n_params": 191011, "sec_per_epoch": 3.1})
    merged, rep = ml.merge(ml.read_csv_strict(main), ml.read_csv_strict(b), PLAN)
    assert rep["reproduced"] == ["E1-AE-z2-s0"] and not rep["mismatch"] and len(merged) == 2


def test_rerun_with_different_numbers_is_mismatch_not_added(tmp_path):
    main, b = str(tmp_path / "main.csv"), str(tmp_path / "b.csv")
    row(main)
    row(b, recon_mse=0.0412)
    merged, rep = ml.merge(ml.read_csv_strict(main), ml.read_csv_strict(b), PLAN)
    assert len(merged) == 1 and rep["mismatch"][0][0] == "E1-AE-z2-s0" and "recon_mse" in rep["mismatch"][0][1][0]
    ok, rep2 = ml.merge(ml.read_csv_strict(main), ml.read_csv_strict(b), PLAN, rtol=0.1)    # nới sai số thì coi là cùng kết quả
    assert len(ok) == 2 and rep2["reproduced"]


def test_config_difference_counts_as_mismatch(tmp_path):
    main, b = str(tmp_path / "main.csv"), str(tmp_path / "b.csv")
    row(main)
    row(b, config_json={"kaggle_kernel": "x/y", "n_params": 999})
    _, rep = ml.merge(ml.read_csv_strict(main), ml.read_csv_strict(b), PLAN)
    assert rep["mismatch"] and "n_params" in rep["mismatch"][0][1][0]


def test_unknown_run_id_and_wrong_epochs_are_rejected(tmp_path):
    a = str(tmp_path / "a.csv")
    row(a, "E1-AE-z2-s0", epochs=1)                      # chạy thử 1 epoch
    row(a, "E9-XYZ-s0")                                  # không có trong kế hoạch
    row(a, "E1-AE-z2-s1", seed=1)                        # hợp lệ
    row(a, "E1-AE-z32-s0-eval", experiment="E3", epochs="", fid=68.4, latent_dim=32)   # eval hợp lệ (không có epochs)
    row(a, "E2-interp-VAE-z32-s0", experiment="E2", model="VAE", epochs="", latent_dim=32)
    merged, rep = ml.merge([], ml.read_csv_strict(a), PLAN)
    assert {r for r, _ in rep["rejected"]} == {"E1-AE-z2-s0", "E9-XYZ-s0"}
    assert [r["run_id"] for r in merged] == ["E1-AE-z2-s1", "E1-AE-z32-s0-eval", "E2-interp-VAE-z32-s0"]
    _, rep2 = ml.merge([], ml.read_csv_strict(a), PLAN, allow_unknown=True)
    assert not rep2["rejected"]


def test_error_row_never_overrides_a_result_but_ok_replaces_error(tmp_path):
    main, a, c = str(tmp_path / "main.csv"), str(tmp_path / "a.csv"), str(tmp_path / "c.csv")
    row(main)
    row(a, status="error", recon_mse="")
    merged, rep = ml.merge(ml.read_csv_strict(main), ml.read_csv_strict(a), PLAN)
    assert len(merged) == 1 and rep["error_after_result"] == ["E1-AE-z2-s0"]
    row(c, "E1-AE-z2-s1", seed=1, status="error", recon_mse="")
    row(c, "E1-AE-z2-s1", seed=1, status="ok")           # lượt lỗi rồi chạy lại ok trong cùng file
    merged2, rep2 = ml.merge([], ml.read_csv_strict(c), PLAN)
    assert len(merged2) == 2 and merged2[-1]["status"] == "ok"
    assert ml.coverage(merged2, PLAN)["E1"]["done"] == 1


def test_header_mismatch_is_refused(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("run_id,status\nE1-AE-z2-s0,ok\n", encoding="utf-8")
    with pytest.raises(ValueError, match="LOG_COLUMNS"):
        ml.read_csv_strict(str(bad))


def test_coverage_counts_plan_per_experiment(tmp_path):
    p = str(tmp_path / "a.csv")
    row(p)
    row(p, "E1-VAE-z2-s0", model="VAE")
    cov = ml.coverage(ml.read_csv_strict(p), PLAN)
    assert cov["E1"]["done"] == 2 and cov["E1"]["total"] == 24 and "E1-AE-z2-s0" not in cov["E1"]["missing"]
    assert cov["E4"]["done"] == 0 and cov["E4"]["total"] == 12


def test_cli_preview_does_not_write_and_write_does(tmp_path, capsys):
    main, a = str(tmp_path / "main.csv"), str(tmp_path / "a.csv")
    row(a)
    with open(main, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(LOG_COLUMNS)
    assert ml.main([a, "--into", main]) == 0
    assert len(ml.read_csv_strict(main)) == 0 and "Xem trước" in capsys.readouterr().out
    assert ml.main([a, "--into", main, "--write"]) == 0
    assert len(ml.read_csv_strict(main)) == 1 and "E1: 1/24" in capsys.readouterr().out


def test_cli_mismatch_writes_nothing_and_exits_2(tmp_path):
    main, a, b = str(tmp_path / "main.csv"), str(tmp_path / "a.csv"), str(tmp_path / "b.csv")
    row(main)
    row(a, "E1-AE-z2-s1", seed=1)
    row(b, recon_mse=0.5)
    n_before = os.path.getsize(main)
    assert ml.main([a, b, "--into", main, "--write"]) == 2
    assert os.path.getsize(main) == n_before                      # không ghi gì dù file a hợp lệ


def test_old_header_needs_flag_and_cli_error_is_friendly(tmp_path, capsys):
    old = tmp_path / "old.csv"
    cols = [c for c in LOG_COLUMNS if c != "auroc"]                # phiên bản mã cũ chưa có cột auroc
    with open(old, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerow({**{c: "" for c in cols}, "run_id": "E1-AE-z2-s0", "status": "ok", "epochs": "30"})
    main = str(tmp_path / "main.csv")
    with pytest.raises(ValueError):
        ml.read_csv_strict(str(old))
    assert ml.read_csv_strict(str(old), allow_old_header=True)[0]["auroc"] == ""
    assert ml.main([str(old), "--into", main]) == 3 and "LỖI" in capsys.readouterr().out      # không in traceback
    assert ml.main([str(old), "--into", main, "--allow-old-header"]) == 0


def test_one_sided_config_key_is_a_note_not_a_mismatch(tmp_path):
    main, b = str(tmp_path / "main.csv"), str(tmp_path / "b.csv")
    row(main)
    row(b, config_json={"kaggle_kernel": "x/y", "n_params": 191011, "arch": "mnist"})     # mã mới ghi thêm "arch"
    merged, rep = ml.merge(ml.read_csv_strict(main), ml.read_csv_strict(b), PLAN)
    assert len(merged) == 2 and rep["reproduced"] and not rep["mismatch"] and "arch" in rep["notes"][0][1]
