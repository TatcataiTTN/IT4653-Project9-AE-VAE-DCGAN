"""Kiểm thử nạp dữ liệu (chia tập cố định, không rò rỉ) và nhật ký (cột, từ chối trường lạ, bỏ qua lượt đã xong)."""
import csv

import numpy as np
import pytest
import torch

from src import data as D
from src.run_log import LOG_COLUMNS, done_run_ids, log_run, read_log


def test_split_is_fixed_and_disjoint():
    perm = np.random.RandomState(D.SPLIT_SEED).permutation(60000)
    val, train = perm[:D.N_VAL], perm[D.N_VAL:]
    assert len(val) == 5000 and len(train) == 55000 and not set(val) & set(train)
    perm2 = np.random.RandomState(D.SPLIT_SEED).permutation(60000)
    assert (perm == perm2).all()


def test_fake_dataset_shapes_and_range():
    d = D.load_dataset("MNIST", device=torch.device("cpu"), fake=True)
    assert d.x_train.shape[1:] == (1, 28, 28) and d.x_train.min() >= 0 and d.x_train.max() <= 1
    assert d.y_train.dtype == torch.long and set(d.sizes()) == {"train", "val", "test"}


def test_batches_fixed_size_and_reproducible():
    g1, g2 = D.make_generator(5, "cpu"), D.make_generator(5, "cpu")
    a = [i.tolist() for i in D.iterate_batches(1000, 128, g1, "cpu")]
    b = [i.tolist() for i in D.iterate_batches(1000, 128, g2, "cpu")]
    assert a == b and all(len(i) == 128 for i in a) and len(a) == 7


def test_log_roundtrip_and_validation(tmp_path):
    p = str(tmp_path / "log.csv")
    log_run(path=p, run_id="X-1", experiment="E1", model="AE", dataset="MNIST", latent_dim=2, seed=0, status="ok", config_json={"a": 1})
    log_run(path=p, run_id="X-2", status="diverged")
    log_run(path=p, run_id="X-3", status="error")
    rows = read_log(p)
    assert [r["run_id"] for r in rows] == ["X-1", "X-2", "X-3"] and list(rows[0]) == LOG_COLUMNS
    assert done_run_ids(p) == {"X-1", "X-2"}            # 'error' sẽ được chạy lại
    with pytest.raises(ValueError):
        log_run(path=p, run_id="X-4", cot_la=1)
    with pytest.raises(ValueError):
        log_run(path=p, run_id="")


def test_log_refuses_misaligned_header(tmp_path):
    p = tmp_path / "old.csv"
    p.write_text("run_id,foo\n")
    with pytest.raises(ValueError):
        log_run(path=str(p), run_id="X")


def test_official_log_header_matches_columns():
    from src.run_log import LOG_PATH
    with open(LOG_PATH, newline="", encoding="utf-8") as f:
        assert next(csv.reader(f)) == LOG_COLUMNS
