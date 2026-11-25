"""Kiểm thử gói kernel Kaggle: main.py sinh ra phải giải nén được và chạy runner đúng như ở máy."""
import os
import subprocess
import sys

from tools import make_kaggle_kernel as mk


def test_bundle_runs_end_to_end(tmp_path):
    out = tmp_path / "kernel"
    log = tmp_path / "thu.csv"
    cmd = f"train --ids E1-AE-z2-s0 --fake-data --epochs 1 --cpu --log {log} --results {tmp_path / 'res'} --kernel acct/slug"
    assert mk.main(["--account", "acct", "--slug", "slug", "--cmd", cmd, "--out", str(out)]) == 0
    meta = __import__("json").load(open(out / "kernel-metadata.json"))
    assert meta["id"] == "acct/slug" and meta["enable_internet"] is False and "hojjatk/mnist-dataset" in meta["dataset_sources"]
    env = {**os.environ, "BTL_KERNEL_ROOT": str(tmp_path / "root")}
    r = subprocess.run([sys.executable, str(out / "main.py")], env=env, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and "mã thoát cuối: 0" in r.stdout, r.stdout[-800:] + r.stderr[-800:]
    row = open(log, encoding="utf-8").read().splitlines()[1]
    assert "E1-AE-z2-s0" in row and "acct/slug" in row                          # tên kernel được ghi vào nhật ký làm bằng chứng
    assert (tmp_path / "res" / "E1-AE-z2-s0" / "model.pt").exists()
