"""Đóng gói repo thành một kernel Kaggle (vai C).

Kernel dạng script của Kaggle chỉ đẩy lên MỘT file, nên script này nén `src/` + `ke_hoach_lan_chay.csv` + nhật ký rỗng
(chỉ có tiêu đề) thành zip, mã hóa base64 và nhúng vào `main.py`. Khi chạy, `main.py` giải nén vào /kaggle/working/repo rồi
gọi `python -m src.runner <lệnh>` đúng như chạy ở máy; kết quả (results/, nhật ký) nằm trong /kaggle/working/repo và được
Kaggle giữ làm output.

Ví dụ (từ gốc repo):
    python3 tools/make_kaggle_kernel.py --account <tài_khoản_kaggle> --slug btl-e1-vae \\
        --cmd "train --experiment E1 --model VAE --seeds 0,1,2 --kernel <tài_khoản_kaggle>/btl-e1-vae" \\
        --out kaggle_kernels/btl-e1-vae
    kaggle kernels push -p kaggle_kernels/btl-e1-vae        # hoặc kk.sh <tài khoản> kernels push -p ...

Có thể truyền nhiều `--cmd`: chạy nối tiếp trong cùng kernel (ví dụ huấn luyện rồi đánh giá).
Nhớ truyền `--kernel <tài_khoản>/<slug>` trong lệnh runner: tên này được ghi vào nhật ký làm bằng chứng AI chạy lượt nào.
Mặc định: GPU bật, internet tắt, riêng tư; dữ liệu MNIST công khai `hojjatk/mnist-dataset`; thêm `--dataset-source` cho
dataset trọng số Inception (cần cho FID).
"""
import argparse
import base64
import io
import json
import os
import subprocess
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MAIN_TEMPLATE = '''# Sinh tự động bởi tools/make_kaggle_kernel.py. KHÔNG sửa tay: sửa mã trong src/ rồi đóng gói lại.
import base64, io, os, shlex, subprocess, sys, zipfile
ROOT = os.environ.get("BTL_KERNEL_ROOT", "/kaggle/working/repo")      # biến môi trường chỉ để kiểm thử gói ngay trên máy
os.makedirs(ROOT, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode("%(zip_b64)s"))).extractall(ROOT)
os.environ["BTL_GIT_COMMIT"] = %(commit)r
os.environ["BTL_KERNEL"] = %(kernel)r
code = 0
for cmd in %(cmds)r:
    print("$ python -m src.runner " + cmd, flush=True)
    code = subprocess.run([sys.executable, "-u", "-m", "src.runner"] + shlex.split(cmd), cwd=ROOT).returncode
    print("-> mã thoát", code, flush=True)
    if code != 0:
        break
print("== TOÀN BỘ CÁC LỆNH ĐÃ CHẠY XONG, mã thoát cuối:", code, flush=True)
'''


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, cwd=ROOT).stdout.strip()
    except Exception:
        return ""


def build_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for base, dirs, files in os.walk(os.path.join(ROOT, "src")):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for f in files:
                if f.endswith(".py"):
                    p = os.path.join(base, f)
                    z.write(p, os.path.relpath(p, ROOT))
        z.write(os.path.join(ROOT, "ke_hoach_lan_chay.csv"), "ke_hoach_lan_chay.csv")
        z.write(os.path.join(ROOT, "nhat_ky_thi_nghiem.csv"), "nhat_ky_thi_nghiem.csv")     # chỉ có dòng tiêu đề
    return buf.getvalue()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--account", required=True, help="tài khoản Kaggle sẽ đẩy kernel")
    ap.add_argument("--slug", required=True, help="tên kernel, ví dụ btl-e1-vae")
    ap.add_argument("--cmd", action="append", required=True, help="lệnh cho `python -m src.runner` (có thể lặp lại)")
    ap.add_argument("--out", required=True, help="thư mục xuất kernel (chứa main.py và kernel-metadata.json)")
    ap.add_argument("--dataset-source", action="append", default=[], help="dataset gắn thêm, dạng chủ/tên (ví dụ chủ/btl-eval-weights)")
    ap.add_argument("--no-gpu", action="store_true")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    kernel = f"{a.account}/{a.slug}"
    main_py = MAIN_TEMPLATE % {"zip_b64": base64.b64encode(build_zip()).decode(), "commit": git_commit(), "kernel": kernel, "cmds": a.cmd}
    open(os.path.join(a.out, "main.py"), "w", encoding="utf-8").write(main_py)
    json.dump({"id": kernel, "title": a.slug, "code_file": "main.py", "language": "python", "kernel_type": "script",
               "is_private": True, "enable_gpu": not a.no_gpu, "enable_internet": False,
               "dataset_sources": ["hojjatk/mnist-dataset"] + a.dataset_source, "competition_sources": [], "kernel_sources": [],
               "model_sources": []}, open(os.path.join(a.out, "kernel-metadata.json"), "w"), indent=2)
    print(f"Đã sinh {a.out}/main.py ({len(main_py) // 1024} KB) cho kernel {kernel}")
    print(f"Đẩy lên:  kaggle kernels push -p {a.out}   (hoặc KAGGLE_RUN_KIT/kk.sh {a.account} kernels push -p {a.out})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
