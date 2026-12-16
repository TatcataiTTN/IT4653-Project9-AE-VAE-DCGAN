"""Gộp nhật ký của nhiều người vào `nhat_ky_thi_nghiem.csv` (vai C).

Bốn người chạy trên bốn tài khoản Kaggle nên có bốn file nhật ký. Mỗi người tải `nhat_ky_thi_nghiem.csv` của kernel mình về,
đặt vào `logs/<ten>.csv` rồi mở PR; người giữ vai C chạy:

    python -m tools.merge_logs logs/long.csv logs/tan.csv logs/tuoi.csv            # xem trước, KHÔNG ghi (mặc định)
    python -m tools.merge_logs logs/long.csv logs/tan.csv logs/tuoi.csv --write    # ghi vào nhat_ky_thi_nghiem.csv

Quy tắc (nhật ký chỉ được THÊM dòng, không sửa, không xóa; nếu một run_id có nhiều dòng thì dòng cuối là kết quả mới nhất):
  1. Dòng nhật ký đã có được giữ nguyên, đứng trước; dòng mới nối vào sau.
  2. Dòng giống hệt dòng đã có (mọi cột) bị bỏ, nên chạy lại lệnh gộp hai lần cho cùng kết quả.
  3. run_id phải nằm trong kế hoạch: `<id>` (huấn luyện), `<id>-eval` (đo), `<id>-fidn<n>` (FID theo số ảnh, E9), `<id>-epNN-eval`/`<id>-bNNN-eval` (đo theo mốc, E12/E14), hoặc `E2-interp-<AE|VAE>-z32-s<seed>`.
     Dòng huấn luyện có `epochs` khác kế hoạch (ví dụ chạy thử 1 epoch) bị TỪ CHỐI: nhật ký chính thức chỉ chứa cấu hình đúng kế hoạch.
  4. Cùng run_id đã có kết quả (ok hoặc diverged) mà dòng mới có số liệu GIỐNG (sai số tương đối <= --rtol, mặc định 1e-9) là
     "chạy lại xác nhận" (người review chạy lại trên tài khoản của mình): dòng được thêm làm bằng chứng. Nếu số liệu KHÁC thì
     KHÔNG thêm, báo "LỆCH", KHÔNG ghi gì cả và thoát với mã 2: phải có người xem (không tái lập được, hoặc mã khác nhau, hoặc ai đó sửa số).
  5. Dòng `error` đến sau một kết quả ok/diverged bị bỏ (không để lần chạy hỏng làm mất kết quả đã có).
Số liệu "giống" được so trên các cột chỉ số, status và các khóa config_json có ở cả hai dòng, bỏ các khóa thay đổi theo lần chạy
(tên kernel, thời gian, đường dẫn kết quả...); khóa chỉ có ở một bên (mã hai phiên bản ghi siêu dữ liệu khác nhau) chỉ được ghi chú. Báo cáo cuối cho biết mỗi thí nghiệm đã xong bao nhiêu lượt trên kế hoạch.
"""
import argparse
import csv
import json
import math
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.run_log import LOG_COLUMNS, LOG_PATH       # noqa: E402

PLAN_PATH = os.path.join(os.path.dirname(LOG_PATH), "ke_hoach_lan_chay.csv")
RESULT_STATUSES = ("ok", "diverged")
VALID_STATUSES = ("ok", "diverged", "error")
METRIC_COLUMNS = ["recon_mse", "bce", "kl", "active_units", "auroc", "fid", "fid_clf", "loss_g_last", "loss_d_last", "status"]
VOLATILE_CONFIG_KEYS = {"kaggle_kernel", "kaggle_version", "sec_per_epoch", "results_dir", "train_time_s"}
E2_ID = re.compile(r"^E2-interp-(AE|VAE)-z32-s\d+$")
FIDN_ID = re.compile(r"^(.+)-fidn\d+$")
CKPT_EVAL_ID = re.compile(r"^(.+)-(ep\d+|b\d+)-eval$")   # đợt 2: đo theo mốc epoch (E12) hoặc mốc giây GPU (E14)


def read_csv_strict(path: str, allow_old_header: bool = False) -> list:
    """Đọc nhật ký; tiêu đề phải đúng LOG_COLUMNS. `allow_old_header`: chấp nhận file của phiên bản mã cũ chỉ THIẾU cột
    (các cột thiếu để trống); cột lạ thì vẫn từ chối."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames or []
        if names != LOG_COLUMNS:
            if not (allow_old_header and names and set(names) <= set(LOG_COLUMNS)):
                raise ValueError(f"{path}: tiêu đề cột khác LOG_COLUMNS của src/run_log.py (khác phiên bản mã?)")
        return [{c: r.get(c) or "" for c in LOG_COLUMNS} for r in reader]


def read_plan(path: str = PLAN_PATH) -> dict:
    with open(path, newline="", encoding="utf-8") as f:
        return {r["run_id"]: r for r in csv.DictReader(f)}


def _config(row: dict) -> dict:
    try:
        c = json.loads(row.get("config_json") or "{}")
        return c if isinstance(c, dict) else {}
    except ValueError:
        return {}


def _close(a, b, rtol: float) -> bool:
    if isinstance(a, bool) or isinstance(b, bool) or not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        if isinstance(a, dict) and isinstance(b, dict):
            return a.keys() == b.keys() and all(_close(a[k], b[k], rtol) for k in a)
        if isinstance(a, list) and isinstance(b, list):
            return len(a) == len(b) and all(_close(x, y, rtol) for x, y in zip(a, b))
        return a == b
    if a == b:
        return True
    if math.isnan(a) or math.isnan(b):
        return False
    return abs(a - b) <= rtol * max(abs(a), abs(b))


def _num(s: str):
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return s


def same_result(a: dict, b: dict, rtol: float = 1e-9) -> list:
    """Trả về danh sách chỗ khác nhau giữa hai dòng (rỗng nếu cùng kết quả)."""
    diffs = []
    for col in METRIC_COLUMNS:
        if not _close(_num(a[col]), _num(b[col]), rtol):
            diffs.append(f"{col}: {a[col]!r} khác {b[col]!r}")
    ca = {k: v for k, v in _config(a).items() if k not in VOLATILE_CONFIG_KEYS}
    cb = {k: v for k, v in _config(b).items() if k not in VOLATILE_CONFIG_KEYS}
    for k in sorted(ca.keys() & cb.keys()):                 # khóa chỉ có một bên không tính là lệch (xem one_sided_keys)
        if not _close(ca[k], cb[k], rtol):
            diffs.append(f"config_json.{k}: {str(ca[k])[:40]!r} khác {str(cb[k])[:40]!r}")
    return diffs


def one_sided_keys(a: dict, b: dict) -> list:
    """Khóa config_json chỉ có ở một trong hai dòng (thường do hai phiên bản mã ghi thêm siêu dữ liệu khác nhau)."""
    ka = set(_config(a)) - VOLATILE_CONFIG_KEYS
    kb = set(_config(b)) - VOLATILE_CONFIG_KEYS
    return sorted(ka ^ kb)


def check_row(row: dict, plan: dict, allow_unknown: bool = False):
    """Trả về lý do từ chối (chuỗi) hoặc None nếu dòng hợp lệ."""
    rid = row["run_id"]
    if row["status"] not in VALID_STATUSES:
        return f"status {row['status']!r} không hợp lệ"
    if allow_unknown:
        return None
    if rid in plan:
        if row["epochs"] and int(float(row["epochs"])) != int(plan[rid]["epochs"]):
            return f"epochs={row['epochs']} khác kế hoạch ({plan[rid]['epochs']}): lượt chạy thử không được vào nhật ký chính thức"
        return None
    if rid.endswith("-eval") and rid[:-5] in plan:
        return None
    m = FIDN_ID.match(rid)
    if m and m.group(1) in plan:                     # E9: FID theo số ảnh sinh (lệnh `runner fidn`)
        return None
    m = CKPT_EVAL_ID.match(rid)
    if m and m.group(1) in plan:
        return None
    if E2_ID.match(rid):
        return None
    return "run_id không có trong kế hoạch"


def merge(existing: list, incoming: list, plan: dict, rtol: float = 1e-9, allow_unknown: bool = False):
    """Gộp một danh sách dòng mới vào danh sách đã có. Trả về (dòng sau gộp, báo cáo)."""
    merged = list(existing)
    seen_exact = {tuple(r[c] for c in LOG_COLUMNS) for r in merged}
    report = {"added": [], "reproduced": [], "notes": [], "duplicate": [], "rejected": [], "mismatch": [], "error_after_result": []}

    def latest_result(rid):
        for r in reversed(merged):
            if r["run_id"] == rid and r["status"] in RESULT_STATUSES:
                return r
        return None

    for row in incoming:
        key = tuple(row[c] for c in LOG_COLUMNS)
        if key in seen_exact:
            report["duplicate"].append(row["run_id"])
            continue
        why = check_row(row, plan, allow_unknown)
        if why:
            report["rejected"].append((row["run_id"], why))
            continue
        prev = latest_result(row["run_id"])
        if prev is not None:
            if row["status"] == "error":
                report["error_after_result"].append(row["run_id"])
                continue
            diffs = same_result(prev, row, rtol)
            if diffs:
                report["mismatch"].append((row["run_id"], diffs))
                continue
            report["reproduced"].append(row["run_id"])
            extra = one_sided_keys(prev, row)
            if extra:
                report["notes"].append((row["run_id"], f"config_json.{', '.join(extra)} chỉ có ở một bên (khác phiên bản mã?); chỉ số vẫn trùng"))
        else:
            report["added"].append(row["run_id"])
        merged.append(row)
        seen_exact.add(key)
    return merged, report


def coverage(rows: list, plan: dict) -> dict:
    """Mỗi thí nghiệm: số lượt kế hoạch đã có kết quả (dòng cuối của run_id là ok hoặc diverged)."""
    last = {}
    for r in rows:
        last[r["run_id"]] = r["status"]
    done = {rid for rid in plan if last.get(rid) in RESULT_STATUSES}
    by_exp = {}
    for rid, p in plan.items():
        d = by_exp.setdefault(p["experiment"], {"done": 0, "total": 0, "missing": []})
        d["total"] += 1
        if rid in done:
            d["done"] += 1
        else:
            d["missing"].append(rid)
    return by_exp


def kernel_evidence_missing(rows: list) -> int:
    return sum(1 for r in rows if "kaggle_kernel" not in _config(r))


def write_csv(path: str, rows: list) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Gộp nhật ký của nhiều người vào nhật ký chính thức (xem docstring đầu file).")
    ap.add_argument("files", nargs="+", help="các file nhật ký cần gộp, theo thứ tự")
    ap.add_argument("--into", default=LOG_PATH, help="nhật ký chính thức (mặc định: nhat_ky_thi_nghiem.csv)")
    ap.add_argument("--plan", default=PLAN_PATH)
    ap.add_argument("--rtol", type=float, default=1e-9, help="sai số tương đối cho phép khi so hai lượt cùng run_id")
    ap.add_argument("--write", action="store_true", help="ghi kết quả vào --into (mặc định chỉ xem trước)")
    ap.add_argument("--allow-old-header", action="store_true",
                    help="nhận file của phiên bản mã cũ chỉ thiếu cột (cột thiếu để trống); chỉ cần cho log kiểm chứng cũ")
    ap.add_argument("--allow-unknown", action="store_true", help="không kiểm run_id và epochs theo kế hoạch (chỉ dùng khi thử)")
    a = ap.parse_args(argv)

    plan = read_plan(a.plan)
    try:
        existing = read_csv_strict(a.into) if os.path.exists(a.into) and os.path.getsize(a.into) > 0 else []
        incoming = [(p, read_csv_strict(p, a.allow_old_header)) for p in a.files]
    except (ValueError, OSError) as e:
        print(f"LỖI: {e}")
        return 3
    merged, total = list(existing), Counter()
    bad = 0
    for path, rows in incoming:
        merged, rep = merge(merged, rows, plan, a.rtol, a.allow_unknown)
        print(f"{path}: thêm {len(rep['added'])}, chạy lại xác nhận {len(rep['reproduced'])}, trùng hệt bỏ {len(rep['duplicate'])}, "
              f"từ chối {len(rep['rejected'])}, LỆCH {len(rep['mismatch'])}, error sau kết quả đã có bỏ {len(rep['error_after_result'])}")
        for rid, why in rep["rejected"]:
            print(f"   TỪ CHỐI {rid}: {why}")
        for rid, note in rep["notes"]:
            print(f"   GHI CHÚ {rid}: {note}")
        for rid, diffs in rep["mismatch"]:
            print(f"   LỆCH    {rid}: " + "; ".join(diffs[:4]))
        for k, v in rep.items():
            total[k] += len(v)
        bad += len(rep["mismatch"]) + len(rep["rejected"])

    print("\nTiến độ so với kế hoạch (ke_hoach_lan_chay.csv):")
    for exp, d in sorted(coverage(merged, plan).items()):
        extra = f"   thiếu: {', '.join(d['missing'][:4])}{' ...' if len(d['missing']) > 4 else ''}" if d["missing"] else ""
        print(f"  {exp}: {d['done']}/{d['total']}{extra}")
    no_kernel = kernel_evidence_missing(merged[len(existing):])
    if no_kernel:
        print(f"\nCẢNH BÁO: {no_kernel} dòng mới không có config_json.kaggle_kernel (không có bằng chứng chạy ở đâu); "
              "kiểm tra có truyền --kernel khi chạy không.")

    if total["mismatch"]:
        print(f"\nCÓ LỆCH ({total['mismatch']} lượt): KHÔNG ghi gì, vì gộp một phần sẽ che mất vấn đề. Xử lý tay (mục 4 đầu file) rồi chạy lại.")
        return 2
    if a.write:
        write_csv(a.into, merged)
        print(f"\nĐã ghi {len(merged)} dòng vào {a.into} (trước đó {len(existing)}).")
    else:
        print(f"\nXem trước: sẽ có {len(merged)} dòng (đang có {len(existing)}). Thêm --write để ghi.")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
