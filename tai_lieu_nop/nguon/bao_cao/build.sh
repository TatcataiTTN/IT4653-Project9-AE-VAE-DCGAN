#!/bin/sh
# Sinh bảng, hình, số liệu từ nhật ký (gen_assets.py) rồi biên dịch báo cáo. Cần: python3 (numpy, matplotlib), XeLaTeX, pygmentize (gói minted) trong PATH.
# Dùng: sh build.sh [đường dẫn nhật ký]   (mặc định ../nhat_ky_thi_nghiem.csv)
set -e
cd "$(dirname "$0")"
python3 gen_assets.py "$@"
python3 ../hinh_ket_qua/ve_hinh.py >/dev/null   # hình và số của Phụ lục E (đặt BTL_DATA_DIR để vẽ lại hình dữ liệu thật)
for i in 1 2 3; do xelatex -shell-escape -interaction=nonstopmode main.tex >xelatex_run.log 2>&1 || true; done
grep -E "^!|Undefined|Missing character" main.log | head -20 || true
pdfinfo main.pdf | grep Pages || true
echo "Xong: main.pdf"
