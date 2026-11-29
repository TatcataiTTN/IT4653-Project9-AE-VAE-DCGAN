#!/bin/sh
# Sinh bảng, hình, số liệu từ nhật ký (gen_assets.py) rồi biên dịch báo cáo. Cần: python3 (numpy, matplotlib), XeLaTeX, pygmentize (gói minted) trong PATH.
# Dùng: sh build.sh [đường dẫn nhật ký]   (mặc định ../nhat_ky_thi_nghiem.csv)
set -e
cd "$(dirname "$0")"
python3 gen_assets.py "$@"
for i in 1 2 3; do xelatex -shell-escape -interaction=nonstopmode main.tex >xelatex_run.log 2>&1 || true; done
grep -E "^!|Undefined|Missing character" main.log | head -20 || true
pdfinfo main.pdf | grep Pages || true
echo "Xong: main.pdf"
