#!/bin/sh
# Sinh bảng, hình, số liệu từ nhật ký (gen_assets.py) rồi biên dịch báo cáo. Cần: python3 (numpy, matplotlib), XeLaTeX, pygmentize (gói minted) trong PATH.
# Dùng: sh build.sh [đường dẫn nhật ký]   (mặc định ../nhat_ky_thi_nghiem.csv)
set -e
cd "$(dirname "$0")"
python3 gen_assets.py "$@"
python3 ../hinh_ket_qua/ve_hinh.py >/dev/null   # hình và số của Phụ lục E (đặt BTL_DATA_DIR để vẽ lại hình dữ liệu thật)
python3 ../../../tools/ve_hinh_dot2.py >/dev/null   # hình và bảng đợt 2 (E10–E15) vào results/dot2/
python3 gen_dot2.py                            # số \num{d2....} và bảng E10–E15 cho mục 3.3
python3 ../../../tools/ve_hinh_dot3.py >/dev/null   # hình và bảng đợt 3 (E16–E18, E9) vào results/dot3/
python3 gen_dot3.py                            # số \num{d3....} và bảng E16–E18, E9 cho mục 3.4
for i in 1 2 3; do xelatex -shell-escape -interaction=nonstopmode main.tex >xelatex_run.log 2>&1 || true; done
grep -E "^!|Undefined|Missing character" main.log | head -20 || true
pdfinfo main.pdf | grep Pages || true
echo "Xong: main.pdf"
