#!/bin/sh
# Dựng một bộ slide tự học: sh make.sh <thư mục>   (ví dụ: sh make.sh long). Cần XeLaTeX và bibtex.
set -e
export TEXINPUTS="$(cd "$(dirname "$0")" && pwd)/chung//:"
export BIBINPUTS="$(cd "$(dirname "$0")" && pwd)/chung//:"
cd "$(dirname "$0")/$1"
f=$(ls *.tex | head -1); b=${f%.tex}
[ -f fig.py ] && "${PYTHON:-python3}" fig.py
xelatex -interaction=nonstopmode "$f" >/dev/null 2>&1 || true
bibtex "$b" >/dev/null 2>&1 || true
xelatex -interaction=nonstopmode "$f" >/dev/null 2>&1 || true
xelatex -interaction=nonstopmode "$f" >/dev/null 2>&1 || true
grep -E "^!|Citation .* undefined|Reference .* undefined" "$b.log" | head -20 || true
pdfinfo "$b.pdf" | grep Pages
