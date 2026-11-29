#!/bin/sh
# Xuất mọi .drawio ở docs/so-do/ ra png/ (2x, cho slide HTML và README) và pdf/ (vector, cho LaTeX). Cần draw.io desktop (lệnh drawio).
cd "$(dirname "$0")/.."
mkdir -p png pdf
for f in *.drawio; do
  b="${f%.drawio}"
  python3 -c "import xml.etree.ElementTree as ET; ET.parse('$f')" || { echo "XML LỖI $f"; continue; }
  drawio --export --format png --scale 2 --border 0 --output "png/$b.png" "$f" >/dev/null 2>&1
  drawio --export --format pdf --crop --output "pdf/$b.pdf" "$f" >/dev/null 2>&1
  echo "$b: png $(wc -c < png/$b.png) B, pdf $(wc -c < pdf/$b.pdf) B"
done
