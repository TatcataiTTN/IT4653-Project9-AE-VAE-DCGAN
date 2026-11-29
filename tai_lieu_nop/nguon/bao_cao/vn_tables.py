# -*- coding: utf-8 -*-
"""Định dạng số kiểu Việt Nam và ghi bảng LaTeX tự động (không sửa tay các tệp trong generated/).
  vn("444,239.1") -> "444\\,239,1"     vn("63.2%") -> "63,2\\%"     vn("[8.0, 11.0]") -> "8; 11"
  write_table("ten", ["Cột 1", "Cột 2"], [[...], ...], "lr")  ->  generated/ten.tex (chèn bằng \\adjustbox{max width=\\linewidth}{\\input{generated/ten}})
"""
import os, re

HERE = os.path.dirname(os.path.abspath(__file__))
GEN = os.path.join(HERE, "generated")

def vn(raw):
    s = str(raw)
    if "$" in s:                                   # công thức LaTeX: giữ nguyên
        return s
    if s.startswith("{'") or s.startswith('{"'):
        s = re.sub(r"[{}']", "", s)
    if s.startswith("[") and s.endswith("]"):
        return "; ".join(vn(x.strip()) for x in s[1:-1].split(","))
    s = s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")
    def conv(m):
        t = m.group(0); neg = t.startswith("-"); t = t.lstrip("-")
        if re.fullmatch(r"[1-9]\d{0,2}(,\d{3})+(\.\d+)?", t):          # 444,239.1
            ip, _, fp = t.partition("."); t = ip.replace(",", r"\,") + ("," + fp if fp.strip("0") else "")
        elif re.fullmatch(r"\d+\.\d+", t):                              # 63.2
            ip, _, fp = t.partition("."); t = ip + ("," + fp if fp.strip("0") else "")
        elif re.fullmatch(r"\d{5,}", t):                                # 494021 -> 494\,021
            t = re.sub(r"(?<=\d)(?=(\d{3})+$)", r"\\,", t)
        return ("-" if neg else "") + t
    return re.sub(r"-?\d[\d,]*(?:\.\d+)?", conv, s)

def write_table(name, head, rows, align=None):
    os.makedirs(GEN, exist_ok=True)
    align = align or "l" + "r" * (len(head) - 1)
    lines = [r"\begin{tabular}{@{}" + align + r"@{}}", r"\toprule",
             " & ".join(r"\textbf{" + vn(h) + "}" for h in head) + r" \\", r"\midrule"]
    for r in rows:
        cells = [vn(c) for c in r]
        cells[0] = "{" + cells[0] + "}"            # tránh "[" ở đầu hàng bị hiểu là tham số của \\
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(os.path.join(GEN, name + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

if __name__ == "__main__":
    for t in ["444,239.1", "-3,720.2", "63.2%", "[8.0, 11.0, 11.0]", "494021", "customer_id"]:
        print(repr(t), "->", vn(t))
