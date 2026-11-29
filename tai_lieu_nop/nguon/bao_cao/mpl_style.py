# -*- coding: utf-8 -*-
"""Đồ thị cho BÁO CÁO: vẽ đúng khổ in rồi chèn bằng width=\\linewidth, không co giãn thêm (lỗi cũ: vẽ khổ lớn rồi thu nhỏ làm chữ còn 2,7-6,3 pt).
Khổ: toàn trang 6,3 inch (16 cm); nửa trang 3,1 inch. Chữ 8-9 pt gần cỡ thân bài. pdf.fonttype 42 để chữ tiếng Việt trong PDF chép được.
Chú giải đặt DƯỚI hình (fig.legend ... loc="lower center"), không đè dữ liệu. Giá trị 0 trên trục log: đặt sàn và ghi trong chú thích.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures", "demo")
RED, NAVY, GREEN, ORANGE, GRAY = "#ce1628", "#003366", "#2e8b57", "#e08a00", "#7a8499"
W_FULL, W_HALF = 6.3, 3.1

def apply_print_style():
    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8,
                         "ytick.labelsize": 8, "legend.fontsize": 8, "lines.linewidth": 1.2, "axes.grid": True, "grid.alpha": .3,
                         "figure.dpi": 150, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})

def comma(axis):
    """Dấu phẩy thập phân kiểu Việt cho trục tuyến tính: comma(ax.yaxis)."""
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))

def log_axis(axis, numticks=6):
    """Trục log có ít nhất 4 nhãn."""
    axis.set_major_locator(LogLocator(base=10, numticks=numticks))

def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout(pad=.4)
    fig.savefig(os.path.join(FIG, name + ".pdf"))        # KHÔNG dùng bbox_inches="tight": làm đổi khổ
    plt.close(fig)
