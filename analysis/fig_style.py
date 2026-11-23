"""结果图的共同样式（与 fig_global_maps.py 一致）：浅色底、灰色坐标轴、蓝色单色量级、蓝—灰—红发散、固定顺序的类别色。"""
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 9.5,
                     "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6, "xtick.color": "#898781", "ytick.color": "#898781",
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "text.color": "#0b0b0b", "axes.labelcolor": "#52514e",
                     "axes.titlelocation": "left", "axes.titlepad": 6, "legend.frameon": False, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0, "lines.solid_capstyle": "round",
                     "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0, "xtick.major.pad": 3, "ytick.major.pad": 3,
                     "axes.grid": True, "grid.color": "#e1e0d9", "grid.linewidth": 0.5, "axes.axisbelow": True,
                     "axes.facecolor": "#fcfcfb", "figure.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LAND, BORDER = "#ebeae5", "#a9a8a2"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq", BLUE)
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f2a19d", "#e34948", "#9e2423"])
NEUTRAL = "#b8b7b0"
REGIONS = ["North America", "Europe", "Northern Asia", "South America", "Oceania"]
REG_ZH = ["北美", "欧洲", "北亚", "南美", "大洋洲"]
REG_COL = dict(zip(REGIONS, CAT[:5]))


def ramp(n, lo=2, hi=6):
    """n 个有序类别的蓝色阶（由浅到深），不用最浅的两档以保证对比度。"""
    idx = np.linspace(lo, hi, n).round().astype(int)
    return [BLUE[i] for i in idx]


def read(name):
    return open(f"out/summary_{name}.txt", encoding="utf-8").read().splitlines()


def nums(s):
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", s)]


def end_label(ax, x, y, text, color=INK2, dx=4, dy=0, ha="left", **kw):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7.5, color=color, **kw)


def note(fig, text, y=0.005):
    if __import__("os").environ.get("FIG_NOTES", "1") == "0":      # 论文版：说明写进图注
        return
    fig.text(0.5, y, text, ha="center", va="bottom", fontsize=7.2, color=INK2, wrap=True)


def save(fig, name):
    d = __import__("os").environ.get("FIG_DIR")
    if d:
        # 论文版：图按整版宽（约 6.5 英寸）插入，约缩小一半，字号与标记放大后再重新排版
        from matplotlib.text import Text
        from matplotlib.lines import Line2D
        from matplotlib.collections import PathCollection
        fs = float(__import__("os").environ.get("FIG_FS", "1.5"))
        fig.canvas.draw()
        for t in fig.findobj(Text):
            t.set_fontsize(t.get_fontsize() * fs)
        for ax in fig.axes:
            ax.tick_params(labelsize=plt.rcParams["xtick.labelsize"] * fs)
            for ln in ax.get_lines():
                ln.set_markersize(ln.get_markersize() * 1.25)
            for c in ax.collections:
                if isinstance(c, PathCollection) and len(c.get_sizes()):
                    c.set_sizes(c.get_sizes() * 1.5)
        fig.tight_layout()
        fig.savefig(f"{d}/{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
        plt.close(fig)
        print("saved", f"{d}/{name}.png", flush=True)
        return
    fig.savefig(f"out/fig/{name}.png", dpi=220)
    plt.close(fig)
    print("saved", f"out/fig/{name}.png", flush=True)

plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Segoe UI", "mathtext.it": "Segoe UI:italic",
                     "mathtext.bf": "Segoe UI:bold", "mathtext.sf": "Segoe UI", "mathtext.fallback": "cm"})
AR = r"$\alpha^{\mathrm{risk}}/\alpha$"
MEFF = r"$M_{\mathrm{eff}}$"
ETA = r"$\eta_{\max}$"
PHIS = r"$\Phi^{*}$"
FLOOR = r"$1/\bar{\rho}(D)$"
RA_ = r"$\rho_a$"
RC_ = r"$\rho_\sigma$"
RH_ = r"$\rho_H$"
DPHI = r"$\partial\Phi^{*}/\partial u$"
