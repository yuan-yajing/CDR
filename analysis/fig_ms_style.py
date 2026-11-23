"""Shared style for the manuscript figures (Nature-family figure guidelines).

- Arial 5-7 pt text, 8 pt bold lowercase panel labels outside the axes; no titles inside the figure files.
- Widths: 89 mm (single column), 120 mm (1.5 column), 183 mm (double column); height <= 247 mm.
- Colour maps with monotonic lightness, so that they read in black-and-white print:
  SEQ (single-hue, light to dark), SEQ2 (second hue), DIV_BW (dark blue -> grey -> pale amber; the sign is
  read from the lightness against the labelled colour bar).
- Categorical series are told apart by line style and marker as well as colour.
- save(): vector PDF plus PNG at 1200 dpi (line art) or 600 dpi (figures containing maps/raster images).
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
W1, W15, W2 = 89 * MM, 120 * MM, 183 * MM
FIGDIR = os.environ.get("MS_FIG_DIR", "out/fig_ms")

INK, INK2, MUTED, GRID, AXIS = "#111111", "#444444", "#777777", "#e3e3e3", "#9a9a9a"
LAND, BORDER = "#eeeeee", "#9a9a9a"
# fixed-order categorical palette (colour-blind tested in earlier figures), each with its own dash and marker
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#6250d6", "#008300", "#e34948"]
DASH = ["-", (0, (5, 1.6)), (0, (1.2, 1.4)), (0, (5, 1.4, 1.2, 1.4)), (0, (2.6, 1.4)), (0, (8, 2))]
MARK = ["o", "s", "^", "D", "v", "P"]
SEQ = LinearSegmentedColormap.from_list("seq", ["#f3f8fe", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf",
                                                "#184f95", "#0d366b", "#06203f"])
SEQ2 = LinearSegmentedColormap.from_list("seq2", ["#fff7ec", "#fde3c4", "#f9c18a", "#f39a52", "#e3702b", "#bf4f14",
                                                  "#8f3608", "#5a2104"])
DIV_BW = LinearSegmentedColormap.from_list("div_bw", ["#06203f", "#184f95", "#4f82c4", "#9aa9bb", "#c9c3b4",
                                                      "#ecd9a6", "#fdf3d6"])
GREYS = ["#222222", "#555555", "#888888", "#bbbbbb"]

plt.rcParams.update({
    "font.family": ["Arial", "DejaVu Sans"], "font.size": 6.5, "axes.labelsize": 6.5, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 6, "legend.frameon": False, "legend.handlelength": 2.4,
    "axes.linewidth": 0.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "lines.linewidth": 1.0,
    "lines.markersize": 3.0, "patch.linewidth": 0.5, "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "axes.titlesize": 6.5, "figure.dpi": 150})


def label(ax, letter, x=-0.16, y=1.04, **kw):
    """Panel label: lowercase bold 8 pt, top left outside the axes."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left", color=INK, **kw)


def style_series(k):
    return dict(color=CAT[k % len(CAT)], linestyle=DASH[k % len(DASH)], marker=MARK[k % len(MARK)])


def colorbar(fig, mappable, cax, label_text, orientation="horizontal", **kw):
    cb = fig.colorbar(mappable, cax=cax, orientation=orientation, **kw)
    cb.set_label(label_text, fontsize=6.5)
    cb.ax.tick_params(labelsize=6, width=0.4, length=2)
    cb.outline.set_linewidth(0.4)
    return cb


def save(fig, name, raster=False, folder=None):
    """Write <name>.pdf (vector; raster layers embedded at 600 dpi) and <name>.png
    (600 dpi if the figure contains maps or images, otherwise 1200 dpi)."""
    d = folder or FIGDIR
    os.makedirs(d, exist_ok=True)
    dpi = 600 if raster else 1200
    fig.savefig(os.path.join(d, name + ".pdf"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(d, name + ".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", os.path.join(d, name) + ".{pdf,png}", f"({dpi} dpi)", flush=True)
