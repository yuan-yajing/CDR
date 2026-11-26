"""Extended Data Figure 2 - Multi-region portfolio (script 116; same content as fig_results_d.py, res_14).
a  the 5,000 sampled forest cells of 1/6 deg (1,000 per region), probability of reversal by 2120 (SSP3-7.0, wildfire
   and other natural disturbance); grey, forest with canopy cover > 10 %
b  buffer at c_b/c_u = 0.10 for uniform afforestation, share of its no-reversal cooling, split into expected loss and
   the part above it: each region alone, the sum of the five, the five pooled
c  share of the afforestation units by region: uniform, two- and six-measure optima, two measures with equal hazard
d  pooled buffer / sum of regional buffers (total and part above the expected loss) in the sensitivity settings
Inputs: out/wu/multi_region_t.npz, out/summary_144.txt (script 144: t copula year by year), out/wu/gee_global_8km.nc, GISCO polygons
The cell-map and share-bar helpers here are reused by fig_ed_3.py and fig_ed_4.py.
"""
import numpy as np
import xarray as xr
from matplotlib.colors import Normalize, ListedColormap, to_rgb
import fig_ms_style as S
from fig_ed_1 import world, base_map, trunc
plt = S.plt

REGIONS = ["North America", "Europe", "Northern Asia", "South America", "Oceania"]
SHORT = ["N. Am.", "Europe", "N. Asia", "S. Am.", "Oceania"]
MAP_EXT = (-170, 180, -56, 78)
REG_XY = [(-127, 14), (-24, 49), (78, 39), (-117, -27), (84, -38)]        # region labels, over the ocean
FOREST = "#dcdcdc"


def read(name):
    return open(f"out/summary_{name}.txt", encoding="utf-8").read().splitlines()


def cut(line):
    return [p.strip() for p in line.split("│")]


def shares(s):
    return [float(x.rstrip("%")) / 100 for x in s.split()]


def section3(lines):
    """Rows of section three of a summary table (sensitivity settings), split at the column bars."""
    i0 = next(i for i, l in enumerate(lines) if l.startswith("三、"))
    out = {}
    for l in lines[i0 + 2:]:
        if "│" not in l:
            break
        p = cut(l)
        out[p[0]] = p
    return out


def parse116():
    """As fig_results_d.parse: optimum shares by region and the sensitivity rows of summary_116."""
    S_ = read("144")
    opt = {}
    for l in S_:
        for key in ("两措施，五区合并", "六措施，五区合并"):
            if l.strip().startswith(key):
                opt[key] = shares(cut(l)[-1])
    var = {k: dict(tot=float(p[2].split()[0]), ul=float(p[2].split()[1]), reg=shares(p[4])) for k, p in section3(S_).items()}
    return opt, var


def forest_layer(step=2):
    g = xr.open_dataset("out/wu/gee_global_8km.nc")
    tc = g.tc2000_mean.values[::step, ::step]
    la, lo = g.lat.values[::step], g.lon.values[::step]
    d = abs(la[1] - la[0])
    return np.where(tc > 10, 1.0, np.nan), (lo.min() - d / 2, lo.max() + d / 2, la.min() - d / 2, la.max() + d / 2)


def cell_map(ax, polys, forest, lon, lat, v, cmap, norm, order=None):
    """Sampled cells as small dots over land (light grey) and forest (darker grey); thin dark rims keep pale dots
    visible on the grey background, also in greyscale."""
    base_map(ax, polys, MAP_EXT, borders=False)
    F, ext = forest
    ax.imshow(F, extent=ext, cmap=ListedColormap([FOREST]), origin="upper", interpolation="nearest", zorder=1)
    o = np.argsort(v) if order is None else order
    return ax.scatter(lon[o], lat[o], c=v[o], cmap=cmap, norm=norm, s=1.5, linewidths=0.12, edgecolors=S.INK2,
                      zorder=3, rasterized=True)


def region_labels(ax, reg, values, fmt):
    for k, (x, y) in enumerate(REG_XY):
        ax.text(x, y, f"{REGIONS[k]}\n{fmt(values[reg == k])}", ha="center", va="center", fontsize=6, color=S.INK,
                linespacing=1.15, zorder=5, bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))


def text_on(col):
    r, g, b = to_rgb(col)
    return S.INK if 0.299 * r + 0.587 * g + 0.114 * b > 0.6 else "white"


def share_bars(ax, rows, min_label=0.08):
    """Stacked horizontal bars of shares by region (fixed order and colours); the first row is the uniform
    reference, labelled with the region names; numbers inside segments of at least min_label."""
    n = len(rows)
    for j, (nm, sh) in enumerate(rows):
        left, y = 0.0, n - 1 - j
        tot = float(np.sum(sh))                # shares read from the summaries are rounded to 1 %: drawn to sum to 100
        for k, s in enumerate(sh):
            col, w = S.CAT[k], 100 * s / tot
            ax.barh(y, w, left=left, color=col, height=0.66, edgecolor="white", lw=0.6, zorder=2)
            txt = SHORT[k] if j == 0 else (f"{s * 100:.0f}" if s >= min_label else "")
            if txt:
                ax.text(left + w / 2, y, txt, ha="center", va="center", fontsize=5.4 if j == 0 else 6, color=text_on(col), zorder=3)
            left += w
    ax.set_yticks(range(n)[::-1]); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 100); ax.set_ylim(-0.55, n - 0.45)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


class Layout:
    """Axes placed in millimetres on a W2-wide figure of height H mm."""
    def __init__(self, H):
        self.H = H
        self.fig = plt.figure(figsize=(S.W2, H * S.MM))

    def box(self, x, y, w, h):
        return [x / 183.0, 1 - (y + h) / self.H, w / 183.0, h / self.H]

    def axes(self, x, y, w, h):
        return self.fig.add_axes(self.box(x, y, w, h))

    def label(self, ax, letter, x_mm, dy_mm=1.2):
        """Panel label with its left edge at x_mm (figure), just above the top of the axes."""
        p = ax.get_position()
        S.label(ax, letter, x=(x_mm / 183.0 - p.x0) / p.width, y=1 + dy_mm / (p.height * self.H))


def main():
    z = np.load("out/wu/multi_region_t.npz")
    opt, var = parse116()
    polys = world()
    forest = forest_layer()
    mw = 160.0
    mh = mw * (MAP_EXT[3] - MAP_EXT[2]) / (MAP_EXT[1] - MAP_EXT[0])
    yb = 4.5 + mh + 11.0                     # top of the bottom row
    hb = 44.0
    L = Layout(yb + hb + 9.0)
    fig = L.fig
    # a: map
    ax = L.axes(4.0, 4.5, mw, mh)
    sc = cell_map(ax, polys, forest, z["lon"], z["lat"], z["p"], trunc(S.SEQ, 0.0, 1.0), Normalize(0, 1))
    region_labels(ax, z["reg"], z["p"], lambda v: f"median {np.median(v):.2f}")
    L.label(ax, "a", 1.0)
    cax = L.axes(4.0 + mw + 3.0, 4.5 + 0.12 * mh, 1.8, 0.76 * mh)
    cb = S.colorbar(fig, sc, cax, "Probability of reversal by 2120", orientation="vertical")
    cb.set_ticks([0, 0.25, 0.5, 0.75, 1]); cb.set_ticklabels(["0", "0.25", "0.50", "0.75", "1"])
    # b: buffers
    ax = L.axes(22.0, yb, 32.0, hb)
    q, el, full = z["uni_q90"], z["uni_el"], z["uni_full"]
    EL = np.r_[el[:5] / full[:5], el[:5].sum() / full[:5].sum(), el[5] / full[5]] * 100
    UL = np.r_[(q[:5] - el[:5]) / full[:5], (q[:5] - el[:5]).sum() / full[:5].sum(), (q[5] - el[5]) / full[5]] * 100
    y = np.r_[np.arange(5)[::-1] + 2.4, 1.0, 0.0]
    ax.barh(y, EL, color=S.SEQ(0.33), height=0.66, label="Expected loss", zorder=2)
    ax.barh(y, UL, left=EL, color=S.SEQ(0.8), height=0.66, label="Above expected loss", zorder=2)
    for yy, a_, b_ in zip(y, EL, UL):
        ax.text(a_ + b_ + 1.2, yy, f"{a_ + b_:.0f}%", va="center", fontsize=6, color=S.INK2)
    ax.axhline(1.7, color=S.GRID, lw=0.6, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(REGIONS + ["Sum of five alone", "Five pooled"])
    ax.set_xlim(0, 75); ax.set_ylim(-0.55, y.max() + 1.75)
    ax.set_xlabel("Buffer (% of no-reversal cooling)")
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right", fontsize=5.8, handlelength=1.2, borderaxespad=0.1, handletextpad=0.5)
    L.label(ax, "b", 1.0)
    # c: afforestation by region
    ax = L.axes(76.0, yb, 44.0, hb)
    rows = [("Uniform", [0.2] * 5), ("Two measures", opt["两措施，五区合并"]), ("Six measures", opt["六措施，五区合并"]),
            ("Two measures,\nequal hazard", var["各区危险率缩放到同一均值"]["reg"])]
    share_bars(ax, rows)
    ax.set_xlabel("Afforestation units by region (%)")
    L.label(ax, "c", 60.0)
    # d: diversification ratios
    ax = L.axes(151.0, yb, 30.0, hb)
    order = [("κ = 0（共同倍增因子跨区独立）", "$\\kappa$ = 0"), ("主口径（κ 取 115a）", "$\\kappa$ estimated (main)"),
             ("κ = 1（跨区完全共享）", "$\\kappa$ = 1"), ("σ = 0（没有气候响应不确定性）", "$\\sigma$ = 0"),
             ("跨区年度相关取 115b 点估计", "Annual $\\rho$ across regions"), ("φ = 0.9（逐年，阈值标定）", "$\\phi$ = 0.9"),
             ("野火下限 0（只收缩）", "No fire floor"), ("野火下限 1 × 群区均值", "Fire floor at the mean"),
             ("各区危险率缩放到同一均值", "Equal hazard levels")]
    order = [(k, v) for k, v in order if k in var]
    yy = np.arange(len(order))[::-1]
    for y0, (k, _) in zip(yy, order):
        ax.plot([var[k]["ul"], var[k]["tot"]], [y0, y0], color=S.GRID, lw=0.8, zorder=1)
    ax.plot([var[k]["tot"] for k, _ in order], yy, "s", ms=3.2, mfc="white", mec=S.CAT[1], mew=0.9, ls="none",
            zorder=3, label="Whole buffer")
    ax.plot([var[k]["ul"] for k, _ in order], yy, "o", ms=3.2, color=S.CAT[0], ls="none", zorder=3, label="Above expected loss")
    ax.plot([1.0, 1.0], [-0.6, len(order) - 0.4], color=S.INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(yy); ax.set_yticklabels([v for _, v in order])
    ax.set_xlim(0.4, 1.04); ax.set_ylim(-0.6, len(order) + 1.3)
    ax.set_xticks([0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Pooled / sum of regional buffers")
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="upper left", fontsize=5.8, handlelength=1.0, borderaxespad=0.1, handletextpad=0.4)
    L.label(ax, "d", 127.0)
    S.save(fig, "ED_Fig2", raster=True)


if __name__ == "__main__":
    main()
