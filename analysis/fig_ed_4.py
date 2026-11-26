"""Extended Data Figure 4 - Albedo and carbon density in the multi-region portfolio (script 119; same content as
fig_results_f.py, res_16), with the three reversal mechanisms of Extended Data Fig. 3.
a  net cooling of a unit of afforestation relative to the mean, w = k (1 - a) (k: potential carbon store relative to
   the mean, Walker et al. 2022; a: albedo offset, Hasler et al. 2024); below 0 afforestation warms on balance
b  median albedo offset of the cells of each region, range from the minimum and maximum radiative kernels, and the
   share of cells with a >= 1
c  share of the net cooling from afforestation by region in the two-measure optimum: uniform (reference), the same
   cooling everywhere, albedo only, carbon density only, both (main), both with the minimum / maximum kernel
Inputs: out/wu/multi_region_albedo_t.npz (script 146), out/wu/gee_global_8km.nc, GISCO country polygons
"""
import numpy as np
from matplotlib.colors import TwoSlopeNorm
import fig_ms_style as S
from fig_ed_1 import world
from fig_ed_2 import REGIONS, Layout, MAP_EXT, cell_map, forest_layer, region_labels, share_bars
plt = S.plt

ROWS = [("117 主口径（不随地点变）", "Same cooling everywhere"), ("只加反照率（中位核）", "Albedo only"),
        ("只加碳密度", "Carbon density only"), ("反照率 + 碳密度（主）", "Albedo and density (main)"),
        ("同上，辐射核最小值", "Both, minimum kernel"), ("同上，辐射核最大值", "Both, maximum kernel")]


def main():
    z = np.load("out/wu/multi_region_albedo_t.npz")
    names = list(z["names"])
    w = z["k"] * (1 - z["a"])
    polys = world()
    forest = forest_layer()
    mw = 160.0
    mh = mw * (MAP_EXT[3] - MAP_EXT[2]) / (MAP_EXT[1] - MAP_EXT[0])
    yb, hb = 4.5 + mh + 11.0, 50.0
    L = Layout(yb + hb + 9.0)
    fig = L.fig
    # a: map of the net cooling factor (dark = more cooling per unit; pale amber = net warming)
    ax = L.axes(4.0, 4.5, mw, mh)
    norm = TwoSlopeNorm(0.0, -1.0, 2.5)
    o = np.argsort(np.abs(w))
    sc = cell_map(ax, polys, forest, z["lon"], z["lat"], w, S.DIV_BW.reversed(), norm, order=o)
    region_labels(ax, z["reg"], w, lambda v: f"median {np.median(v):.2f}")
    L.label(ax, "a", 1.0)
    cax = L.axes(4.0 + mw + 3.0, 4.5 + 0.12 * mh, 1.8, 0.76 * mh)
    cb = S.colorbar(fig, sc, cax, "Net cooling per unit, $w_s$ (relative to mean)", orientation="vertical",
                    extend="both", extendfrac=0.04)
    cb.set_ticks([-1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5])
    cb.set_ticklabels(["−1", "−0.5", "0", "0.5", "1", "1.5", "2", "2.5"])
    # b: albedo offset by region
    ax = L.axes(22.0, yb, 56.0, hb)
    y = np.arange(5)[::-1]
    for k in range(5):
        i = z["reg"] == k
        st = S.style_series(k)
        m = np.median(z["a"][i])
        r0, r1 = sorted((np.median(z["a_lo"][i]), np.median(z["a_hi"][i])))
        ax.plot([r0, r1], [y[k], y[k]], color=st["color"], lw=1.6, solid_capstyle="butt", alpha=0.55, zorder=2)
        ax.plot([m], [y[k]], marker=st["marker"], color=st["color"], ms=4.0, mec="white", mew=0.5, ls="none", zorder=3)
        ax.text(1.17, y[k], f"{np.mean(z['a'][i] >= 1):.0%}", va="center", ha="center", fontsize=6, color=S.INK2)
    ax.text(1.17, 4.75, "Cells with\n$a_s$ ≥ 1", va="bottom", ha="center", fontsize=5.8, color=S.INK2, linespacing=1.1)
    ax.plot([1.0, 1.0], [-0.5, 4.5], color=S.INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(REGIONS)
    ax.set_xlim(0, 1.3); ax.set_ylim(-0.5, 5.6)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_xticklabels(["0", "0.25", "0.50", "0.75", "1"])
    ax.spines["bottom"].set_bounds(0, 1.0)
    ax.set_xlabel("Albedo offset of the carbon cooling, $a_s$")
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    L.label(ax, "b", 1.0)
    # c: net cooling by region
    ax = L.axes(116.0, yb, 65.0, hb)
    rows = [("Uniform", [0.2] * 5)] + [(lab, z["reg2"][names.index(key)]) for key, lab in ROWS if key in names]
    share_bars(ax, rows)
    ax.set_xlabel("Net cooling from afforestation by region (%)")
    L.label(ax, "c", 86.0)
    S.save(fig, "ED_Fig4", raster=True)


if __name__ == "__main__":
    main()
