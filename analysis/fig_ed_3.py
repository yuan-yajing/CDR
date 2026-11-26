"""Extended Data Figure 3 - Land-use conversion in the multi-region portfolio (script 117; same content as
fig_results_e.py, res_15), on the cells and random numbers of Extended Data Fig. 2.
a  probability that the forest of a sampled cell is converted by 2120 (LUH2 SSP3-7.0 transitions, calibrated to the
   observed conversion of 2001-2014 by region); regional means
b  buffer at c_b/c_u = 0.10 for uniform afforestation, share of its no-reversal cooling, without and with land-use
   conversion: each region alone, the sum of the five, the five pooled
c  share of the afforestation units of the two-measure optimum by region: uniform (reference), without land use,
   with land use (main), uncalibrated LUH2, observed conversion level of each cell
Inputs: out/wu/multi_region_lu_t.npz, out/summary_145.txt (script 145), out/wu/gee_global_8km.nc, GISCO country polygons
"""
import os
import numpy as np
from matplotlib.colors import Normalize
import fig_ms_style as S
from fig_ed_1 import world, trunc
from fig_ed_2 import (REGIONS, Layout, MAP_EXT, cell_map, forest_layer, read, region_labels, section3, share_bars,
                      shares)
plt = S.plt

NPZ = os.environ.get("FIG117_NPZ", "out/wu/multi_region_lu_t.npz")
SUM = os.environ.get("FIG117_SUM", "145")


def parse117():
    """As fig_results_e.parse: region shares of the two-measure optimum (column 6 of section three)."""
    return {k: shares(p[5]) for k, p in section3(read(SUM)).items()}


def main():
    z = np.load(NPZ)
    var = parse117()
    main_key = next(k for k in var if k.startswith("主口径"))
    polys = world()
    forest = forest_layer()
    mw = 160.0
    mh = mw * (MAP_EXT[3] - MAP_EXT[2]) / (MAP_EXT[1] - MAP_EXT[0])
    yb, hb = 4.5 + mh + 11.0, 46.0
    L = Layout(yb + hb + 9.0)
    fig = L.fig
    # a: map
    ax = L.axes(4.0, 4.5, mw, mh)
    sc = cell_map(ax, polys, forest, z["lon"], z["lat"], z["pl"], trunc(S.SEQ2, 0.0, 1.0), Normalize(0, 0.6))
    region_labels(ax, z["reg"], z["pl"], lambda v: f"mean {np.mean(v):.3f}")
    L.label(ax, "a", 1.0)
    cax = L.axes(4.0 + mw + 3.0, 4.5 + 0.12 * mh, 1.8, 0.76 * mh)
    cb = S.colorbar(fig, sc, cax, "Probability of conversion by 2120", orientation="vertical", extend="max",
                    extendfrac=0.04)
    cb.set_ticks([0, 0.2, 0.4, 0.6])
    # b: buffers without and with land use
    ax = L.axes(23.0, yb, 58.0, hb)
    full = z["uni_full"]
    f5 = full[:5].sum()
    b0 = np.r_[z["uni0_q90"][:5] / full[:5], z["uni0_q90"][:5].sum() / f5, z["uni0_q90"][5] / full[5]] * 100
    b1 = np.r_[z["uni_q90"][:5] / full[:5], z["uni_q90"][:5].sum() / f5, z["uni_q90"][5] / full[5]] * 100
    y = np.r_[np.arange(5)[::-1] + 2.4, 1.0, 0.0]
    d = 0.19
    ax.barh(y + d, b0, height=0.36, color=S.SEQ(0.35), label="Fire and other natural disturbance", zorder=2)
    ax.barh(y - d, b1, height=0.36, color=S.SEQ2(0.7), label="With land-use conversion", zorder=2)
    for yy, v0, v1 in zip(y, b0, b1):
        ax.text(v0 + 1.0, yy + d, f"{v0:.0f}%", va="center", fontsize=5.6, color=S.INK2)
        ax.text(v1 + 1.0, yy - d, f"{v1:.0f}%", va="center", fontsize=5.6, color=S.INK2)
    ax.axhline(1.7, color=S.GRID, lw=0.6, zorder=1)
    ax.set_yticks(y); ax.set_yticklabels(REGIONS + ["Sum of five alone", "Five pooled"])
    ax.set_xlim(0, 75); ax.set_ylim(-0.55, y.max() + 1.95)
    ax.set_xlabel("Buffer (% of no-reversal cooling)")
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.legend(loc="upper right", fontsize=5.8, handlelength=1.2, borderaxespad=0.1, handletextpad=0.5)
    L.label(ax, "b", 1.0)
    # c: afforestation by region
    ax = L.axes(116.0, yb, 65.0, hb)
    rows = [("Uniform", [0.2] * 5), ("Without land use", var["无土地利用（144 主口径）"]),
            ("With land use (main)", var[main_key]), ("Uncalibrated LUH2", var["未标定（原始 LUH2）"]),
            ("Observed conversion level", var["水平取格点观测"])]
    share_bars(ax, rows)
    ax.set_xlabel("Afforestation units of the two-measure optimum by region (%)")
    L.label(ax, "c", 88.0)
    S.save(fig, "ED_Fig3", raster=True)


if __name__ == "__main__":
    main()
