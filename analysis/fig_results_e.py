"""结果图（五）：res_15 多区域组合加入土地利用转换（脚本 117）。
  a 抽样格点的百年林地转换概率（LUH2 主情景、标定后）
  b 均匀造林的押金（c = 0.10）：不含与含土地利用，各大区、各区之和、五区合并
  c 两措施最优的造林在大区之间的分布：不含土地利用、主口径、未标定、观测水平
"""
import os
import numpy as np
import xarray as xr
from matplotlib.colors import ListedColormap
from fig_style import plt, CAT, BLUE, SEQ, INK2, REGIONS, read, note, save

SHORT = ["N. Am.", "Europe", "N. Asia", "S. Am.", "Oceania"]
NPZ = os.environ.get("FIG117_NPZ", "out/wu/multi_region_lu.npz")
SUM = os.environ.get("FIG117_SUM", "117")
SCEN_LAB = {"SSP370": "SSP3-7.0", "SSP245": "SSP2-4.5", "SSP126": "SSP1-2.6", "SSP585": "SSP5-8.5"}


def parse():
    S = read(SUM)
    i0 = next(i for i, l in enumerate(S) if l.startswith("三、"))
    var = {}
    for l in S[i0 + 2:]:
        if "│" not in l:
            break
        p = [x.strip() for x in l.split("│")]
        var[p[0]] = dict(reg=[float(x.rstrip("%")) / 100 for x in p[5].split()], f6=float(p[6].split()[0].rstrip("%")) / 100)
    return var


def fig15():
    z = np.load(NPZ)
    var = parse()
    scen = str(z["scen"])
    main_key = next(k for k in var if k.startswith("主口径"))
    g = xr.open_dataset("out/wu/gee_global_8km.nc")
    tc = g.tc2000_mean.values[::6, ::6]
    la, lo = g.lat.values[::6], g.lon.values[::6]
    fig = plt.figure(figsize=(12.5, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.25, 1.0), hspace=0.32, wspace=0.42)
    ax = fig.add_subplot(gs[0, :])
    ax.pcolormesh(lo, la, np.where(tc > 10, 1.0, np.nan), cmap=ListedColormap(["#e4e3de"]), shading="nearest", rasterized=True, zorder=0)
    o = np.argsort(z["pl"])
    sc = ax.scatter(z["lon"][o], z["lat"][o], c=z["pl"][o], cmap=SEQ, vmin=0, vmax=0.6, s=3.0, lw=0, zorder=2, rasterized=True)
    for k, (nm, x, y) in enumerate(zip(REGIONS, (-126, -22, 72, -118, 85), (16, 50, 42, -28, -38))):
        i = z["reg"] == k
        ax.text(x, y, f"{nm}\nmean = {np.mean(z['pl'][i]):.3f}", ha="center", va="center", fontsize=8, color=INK2)
    ax.set_xlim(-170, 180)
    ax.set_ylim(-56, 78)
    ax.set_aspect(1.0)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"a  Probability of land-use conversion by 2120 (LUH2 {SCEN_LAB.get(scen, scen)}, calibrated)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.018, pad=0.01, extend="max")
    cb.set_label("Conversion probability by 2120")
    # b 押金：不含与含土地利用
    ax = fig.add_subplot(gs[1, 0])
    full = z["uni_full"]
    f5 = full[:5].sum()
    b0 = np.r_[z["uni0_q90"][:5] / full[:5], z["uni0_q90"][:5].sum() / f5, z["uni0_q90"][5] / full[5]] * 100
    b1 = np.r_[z["uni_q90"][:5] / full[:5], z["uni_q90"][:5].sum() / f5, z["uni_q90"][5] / full[5]] * 100
    labels = REGIONS + ["Sum of five\nalone", "Five pooled"]
    y = np.arange(len(labels))[::-1]
    ax.barh(y + 0.19, b0, height=0.36, color=BLUE[2], label="Fire and other disturbance")
    ax.barh(y - 0.19, b1, height=0.36, color=BLUE[5], label="With land-use conversion")
    for yy, v0, v1 in zip(y, b0, b1):
        ax.text(v1 + 1, yy - 0.19, f"{v1:.0f}%", va="center", fontsize=7.5, color=INK2)
        ax.text(v0 + 1, yy + 0.19, f"{v0:.0f}%", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, max(b1.max(), b0.max()) * 1.45)
    ax.set_xlabel("Buffer at c = 0.10, % of no-reversal cooling")
    ax.set_title("b  Uniform afforestation")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47), fontsize=7)
    # c 造林分布
    ax = fig.add_subplot(gs[1, 1])
    rows = [("Without land use", var["无土地利用（116 主口径）"]["reg"]), ("With land use", var[main_key]["reg"]),
            ("Uncalibrated LUH2", var["未标定（原始 LUH2）"]["reg"]), ("Observed level", var["水平取格点观测"]["reg"])]
    rows = [("Uniform", [0.2] * 5)] + rows
    for j, (nm, sh) in enumerate(rows):
        left = 0.0
        for k, s in enumerate(sh):
            yy = len(rows) - 1 - j
            ax.barh(yy, s * 100, left=left, color=CAT[k], height=0.62, edgecolor="#fcfcfb", lw=1.0)
            if j == 0:
                ax.text(left + s * 50, yy, SHORT[k], ha="center", va="center", fontsize=7, color="#fcfcfb")
            elif s >= 0.08:
                ax.text(left + s * 50, yy, f"{s * 100:.0f}", ha="center", va="center", fontsize=7, color="#fcfcfb")
            left += s * 100
    ax.set_yticks(range(len(rows))[::-1])
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of afforestation units in the two-measure optimum, %")
    ax.set_title("c  Where the optimum afforests")
    note(fig, "Same 5000 cells and random numbers as Figure res_14; land-use conversion of forest to cropland, pasture, rangeland or urban land from LUH2 v2f, "
              "scaled by the regional ratio of observed (GFC deforestation + shifting cultivation) to reconstructed conversion, 2001–2014.\n"
              "Observed level: the 2001–2022 rate of each cell, with the LUH2 regional time path (script 117).", y=0.0)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.95, bottom=0.12)
    save(fig, "res_15_multi_region_landuse")


if __name__ == "__main__":
    fig15()
