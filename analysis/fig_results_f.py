"""结果图（六）：res_16 多区域组合里造林冷却随地点变化（脚本 119：Hasler et al. 2024 反照率 + Walker et al. 2022 潜在碳储量）。
  a 抽样格点的单位净冷却因子 w = k(1 − a)（k = 潜在碳储量 / 平均，a = 反照率抵消比例）；w < 0 为造林净变暖
  b 各大区反照率抵消比例的中位数（辐射核最小 / 最大值为区间）与 a ≥ 1 的格点比例
  c 两措施最优的造林净冷却在大区之间的分布：不随地点变、只加反照率、只加碳密度、两者都加（及辐射核区间）
"""
import numpy as np
import xarray as xr
from matplotlib.colors import ListedColormap, TwoSlopeNorm, LinearSegmentedColormap
from fig_style import plt, CAT, INK2, NEUTRAL, REGIONS, note, save

SHORT = ["N. Am.", "Europe", "N. Asia", "S. Am.", "Oceania"]
DIVW = LinearSegmentedColormap.from_list("divw", ["#9e2423", "#e34948", "#f2a19d", "#f0efec", "#9ec5f4", "#3987e5", "#184f95"])
ROWS = [("117 主口径（不随地点变）", "Same cooling everywhere"), ("只加反照率（中位核）", "Albedo"), ("只加碳密度", "Carbon density"),
        ("反照率 + 碳密度（主）", "Albedo + density"), ("同上，辐射核最小值", "… kernel minimum"), ("同上，辐射核最大值", "… kernel maximum")]


def fig16():
    z = np.load("out/wu/multi_region_albedo.npz")
    names = list(z["names"])
    g = xr.open_dataset("out/wu/gee_global_8km.nc")
    tc = g.tc2000_mean.values[::6, ::6]
    la, lo = g.lat.values[::6], g.lon.values[::6]
    w = z["k"] * (1 - z["a"])
    fig = plt.figure(figsize=(12.5, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.25, 1.0), hspace=0.32, wspace=0.42)
    ax = fig.add_subplot(gs[0, :])
    ax.pcolormesh(lo, la, np.where(tc > 10, 1.0, np.nan), cmap=ListedColormap(["#e4e3de"]), shading="nearest", rasterized=True, zorder=0)
    sc = ax.scatter(z["lon"], z["lat"], c=np.clip(w, -1.5, 2.5), cmap=DIVW, norm=TwoSlopeNorm(0.0, -1.5, 2.5), s=3.0, lw=0, zorder=2, rasterized=True)
    for k, (nm, x, y) in enumerate(zip(REGIONS, (-126, -22, 72, -118, 85), (16, 50, 42, -28, -38))):
        i = z["reg"] == k
        ax.text(x, y, f"{nm}\nmedian w = {np.median(w[i]):.2f}", ha="center", va="center", fontsize=8, color=INK2)
    ax.set_xlim(-170, 180)
    ax.set_ylim(-56, 78)
    ax.set_aspect(1.0)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title("a  Net cooling of afforestation per unit, relative to the mean carbon store")
    cb = fig.colorbar(sc, ax=ax, fraction=0.018, pad=0.01, extend="both")
    cb.set_label("w = k (1 − a); below 0: net warming")
    # b 反照率抵消
    ax = fig.add_subplot(gs[1, 0])
    y = np.arange(5)[::-1]
    for k in range(5):
        i = z["reg"] == k
        m, lo_, hi_ = np.median(z["a"][i]), np.median(z["a_hi"][i]), np.median(z["a_lo"][i])
        ax.plot([lo_, hi_], [y[k], y[k]], color=CAT[k], lw=2.0, solid_capstyle="round", zorder=2)
        ax.scatter([m], [y[k]], s=40, color=CAT[k], zorder=3, edgecolor="#fcfcfb", lw=1.0)
        ax.text(1.08, y[k], f"{np.mean(z['a'][i] >= 1):.0%}", va="center", fontsize=7.5, color=INK2)
    ax.axvline(1.0, color=NEUTRAL, lw=1.0, ls=(0, (3, 2)), zorder=1)
    ax.text(1.08, 4.6, "a ≥ 1", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(REGIONS, fontsize=8)
    ax.set_xlim(0, 1.25)
    ax.set_ylim(-0.6, 4.9)
    ax.set_xlabel("Albedo offset a, median of cells (line: kernel range)")
    ax.set_title("b  Share of the carbon cooling offset by albedo")
    # c 造林净冷却的分区
    ax = fig.add_subplot(gs[1, 1])
    rows = [("Uniform", [0.2] * 5)] + [(lab, z["reg2"][names.index(key)]) for key, lab in ROWS if key in names]
    for j, (nm, sh) in enumerate(rows):
        left, yy = 0.0, len(rows) - 1 - j
        for k, s in enumerate(sh):
            ax.barh(yy, s * 100, left=left, color=CAT[k], height=0.62, edgecolor="#fcfcfb", lw=1.0)
            if j == 0:
                ax.text(left + s * 50, yy, SHORT[k], ha="center", va="center", fontsize=7, color="#fcfcfb")
            elif s >= 0.08:
                ax.text(left + s * 50, yy, f"{s * 100:.0f}", ha="center", va="center", fontsize=7, color="#fcfcfb")
            left += s * 100
    ax.set_yticks(range(len(rows))[::-1])
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the net cooling from afforestation, two-measure optimum, %")
    ax.set_title("c  Where the optimum afforests")
    note(fig, "Albedo from Hasler et al. (2024), CO2-equivalent of the albedo change of restoring tree cover; carbon from the potential carbon store of "
              "Walker et al. (2022); cells of 1/6° averaged from 0.005°. Hazards, correlation and constraints as in Figure res_15 (script 119).", y=0.0)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.95, bottom=0.12)
    save(fig, "res_16_multi_region_albedo")


if __name__ == "__main__":
    fig16()
