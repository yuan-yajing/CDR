"""结果图（四）：res_14 多区域组合（脚本 116）。
  a 五个大区抽样格点的百年逆转概率（底色 = 树冠 > 10% 的林地）
  b 均匀造林的押金（c = 0.10），各大区单独与五区合并，分成期望损失与非预期部分
  c 两措施最优的造林在大区之间的分布：主口径、各区危险率缩放到同一中位数，及六措施
  d 分散比（合并押金 / 单独押金之和）在各相关设定下：总押金与非预期部分
"""
import numpy as np
import xarray as xr
from matplotlib.colors import ListedColormap
from fig_style import plt, CAT, BLUE, SEQ, INK2, MUTED, NEUTRAL, REGIONS, REG_ZH, read, note, save


SHORT = ["N. Am.", "Europe", "N. Asia", "S. Am.", "Oceania"]


def parse():
    S = read("116")
    cut = lambda l: [p.strip() for p in l.split("│")]
    opt = {}
    for l in S:
        for key in ("两措施，五区合并", "六措施，五区合并"):
            if l.strip().startswith(key):
                opt[key] = [float(x.rstrip("%")) / 100 for x in cut(l)[-1].split()]
    i0 = next(i for i, l in enumerate(S) if l.startswith("三、"))
    var = {}
    for l in S[i0 + 2:]:
        if "│" not in l:
            break
        p = cut(l)
        var[p[0]] = dict(tot=float(p[2].split()[0]), ul=float(p[2].split()[1]),
                         reg=[float(x.rstrip("%")) / 100 for x in p[4].split()])
    return opt, var


def fig14():
    z = np.load("out/wu/multi_region.npz")
    opt, var = parse()
    g = xr.open_dataset("out/wu/gee_global_8km.nc")
    tc = g.tc2000_mean.values[::6, ::6]
    la, lo = g.lat.values[::6], g.lon.values[::6]
    fig = plt.figure(figsize=(12.5, 8.6))
    gs = fig.add_gridspec(2, 3, height_ratios=(1.25, 1.0), hspace=0.32, wspace=0.62)
    ax = fig.add_subplot(gs[0, :])
    ax.pcolormesh(lo, la, np.where(tc > 10, 1.0, np.nan), cmap=ListedColormap(["#e4e3de"]),
                  shading="nearest", rasterized=True, zorder=0)
    sc = ax.scatter(z["lon"], z["lat"], c=z["p"], cmap=SEQ, vmin=0, vmax=1, s=3.0, lw=0, zorder=2, rasterized=True)
    for k, (nm, x, y) in enumerate(zip(REGIONS, (-126, -22, 72, -118, 85), (16, 50, 42, -28, -38))):
        i = z["reg"] == k
        ax.text(x, y, f"{nm}\nmedian p = {np.median(z['p'][i]):.2f}", ha="center", va="center", fontsize=8, color=INK2)
    ax.set_xlim(-170, 180)
    ax.set_ylim(-56, 78)
    ax.set_aspect(1.0)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"a  {len(z['p']):,} sampled forest cells of 1/6°, probability of reversal by 2120 (SSP3-7.0)")
    cb = fig.colorbar(sc, ax=ax, fraction=0.018, pad=0.01)
    cb.set_label("Reversal probability by 2120")
    # b 押金：各区单独与合并
    ax = fig.add_subplot(gs[1, 0])
    q, el, full = z["uni_q90"], z["uni_el"], z["uni_full"]
    labels = REGIONS + ["Sum of five\nalone", "Five pooled"]
    EL = np.r_[el[:5] / full[:5], el[:5].sum() / full[:5].sum(), el[5] / full[5]] * 100
    UL = np.r_[(q[:5] - el[:5]) / full[:5], (q[:5] - el[:5]).sum() / full[:5].sum(), (q[5] - el[5]) / full[5]] * 100
    y = np.arange(len(labels))[::-1]
    ax.barh(y, EL, color=BLUE[2], height=0.62, label="Expected loss")
    ax.barh(y, UL, left=EL, color=BLUE[5], height=0.62, label="Unexpected part")
    for yy, a, b in zip(y, EL, UL):
        ax.text(a + b + 1, yy, f"{a + b:.0f}%", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlim(0, max(EL + UL) * 1.45)
    ax.set_xlabel("Buffer at c = 0.10, % of no-reversal cooling")
    ax.set_title("b  Uniform afforestation")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.47), fontsize=7)
    # c 造林在大区之间的分布
    ax = fig.add_subplot(gs[1, 1])
    rows = [("Uniform", [0.2] * 5), ("Two measures", opt["两措施，五区合并"]),
            ("Six measures", opt["六措施，五区合并"]), ("Two measures,\nequal hazard", var["各区危险率缩放到同一均值"]["reg"])]
    for j, (nm, sh) in enumerate(rows):
        left = 0.0
        for k, s in enumerate(sh):
            ax.barh(len(rows) - 1 - j, s * 100, left=left, color=CAT[k], height=0.62, edgecolor="#fcfcfb", lw=1.0,
                    )
            if j == 0:
                ax.text(left + s * 50, len(rows) - 1 - j, SHORT[k], ha="center", va="center", fontsize=7, color="#fcfcfb")
            elif s >= 0.08:
                ax.text(left + s * 50, len(rows) - 1 - j, f"{s * 100:.0f}", ha="center", va="center", fontsize=7, color="#fcfcfb")
            left += s * 100
    ax.set_yticks(range(len(rows))[::-1])
    ax.set_yticklabels([r[0] for r in rows], fontsize=8)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of afforestation units, %")
    ax.set_title("c  Where the optimum afforests")
    # d 分散比
    ax = fig.add_subplot(gs[1, 2])
    order = [("κ = 0（共同倍增因子跨区独立）", "κ = 0"), ("主口径（κ 取 115a）", "κ estimated"), ("κ = 1（跨区完全共享）", "κ = 1"),
             ("σ = 0（没有气候响应不确定性）", "σ = 0"), ("跨区年度相关取 115b 点估计", "Annual ρ across"),
             ("φ = 0", "φ = 0"), ("φ = 1", "φ = 1"), ("野火下限 0（只收缩）", "No fire floor"), ("野火下限 1 × 群区均值", "Floor = mean"),
             ("各区危险率缩放到同一均值", "Equal hazard")]
    order = [(k, v) for k, v in order if k in var]
    yy = np.arange(len(order))[::-1]
    ax.scatter([var[k]["ul"] for k, _ in order], yy, s=30, color=CAT[0], zorder=3, label="Unexpected part")
    ax.scatter([var[k]["tot"] for k, _ in order], yy, s=30, facecolor="#fcfcfb", edgecolor=CAT[1], lw=1.5, zorder=3, label="Total buffer")
    ax.axvline(1.0, color=NEUTRAL, lw=1.0, zorder=1)
    ax.set_yticks(yy)
    ax.set_yticklabels([v for _, v in order], fontsize=8)
    ax.set_xlim(0.2, 1.05)
    ax.set_xlabel("Pooled buffer / sum of regional buffers")
    ax.set_title("d  Diversification across regions")
    ax.legend(loc="lower left", fontsize=7)
    note(fig, "Five regions, 1000 random forest cells each; hazards from wildfire and other natural disturbance (GFC × drivers, 2001–2022), shrunk to the "
              "region × biome mean, with a fire floor of half that mean; cross-region correlation only through the shared multipliers (κ from ISIMIP3b / CMIP6).\n"
              "Deforestation and logging-classified loss are excluded, so the hazards of South America and Europe are lower bounds (script 116).", y=0.0)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.95, bottom=0.12)
    save(fig, "res_14_multi_region")


if __name__ == "__main__":
    fig14()
