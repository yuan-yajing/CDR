"""全球地图：方案 §4.1 各类风险的当前危险率与气候倍增因子（林地格点），6 幅。
  a 当前林地自然扰动危险率（GFC × GFW 野火 + 其他自然，2001–2022，占树冠 %/年，1/6°）
  b 当前林地过火比例（GFED5 林地类型，2001–2020，占树冠 %/年，0.25°）
  c 火灾倍增因子（ISIMIP3b 27 组中位，SSP3-7.0，2071–2100 / 1985–2014，0.5°）
  d 其他扰动（干旱）倍增因子（CMIP6 14 模式表层土壤水干旱频率，SSP2-4.5，2071–2100，1°）
  e 2015–2100 林地转换概率（LUH2 SSP2-4.5，未标定，0.25°）
  f 同 d，但用 SPEI-12（FAO-56 Penman–Monteith，24 个 CMIP6 模式）的重旱频率倍增——对照 SPEI 高估变干
配色：量级用单一蓝色由浅到深；倍增因子用蓝—灰—红发散色（中点 = 1，不变），对数刻度
输出：out/fig/global_maps.png（及各幅单独的 out/fig/global_map_[a-f].png）
"""
import importlib.util as ilu
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm, BoundaryNorm
import pyogrio
import shapely

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 9.5,
                     "axes.edgecolor": "#c3c2b7", "axes.linewidth": 0.6, "xtick.color": "#898781", "ytick.color": "#898781",
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "text.color": "#0b0b0b", "axes.labelcolor": "#52514e"})
SURF, LAND, BORDER, INK2 = "#fcfcfb", "#ebeae5", "#a9a8a2", "#52514e"
BLUE = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
SEQ = LinearSegmentedColormap.from_list("seq", BLUE)
DIV = LinearSegmentedColormap.from_list("div", ["#184f95", "#3987e5", "#9ec5f4", "#f0efec", "#f2a19d", "#e34948", "#9e2423"])
EXT = (-180, 180, -56, 80)


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def borders():
    meta, _, wkb, _ = pyogrio.raw.read("../effis/gisco/CNTR_RG_10M_2020_4326.geojson", columns=["CNTR_ID"])
    out = []
    for g in shapely.from_wkb(wkb):
        g = g.simplify(0.08)
        polys = getattr(g, "geoms", [g])
        for p in polys:
            if p.geom_type == "Polygon":
                x, y = p.exterior.xy
                out.append((np.asarray(x), np.asarray(y)))
    return out


def land_mask():
    m78 = _load("m78", "78_cmip6_spei.py")
    return m78.land_mask(), m78.LAT1, m78.LON1


def panel(ax, data, lat, lon, cmap, norm, title, lines, landm, cbar_label, ticks=None, ticklabels=None, extend="neither"):
    ax.set_facecolor(SURF)
    lm, la1, lo1 = landm
    ax.imshow(np.where(lm, 1.0, np.nan)[::-1], extent=(-180, 180, -90, 90), cmap=LinearSegmentedColormap.from_list("l", [LAND, LAND]),
              origin="upper", interpolation="nearest", zorder=0)
    dlat = abs(lat[1] - lat[0])
    top = lat.max() + dlat / 2
    bot = lat.min() - dlat / 2
    img = data if lat[0] > lat[-1] else data[::-1]
    im = ax.imshow(img, extent=(lon.min() - dlat / 2, lon.max() + dlat / 2, bot, top), cmap=cmap, norm=norm,
                   origin="upper", interpolation="nearest", zorder=1)
    for x, y in lines:
        ax.plot(x, y, color=BORDER, lw=0.25, zorder=2)
    ax.set_xlim(EXT[0], EXT[1])
    ax.set_ylim(EXT[2], EXT[3])
    ax.set_xticks(range(-150, 181, 60))
    ax.set_yticks([-40, -20, 0, 20, 40, 60])
    ax.set_xticklabels([f"{abs(v)}°{'W' if v < 0 else ('E' if v > 0 else '')}" for v in range(-150, 181, 60)])
    ax.set_yticklabels([f"{abs(v)}°{'S' if v < 0 else ('N' if v > 0 else '')}" for v in [-40, -20, 0, 20, 40, 60]])
    ax.tick_params(length=0, pad=2)
    ax.set_title(title, loc="left", pad=4)
    cb = plt.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.09, aspect=40, extend=extend)
    cb.outline.set_linewidth(0.4)
    cb.outline.set_edgecolor("#c3c2b7")
    cb.ax.tick_params(labelsize=7, length=2, color="#898781")
    if ticks is not None:
        cb.set_ticks(ticks)
        cb.set_ticklabels(ticklabels if ticklabels is not None else [f"{t:g}" for t in ticks])
    from matplotlib.ticker import NullFormatter, NullLocator
    cb.ax.xaxis.set_minor_formatter(NullFormatter())
    cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.set_label(cbar_label, fontsize=7.5, color=INK2)
    return im


def data_panels():
    m59 = _load("m59", "59_global_correlation.py")
    rate, lat6, lon6, bio, forest6, area = m59.load(2)
    with np.errstate(all="ignore"):
        a = np.where(forest6, np.nanmean(rate, 0) * 100, np.nan)
    m74 = _load("m74", "74_fire_gfed5.py")
    S = m74.load_all()
    lat25 = 89.875 - 0.25 * np.arange(720)
    lon25 = -179.875 + 0.25 * np.arange(1440)
    with np.errstate(all="ignore"):
        b = np.where(S["forest"], np.nanmean(S["rate"], 0) * 100, np.nan)
    zi = np.load("out/wu/isimip_fire_multiplier.npz")
    c = np.where(zi["forest"], zi["ssp370_far_median"], np.nan)
    zd = np.load("out/wu/drought_disturbance_multiplier.npz")
    d = np.where(zd["forest"], zd["ssp245_far_median"], np.nan)
    zs = np.load("out/wu/cmip6_spei_ensemble.npz")
    with np.errstate(all="ignore"):
        f = np.where(zd["forest"], zs["f15"][1, 1] / zs["ref_f15"], np.nan)    # SSP2-4.5 远期，与 d 同网格（1°，南 → 北）
    zl = np.load("out/wu/luh2_ssp_hazard.npz")
    e = zl["SSP245_P_raw"] * 100
    return dict(a=(a, lat6, lon6), b=(b, lat25, lon25), c=(c, zi["lat"], zi["lon"]), d=(d, zd["lat"], zd["lon"]),
                e=(e, lat25, lon25), f=(f, zd["lat"], zd["lon"]))


SPECS = {
    "a": dict(title="a  Present natural-disturbance hazard (GFC × drivers, 2001–2022)", cmap=SEQ,
              norm=LogNorm(0.01, 5), label="Stand-replacing loss, % of canopy per year (log scale)",
              ticks=[0.01, 0.03, 0.1, 0.3, 1, 3], extend="both"),
    "b": dict(title="b  Present forest burned fraction (GFED5, 2001–2020)", cmap=SEQ,
              norm=LogNorm(0.01, 30), label="Burned area, % of canopy per year (log scale)",
              ticks=[0.01, 0.1, 1, 10], extend="both"),
    "c": dict(title="c  Fire hazard multiplier, SSP3-7.0, 2071–2100 (ISIMIP3b, median of 27)", cmap=DIV,
              norm=LogNorm(1 / 3, 3), label="Burned fraction relative to 1985–2014 (1 = no change)",
              ticks=[1 / 3, 0.5, 1, 2, 3], ticklabels=["0.33", "0.5", "1", "2", "3"], extend="both"),
    "d": dict(title="d  Drought-disturbance multiplier, SSP2-4.5, 2071–2100 (CMIP6, 14 models)", cmap=DIV,
              norm=LogNorm(1 / 4, 4), label="Frequency of soil-moisture drought relative to 1985–2014",
              ticks=[0.25, 0.5, 1, 2, 4], ticklabels=["0.25", "0.5", "1", "2", "4"], extend="both"),
    "e": dict(title="e  Probability of forest conversion, 2015–2100 (LUH2 SSP2-4.5, uncalibrated)", cmap=SEQ,
              norm=LogNorm(0.5, 100), label="Probability that forest in the cell is converted, % (log scale)",
              ticks=[0.5, 1, 3, 10, 30, 100], extend="min"),
    "f": dict(title="f  Same as d, but by SPEI-12 (FAO-56 Penman–Monteith, 24 models)", cmap=DIV,
              norm=LogNorm(1 / 4, 4), label="Frequency of severe drought (SPEI-12 ≤ −1.5) relative to 1985–2014",
              ticks=[0.25, 0.5, 1, 2, 4], ticklabels=["0.25", "0.5", "1", "2", "4"], extend="both"),
}


def main():
    D = data_panels()
    lines = borders()
    landm = land_mask()
    fig, axs = plt.subplots(3, 2, figsize=(12.5, 11.2), facecolor=SURF)
    for ax, k in zip(axs.ravel(), "abcdef"):
        s = SPECS[k]
        panel(ax, *D[k], s["cmap"], s["norm"], s["title"], lines, landm, s["label"], s.get("ticks"), s.get("ticklabels"), s.get("extend", "neither"))
    fig.text(0.5, 0.006, "Forest cells: tree cover > 10% in 2000 (Hansen et al.). Grey: land without forest or without data. "
             "Multipliers apply to the present-day hazard of the same mechanism.", ha="center", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.015, 1, 1), h_pad=1.2, w_pad=1.0)
    fig.savefig("out/fig/global_maps.png", dpi=220, facecolor=SURF)
    for k in "abcdef":
        f1, ax = plt.subplots(figsize=(7.2, 4.0), facecolor=SURF)
        s = SPECS[k]
        panel(ax, *D[k], s["cmap"], s["norm"], s["title"], lines, landm, s["label"], s.get("ticks"), s.get("ticklabels"), s.get("extend", "neither"))
        f1.tight_layout()
        f1.savefig(f"out/fig/global_map_{k}.png", dpi=220, facecolor=SURF)
        plt.close(f1)
    print("saved out/fig/global_maps.png")


if __name__ == "__main__":
    main()
