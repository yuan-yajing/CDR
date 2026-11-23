"""Extended Data Figure 1 - Present-day forest hazards, their projected multipliers and land-use conversion.
a  stand-replacing natural disturbance (GFC loss attributed to wildfire and other natural disturbance, 2001-2022, 1/6 deg)
b  burned area in the forest classes of GFED5, 2001-2020, 0.25 deg
c  multiplier of the forest burned fraction, SSP3-7.0, 2071-2100 / 1985-2014 (ISIMIP3b, median of 27 combinations)
d  multiplier of the frequency of soil-moisture drought, SSP2-4.5, 2071-2100 (CMIP6, median of 14 models)
e  probability of forest conversion 2015-2100, LUH2 SSP2-4.5, before calibration
f  as d, from the frequency of SPEI-12 <= -1.5 (24 CMIP6 models)
Same content as fig_global_maps.py (data loaded through scripts 59 and 74, as there); style from fig_ms_style.
Inputs: out/wu/gee_global_8km.nc (59), GFED5 cache (74), out/wu/isimip_fire_multiplier.npz,
out/wu/drought_disturbance_multiplier.npz, out/wu/cmip6_spei_ensemble.npz, out/wu/luh2_ssp_hazard.npz,
../effis/gisco/CNTR_RG_10M_2020_4326.geojson (land and borders)
The world-map helpers (world, base_map, trunc, frame) are reused by fig_ed_2.py - fig_ed_4.py.
"""
import importlib.util as ilu
import numpy as np
import pyogrio
import shapely
from matplotlib.colors import LogNorm, ListedColormap
from matplotlib.collections import PolyCollection, LineCollection
from matplotlib.ticker import NullLocator
import fig_ms_style as S
plt = S.plt

EXT = (-180, 180, -56, 78)


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def trunc(cmap, lo=0.0, hi=1.0, n=256):
    """Colour map restricted to [lo, hi] of its range (keeps the monotonic lightness)."""
    return ListedColormap(cmap(np.linspace(lo, hi, n)), name=f"{cmap.name}_{lo:g}_{hi:g}")


def world(tol=0.12, min_area=0.02):
    """Country polygons (exterior rings) of GISCO 2020, simplified for a page-width world map."""
    _, _, wkb, _ = pyogrio.raw.read("../effis/gisco/CNTR_RG_10M_2020_4326.geojson", columns=["CNTR_ID"])
    out = []
    for g in shapely.from_wkb(wkb):
        for p in getattr(g, "geoms", [g]):
            if p.geom_type != "Polygon" or p.area < min_area:
                continue
            q = p.simplify(tol)
            if not q.is_empty:
                out.append(np.asarray(q.exterior.coords))
    return out


def base_map(ax, polys, ext=EXT, borders=True, land=S.LAND):
    """Light land background (raster layer) and thin country borders (vector) on an equal-aspect lon-lat frame."""
    ax.add_collection(PolyCollection(polys, facecolor=land, edgecolor="none", zorder=0, rasterized=True))
    if borders:
        ax.add_collection(LineCollection(polys, colors=S.BORDER, linewidths=0.18, zorder=4))
    frame(ax, ext)


def frame(ax, ext=EXT):
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_visible(True); s_.set_linewidth(0.4); s_.set_edgecolor(S.AXIS)


def raster(ax, data, lat, lon, cmap, norm):
    d = abs(lat[1] - lat[0])
    img = data if lat[0] > lat[-1] else data[::-1]
    lo = norm.vmin * 0.5                               # forest cells below the scale take the lowest colour
    img = np.where(np.isfinite(img), np.maximum(img, lo), np.nan)
    return ax.imshow(img, extent=(lon.min() - d / 2, lon.max() + d / 2, lat.min() - d / 2, lat.max() + d / 2),
                     cmap=cmap, norm=norm, origin="upper", interpolation="nearest", zorder=1)


def data_panels():
    """As fig_global_maps.data_panels (same files, same fields, same forest masks)."""
    m59 = _load("m59", "59_global_correlation.py")
    rate, lat6, lon6, _, forest6, _ = m59.load(2)
    with np.errstate(all="ignore"):
        a = np.where(forest6, np.nanmean(rate, 0) * 100, np.nan)
    m74 = _load("m74", "74_fire_gfed5.py")
    G = m74.load_all()
    lat25 = 89.875 - 0.25 * np.arange(720)
    lon25 = -179.875 + 0.25 * np.arange(1440)
    with np.errstate(all="ignore"):
        b = np.where(G["forest"], np.nanmean(G["rate"], 0) * 100, np.nan)
    zi = np.load("out/wu/isimip_fire_multiplier.npz")
    c = np.where(zi["forest"], zi["ssp370_far_median"], np.nan)
    zd = np.load("out/wu/drought_disturbance_multiplier.npz")
    d = np.where(zd["forest"], zd["ssp245_far_median"], np.nan)
    zs = np.load("out/wu/cmip6_spei_ensemble.npz")
    with np.errstate(all="ignore"):
        f = np.where(zd["forest"], zs["f15"][1, 1] / zs["ref_f15"], np.nan)    # SSP2-4.5, 2071-2100, grid of d
    zl = np.load("out/wu/luh2_ssp_hazard.npz")
    e = zl["SSP245_P_raw"] * 100
    return dict(a=(a, lat6, lon6), b=(b, lat25, lon25), c=(c, zi["lat"], zi["lon"]), d=(d, zd["lat"], zd["lon"]),
                e=(e, lat25, lon25), f=(f, zd["lat"], zd["lon"]))


SEQ_M = trunc(S.SEQ, 0.1, 1.0)
SEQ2_M = trunc(S.SEQ2, 0.08, 1.0)
DIV_M = S.DIV_BW.reversed()            # increase of the hazard = darker, as for the hazards of a and b
MULT_T = ([0.25, 0.5, 1, 2, 4], ["0.25", "0.5", "1", "2", "4"])
SPECS = {
    "a": dict(cmap=SEQ_M, norm=LogNorm(0.01, 5), ticks=([0.01, 0.03, 0.1, 0.3, 1, 3], None), extend="both",
              label="Stand-replacing natural loss (% of canopy yr$^{-1}$)"),
    "b": dict(cmap=SEQ_M, norm=LogNorm(0.01, 30), ticks=([0.01, 0.1, 1, 10], None), extend="both",
              label="Burned area of forest (% of canopy yr$^{-1}$)"),
    "c": dict(cmap=DIV_M, norm=LogNorm(1 / 3, 3), ticks=([1 / 3, 0.5, 1, 2, 3], ["0.33", "0.5", "1", "2", "3"]),
              extend="both", label="Fire multiplier (burned fraction, 2071–2100 / 1985–2014)"),
    "d": dict(cmap=DIV_M, norm=LogNorm(1 / 4, 4), ticks=MULT_T, extend="both",
              label="Drought multiplier (soil-moisture drought frequency)"),
    "e": dict(cmap=SEQ2_M, norm=LogNorm(0.5, 100), ticks=([0.5, 1, 3, 10, 30, 100], ["0.5", "1", "3", "10", "30", "100"]),
              extend="min", label="Probability of forest conversion, 2015–2100 (%)"),
    "f": dict(cmap=DIV_M, norm=LogNorm(1 / 4, 4), ticks=MULT_T, extend="both",
              label="Drought multiplier (SPEI-12 ≤ −1.5 frequency)"),
}


def main():
    D = data_panels()
    polys = world()
    mw, mh = 85.0, 85.0 * (EXT[3] - EXT[2]) / (EXT[1] - EXT[0])
    xs, top, row = (4.0, 95.0), 4.5, mh + 16.5
    H = top + 3 * row - 3.0
    fig = plt.figure(figsize=(S.W2, H * S.MM))
    box = lambda x, y, w, h: [x / 183.0, 1 - (y + h) / H, w / 183.0, h / H]
    for n, k in enumerate("abcdef"):
        s = SPECS[k]
        x0, y0 = xs[n % 2], top + (n // 2) * row
        ax = fig.add_axes(box(x0, y0, mw, mh))
        base_map(ax, polys)
        im = raster(ax, *D[k], s["cmap"], s["norm"])
        S.label(ax, k, x=-0.045, y=1.0)
        cax = fig.add_axes(box(x0 + 0.17 * mw, y0 + mh + 2.6, 0.66 * mw, 1.8))
        cb = S.colorbar(fig, im, cax, s["label"], extend=s["extend"], extendfrac=0.03)
        t, tl = s["ticks"]
        cb.set_ticks(t)
        cb.set_ticklabels(tl if tl is not None else [f"{v:g}" for v in t])
        cb.ax.xaxis.set_minor_locator(NullLocator())
        cb.ax.xaxis.labelpad = 1.5
    S.save(fig, "ED_Fig1", raster=True)


if __name__ == "__main__":
    main()
