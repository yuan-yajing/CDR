"""Extended Data Figure 11 - Spatial pattern of the burned area behind the retrospective buffer test (maps of
res_10d_retro_california and res_10e_retro_australia; the analysis panels are in main Figure 5).
Rows: California (CAL FIRE perimeters, all land, 10 km cells; training 2000-2009, test 2010-2024, largest year 2020)
and Australia (Geoscience Australia bushfire extents, forest cells of 16 km outside the Northern Territory; fire years
from July; training 1990-1999, test 2000-2023, largest fire year 2019-20).
a, e  mean annual burned share of each cell over the training period
b, f  the same over the test period
c, g  test minus training (percentage points per year; clipped to -2 ... 5)
d, h  burned share in the largest test year
Inputs: out/ca_burn_1km_10km.npz and census state boundary (fig_retro_maps.ca_grid), out/au_frac_bushfire_all.npz,
out/au_nafi_annual_16km.npz, out/wu/gee_global_8km.nc, ../spei/spei12.nc (fig_retro_maps.au_grid, script 80)
"""
import importlib.util as ilu
import numpy as np
from matplotlib.colors import LogNorm, TwoSlopeNorm, ListedColormap, LinearSegmentedColormap
import fig_ms_style as S
plt = S.plt
MM = S.MM
FW, FH = 183.0, 113.0
ZERO = "#d0d0d0"                       # cells of the record with no burned area
SEQ_T = LinearSegmentedColormap.from_list("seq_t", S.SEQ(np.linspace(0.2, 1.0, 256)))
SEQ2_T = LinearSegmentedColormap.from_list("seq2_t", S.SEQ2(np.linspace(0.18, 1.0, 256)))
DIV = S.DIV_BW.reversed()              # increases dark, decreases light, no change mid grey


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def rows(FM):
    cf, cland, cext, st = FM.ca_grid()
    yrs = FM.CA_YEARS
    ca = dict(name="California", tr=cf[yrs <= 2009].mean(0) * 100, te=cf[yrs >= 2010].mean(0) * 100,
              big=cf[yrs == 2020][0] * 100, mask=cland, bg=cland.astype(int) * 2, ext=cext, outline=st,
              per=("Training\n2000–2009", "Test\n2010–2024", "Test minus\ntraining", "Largest year\n2020"))
    af, ay, aforest, aland, aext = FM.au_grid()
    au = dict(name="Australia", tr=af[(ay >= 1990) & (ay <= 1999)].mean(0) * 100,
              te=af[(ay >= 2000) & (ay <= 2023)].mean(0) * 100, big=af[ay == 2019][0] * 100, mask=aforest,
              bg=aland.astype(int) + aforest.astype(int), ext=aext, outline=None,
              per=("Training\n1990–1999", "Test\n2000–2023", "Test minus\ntraining", "Largest year\n2019–20"))
    return ca, au


def panel(ax, val, R, norm, cmap):
    bg = np.where(R["bg"] > 0, R["bg"], np.nan)
    ax.imshow(bg, extent=R["ext"], cmap=ListedColormap([S.LAND, ZERO]), vmin=1, vmax=2, interpolation="nearest", zorder=0)
    im = ax.imshow(val, extent=R["ext"], cmap=cmap, norm=norm, interpolation="nearest", zorder=1)
    if R["outline"] is not None:
        o = R["outline"]
        for g in (o.geoms if o.geom_type == "MultiPolygon" else [o]):
            x, y = g.exterior.xy
            ax.plot(x, y, color=S.BORDER, lw=0.35, zorder=2)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def main():
    with plt.rc_context():                         # fig_retro_maps imports the old style; keep fig_ms_style settings
        FM = _load("fm", "fig_retro_maps.py")
    R2 = rows(FM)
    fig = plt.figure(figsize=(FW * MM, FH * MM))
    w, g, left = 43.0, 1.5, 6.5
    n_rate, n_big, n_diff = LogNorm(0.01, 20), LogNorm(0.1, 100), TwoSlopeNorm(0.0, -2.0, 5.0)
    top = FH - 4.0
    ims = {}
    for r, R in enumerate(R2):
        x0, x1, y0, y1 = R["ext"]
        h = w * (y1 - y0) / (x1 - x0)
        bottom = top - h
        m = R["mask"]
        pos = lambda a: np.where(m & (a > 0), a, np.nan)
        vals = (pos(R["tr"]), pos(R["te"]), np.where(m, np.clip(R["te"] - R["tr"], -2, 5), np.nan), pos(R["big"]))
        spec = ((n_rate, SEQ_T, "rate"), (n_rate, SEQ_T, "rate"), (n_diff, DIV, "diff"), (n_big, SEQ2_T, "big"))
        for k, (v, (nm, cm, key)) in enumerate(zip(vals, spec)):
            ax = fig.add_axes([(left + k * (w + g)) / FW, bottom / FH, w / FW, h / FH])
            ims[key] = panel(ax, v, R, nm, cm)
            ax.text(0.02, 0.02, R["per"][k], transform=ax.transAxes, ha="left", va="bottom", fontsize=5.8,
                    color=S.INK2, linespacing=1.15)
            S.label(ax, "abcdefgh"[4 * r + k], x=0.0, y=1.0)
        fig.text(2.0 / FW, (bottom + h / 2) / FH, R["name"], rotation=90, ha="left", va="center", fontsize=6.5, color=S.INK)
        mt, me = np.nanmean(np.where(m, R["tr"], np.nan)), np.nanmean(np.where(m, R["te"], np.nan))
        print(R["name"], f"mean over cells {mt:.2f} -> {me:.2f} % per year; cells {int(m.sum())};",
              f"share of diff clipped: {np.mean(np.abs(np.clip(R['te'] - R['tr'], -2, 5) - (R['te'] - R['tr']))[m] > 0):.3f}")
        top = bottom - 5.0
    yb = top + 5.0 - 4.5 - 2.0
    cbs = (("rate", left + 5, 2 * w + g - 10, "Mean burned area (% of cell per year)", [0.01, 0.1, 1, 10],
            ["0.01", "0.1", "1", "10"], "both"),
           ("diff", left + 2 * (w + g) + 3, w - 6, "Test minus training\n(percentage points per year)",
            [-2, -1, 0, 1, 2, 3, 4, 5], None, "both"),
           ("big", left + 3 * (w + g) + 3, w - 6, "Burned area in the largest year\n(% of cell)", [0.1, 1, 10, 100],
            ["0.1", "1", "10", "100"], "min"))
    for key, x, ww, lab, ticks, tl, ext in cbs:
        cax = fig.add_axes([x / FW, yb / FH, ww / FW, 2.0 / FH])
        cb = S.colorbar(fig, ims[key], cax, lab, extend=ext)
        cb.set_ticks(ticks)
        if tl:
            cb.set_ticklabels(tl)
        cb.ax.minorticks_off()
    S.save(fig, "ED_Fig11", raster=True)


if __name__ == "__main__":
    main()
