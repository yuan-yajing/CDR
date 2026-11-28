"""Supplementary Figure 2 - Spatial pattern of the burned area behind the retrospective buffer test: the figure of
fig_ed_11.py with a third row for the forest cells of the five Mediterranean countries (fig_ed_11.py unchanged).
Rows: California and Australia as in fig_ed_11; Mediterranean: EFFIS perimeters of at least 30 ha, all burned area
inside the 1/6-degree forest cells (tree cover above 10 % in 2000) of Portugal, Spain, France, Italy and Greece;
training 2000-2009, test 2010-2025, largest test year 2017 (scripts 155, 154).
a, e, i  mean annual burned share of each cell over the training period
b, f, j  the same over the test period
c, g, k  test minus training (percentage points per year; clipped to -2 ... 5)
d, h, l  burned share in the largest test year
Inputs: those of fig_ed_11; out/wu/effis_med_16km_2000_2025.npz; ../effis/gisco/CNTR_RG_10M_2020_4326.geojson
Output: <MS_FIG_DIR>/SI_Fig2.{pdf,png}
"""
import os
import importlib.util as ilu
import numpy as np
import pyogrio
import shapely
from matplotlib.colors import LogNorm, TwoSlopeNorm
import fig_ms_style as S
plt = S.plt
MM = S.MM


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


E11 = _load("e11", "fig_ed_11.py")
FW = E11.FW
LARGEST = 2017


def med_row():
    m77 = _load("m77", "77_effis_med.py")
    G = m77.grid()
    z = np.load("out/wu/effis_med_16km_2000_2025.npz")
    b, cc, yrs = z["burn_all"].astype("float64"), z["cc"], z["years"]
    land = cc > 0
    mask = G["forest"] & land
    r = np.where(land.any(1))[0]
    c = np.where(land.any(0))[0]
    sl = (slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1))
    d = G["d"]
    ext = (G["west"] + c[0] * d, G["west"] + (c[-1] + 1) * d, G["north"] - (r[-1] + 1) * d, G["north"] - r[0] * d)
    meta, _, wkb, f = pyogrio.raw.read(m77.GISCO, columns=["CNTR_ID"])
    geoms = shapely.from_wkb(wkb)[np.isin(np.array(f[0]), m77.MED)]
    parts = [p for g in geoms for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])]
    out = shapely.MultiPolygon([p for p in parts if p.area > 0.02])     # drop islets below about 150 km2
    b = b[:, sl[0], sl[1]] * 100
    return dict(name="Mediterranean", tr=b[(yrs >= 2000) & (yrs <= 2009)].mean(0), te=b[(yrs >= 2010) & (yrs <= 2025)].mean(0),
                big=b[yrs == LARGEST][0], mask=mask[sl], bg=land[sl].astype(int) + mask[sl].astype(int), ext=ext,
                outline=out, aspect=1.0 / np.cos(np.deg2rad(0.5 * (ext[2] + ext[3]))),
                per=("Training\n2000–2009", "Test\n2010–2025", "Test minus\ntraining", f"Largest year\n{LARGEST}"))


def main():
    with plt.rc_context():
        FM = _load("fm", "fig_retro_maps.py")
    R3 = list(E11.rows(FM)) + [med_row()]
    w, g, left = 43.0, 1.5, 6.5
    hs = []
    for R in R3:
        x0, x1, y0, y1 = R["ext"]
        hs.append(w * (y1 - y0) * R.get("aspect", 1.0) / (x1 - x0))
    FH = 4.0 + sum(hs) + 5.0 * (len(R3) - 1) + 13.5
    fig = plt.figure(figsize=(FW * MM, FH * MM))
    n_rate, n_big, n_diff = LogNorm(0.01, 20), LogNorm(0.1, 100), TwoSlopeNorm(0.0, -2.0, 5.0)
    top = FH - 4.0
    ims = {}
    for r, (R, h) in enumerate(zip(R3, hs)):
        bottom = top - h
        m = R["mask"]
        pos = lambda a: np.where(m & (a > 0), a, np.nan)
        vals = (pos(R["tr"]), pos(R["te"]), np.where(m, np.clip(R["te"] - R["tr"], -2, 5), np.nan), pos(R["big"]))
        spec = ((n_rate, E11.SEQ_T, "rate"), (n_rate, E11.SEQ_T, "rate"), (n_diff, E11.DIV, "diff"), (n_big, E11.SEQ2_T, "big"))
        for k, (v, (nm, cm, key)) in enumerate(zip(vals, spec)):
            ax = fig.add_axes([(left + k * (w + g)) / FW, bottom / FH, w / FW, h / FH])
            ims[key] = E11.panel(ax, v, R, nm, cm)
            ax.set_aspect("auto")
            ax.set_xlim(R["ext"][0], R["ext"][1]); ax.set_ylim(R["ext"][2], R["ext"][3])
            tx = 0.30 if R["name"] == "Mediterranean" else 0.02          # open sea between Spain and Sardinia
            ax.text(tx, 0.02, R["per"][k], transform=ax.transAxes, ha="left", va="bottom",
                    fontsize=5.8, color=S.INK2, linespacing=1.15)
            S.label(ax, "abcdefghijkl"[4 * r + k], x=0.0, y=1.0)
        fig.text(2.0 / FW, (bottom + h / 2) / FH, R["name"], rotation=90, ha="left", va="center", fontsize=6.5, color=S.INK)
        dif = R["te"] - R["tr"]
        mt, me = np.nanmean(np.where(m, R["tr"], np.nan)), np.nanmean(np.where(m, R["te"], np.nan))
        print(R["name"], f"mean over cells {mt:.2f} -> {me:.2f} % per year; cells {int(m.sum())};",
              f"share of diff clipped: {np.mean(np.abs(np.clip(dif, -2, 5) - dif)[m] > 0):.3f}")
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
    S.save(fig, "SI_Fig2", raster=True)


if __name__ == "__main__":
    main()
