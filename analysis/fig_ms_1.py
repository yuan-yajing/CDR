"""Manuscript Figure 1 - Reversal hazard and its spatial, tail-dependent structure.
a  century reversal probability of the pilot cells (Cox model with the LANDFIRE floor, SSP3-7.0)
b  correlation of annual event indicators (loss >= 1 % of canopy) against distance: observed (pairs binned by
   distance, bootstrap 95 % intervals over pairs) and implied by the fitted t (nu = 3) and Gaussian copulas
c  pairwise composite log-likelihood profile over nu (relative to the maximum) and the year-bootstrap choice of nu
d  latent-scale diversification floor 1/rho_bar(D) by continental region (main event definition) with the range
   over event thresholds (0.1 %, 5 %) and record periods (2001-2014, 2015-2022)
Inputs: out/wu/tail_dependence_pilot.npz (130), out/wu/floor_robustness.csv (134), pilot model (90)
"""
import importlib.util as ilu
import numpy as np
import pandas as pd
import pyogrio
import shapely
from matplotlib.colors import Normalize
from scipy.stats import t as tdist, norm
import fig_ms_style as S
plt = S.plt


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def state_lines():
    meta, _, wkb, f = pyogrio.raw.read("../protocols/inputs/census/cb_2023_us_county_500k.shp", columns=["STUSPS"])
    st, g = f[0], shapely.from_wkb(wkb)
    out = []
    for s in ("CA", "OR", "WA", "NV", "ID"):
        u = shapely.union_all(g[st == s]).simplify(0.01)
        for p in getattr(u, "geoms", [u]):
            x, y = p.exterior.xy
            out.append((s in ("CA", "OR", "WA"), np.asarray(x), np.asarray(y)))
    return out


def grid(lat, lon, v):
    la0, lo0 = lat.max(), lon.min()
    i = np.rint((la0 - lat) * 6).astype(int)
    j = np.rint((lon - lo0) * 6).astype(int)
    G = np.full((i.max() + 1, j.max() + 1), np.nan)
    G[i, j] = v
    return G, (lo0 - 1 / 12, lo0 + j.max() / 6 + 1 / 12, la0 - i.max() / 6 - 1 / 12, la0 + 1 / 12)


CLASSES = [(15, 30), (30, 60), (60, 120), (120, 250), (250, 500), (500, 1000), (1000, 1500)]


def indicator_corr(m130, z, c, cat, D):
    I, J, B = m130.sample_pairs(D, np.random.default_rng(130))
    d = D[I, J]
    q = m130.margins(cat, c["state"])
    E = (cat >= 2).astype(float)
    Ei, Ej = E[:, I], E[:, J]
    ok = (Ei.std(0) > 0) & (Ej.std(0) > 0)
    obs_r = np.full(len(I), np.nan)
    a, b = Ei[:, ok] - Ei[:, ok].mean(0), Ej[:, ok] - Ej[:, ok].mean(0)
    obs_r[ok] = (a * b).mean(0) / (a.std(0) * b.std(0))
    mid, ob, lo, hi, mod = [], [], [], [], {}
    rng = np.random.default_rng(1)
    for c0, c1 in CLASSES:
        mk = np.flatnonzero((d >= c0) & (d < c1) & np.isfinite(obs_r))
        mid.append(np.sqrt(c0 * c1))
        v = obs_r[mk]
        bs = [rng.choice(v, len(v)).mean() for _ in range(400)]
        ob.append(v.mean()); lo.append(np.quantile(bs, 0.025)); hi.append(np.quantile(bs, 0.975))
    for nu in (3.0, np.inf):
        k = int(np.flatnonzero((z["nus"] == nu) | (np.isinf(z["nus"]) & np.isinf(nu)))[0])
        r, _ = m130.rho_of(z["theta"][k], d)
        p1, p2 = q[1, I], q[1, J]
        qu = (lambda u: tdist.ppf(u, nu)) if np.isfinite(nu) else norm.ppf
        P00 = m130.biv_cdf(qu(1 - p1), qu(1 - p2), np.clip(r, 0, 0.995), nu)
        P11 = P00 - (1 - p1) - (1 - p2) + 1
        cr = (P11 - p1 * p2) / np.sqrt(p1 * (1 - p1) * p2 * (1 - p2))
        mod[nu] = [cr[(d >= c0) & (d < c1)].mean() for c0, c1 in CLASSES]
    return np.array(mid), np.array(ob), np.array(lo), np.array(hi), mod


def main():
    m90 = _load("m90", "90_plan_portfolio_west.py")
    m130 = _load("m130", "130_tail_dependence.py")
    md = m90.Model("ssp370", 1.0)
    c = md.c
    z = np.load("out/wu/tail_dependence_pilot.npz")
    _, cat, gd = m130.cells_and_categories()
    D = gd(c["lat"], c["lon"])
    mid, ob, lo, hi, mod = indicator_corr(m130, z, c, cat, D)
    fr = pd.read_csv("out/wu/floor_robustness.csv")

    fig = plt.figure(figsize=(S.W2, 98 * S.MM))
    gsp = fig.add_gridspec(2, 3, width_ratios=(0.82, 1, 1), height_ratios=(1, 1), wspace=0.42, hspace=0.62,
                           left=0.035, right=0.99, top=0.95, bottom=0.15)
    # a: map
    ax = fig.add_subplot(gsp[:, 0])
    G, ext = grid(c["lat"], c["lon"], md.p)
    im = ax.imshow(G, extent=ext, cmap=S.SEQ, norm=Normalize(0, 1), origin="upper", interpolation="nearest", zorder=1)
    for main_, x, y in state_lines():
        ax.plot(x, y, color=S.INK2 if main_ else S.AXIS, lw=0.45 if main_ else 0.3, zorder=2)
    ax.set_xlim(-125, -116.3); ax.set_ylim(32.4, 49.1); ax.set_aspect(1 / np.cos(np.deg2rad(41)))
    ax.set_xticks([-124, -120]); ax.set_xticklabels(["124° W", "120° W"])
    ax.set_yticks([34, 38, 42, 46]); ax.set_yticklabels([f"{v}° N" for v in (34, 38, 42, 46)])
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(True)
    for nm, (x, y) in {"CA": (-120.6, 37.0), "OR": (-121.0, 43.6), "WA": (-120.6, 47.4)}.items():
        ax.text(x, y, nm, fontsize=6, color=S.INK2, ha="center", va="center", zorder=3,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    S.label(ax, "a", x=-0.12, y=1.01)
    fig.canvas.draw()
    pos = ax.get_position()
    cax = fig.add_axes([pos.x0 + 0.01, pos.y0 - 0.075, pos.width - 0.02, 0.014])
    S.colorbar(fig, im, cax, "Probability of reversal, 2021–2120")
    # b: indicator correlation vs distance
    ax = fig.add_subplot(gsp[0, 1])
    ax.fill_between(mid, lo, hi, color=S.GREYS[3], lw=0, zorder=1)
    ax.plot(mid, ob, color=S.INK, marker="o", ms=3, lw=0.9, label="Observed (95% interval)", zorder=3)
    ax.plot(mid, mod[3.0], color=S.CAT[1], marker="s", ms=2.8, lw=1.0, ls=S.DASH[0], label="$t$ copula, 3 degrees of freedom", zorder=4)
    ax.plot(mid, mod[np.inf], color=S.CAT[0], marker="^", ms=3, lw=1.0, ls=S.DASH[1], label="Gaussian copula", zorder=4)
    ax.set_xscale("log"); ax.set_xlim(18, 1300)
    ax.set_xticks([20, 50, 100, 200, 500, 1000]); ax.set_xticklabels(["20", "50", "100", "200", "500", "1,000"])
    ax.set_ylim(-0.01, 0.42)
    ax.set_xlabel("Distance between cells (km)"); ax.set_ylabel("Correlation of annual events")
    ax.legend(loc="upper right", fontsize=5.8)
    S.label(ax, "b")
    # c: CL profile
    ax = fig.add_subplot(gsp[0, 2])
    nus = z["nus"]
    xv = np.where(np.isinf(nus), 100.0, nus)
    dl = z["logcl"] - z["logcl"].max()
    ax.plot(xv[:-1], dl[:-1], color=S.INK, marker="o", ms=3, lw=0.9, zorder=3)
    ax.plot([xv[-2], xv[-1]], [dl[-2], dl[-1]], color=S.INK, lw=0.9, ls=(0, (1.2, 1.4)), zorder=3)
    ax.plot(xv[-1:], dl[-1:], color=S.INK, marker="o", ms=3, mfc="white", zorder=4)
    vals, cnts = np.unique(z["nu_boot"], return_counts=True)
    boot_txt = "Year bootstrap (60 replicates):\n" + "\n".join(
        f"  {('∞' if np.isinf(v) else f'{v:g}')} degrees of freedom chosen {n_} times" for v, n_ in zip(vals, cnts))
    ax.set_xscale("log"); ax.set_xticks([2, 3, 4, 6, 10, 20, 40, 100]); ax.set_xticklabels(["2", "3", "4", "6", "10", "20", "40", "∞"])
    ax.set_xlim(1.8, 130); ax.set_ylim(dl.min() * 1.12, 40)
    ax.set_xlabel("Degrees of freedom of the $t$ copula"); ax.set_ylabel("Composite log-likelihood\nrelative to maximum")
    ax.text(0.04, 0.05, boot_txt, transform=ax.transAxes, ha="left", va="bottom", fontsize=5.6, color=S.INK2, linespacing=1.25)
    S.label(ax, "c")
    # d: footprint floor
    ax = fig.add_subplot(gsp[1, 1:])
    R = np.array([100, 250, 500, 1000, 2000])
    regs = ["North America", "Europe", "Northern Asia", "South America", "Oceania"]
    for k, rg in enumerate(regs):
        sub = fr[fr.region == rg]
        mainv = sub[sub.variant == "thr 1% (main)"][[f"floor_{r}" for r in R]].values[0]
        allv = sub[[f"floor_{r}" for r in R]].values
        st = S.style_series(k)
        off = 1 + 0.035 * (k - 2)
        ax.vlines(R * off, allv.min(0), allv.max(0), color=st["color"], lw=0.7, alpha=0.6, zorder=2)
        ax.plot(R * off, mainv, color=st["color"], ls=st["linestyle"], marker=st["marker"], ms=3, lw=1.0, label=rg, zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(R); ax.set_xticklabels(["100", "250", "500", "1,000", "2,000"])
    ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
    ax.set_xlabel("Radius of the portfolio footprint, $D$ (km)")
    ax.set_ylabel("Diversification floor, $1/\\bar\\rho(D)$")
    ax.legend(ncol=3, loc="upper left", fontsize=5.8, columnspacing=1.2)
    ax.set_ylim(1, 90)
    S.label(ax, "d", x=-0.075)
    S.save(fig, "Fig1", raster=True)


if __name__ == "__main__":
    main()
