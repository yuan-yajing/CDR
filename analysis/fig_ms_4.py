"""Manuscript Figure 4 - Pricing reversal risk moves the portfolio towards durable measures.
a, b  least-cost two-measure portfolio (afforestation, soil carbon) under the CVaR cap, t copula (main): deployment
      of afforestation and of soil carbon by cell (units per cell, 0-1)
c     shares of the cooling delivered by the six measures of the base framework, with and without reversal risk
      (IPCC midpoint costs, base-framework capacities and gamma = 1.6)
d     afforestation share across the 96-member uncertainty ensemble (costs, capacities, gamma, dependence, shared
      climate response), with and without reversal risk; lines join the two solutions of each member
e     rank correlation of the afforestation share (with reversal risk) with the sampled parameters
Inputs: out/wu/pilot_metrics.npz (132), out/wu/ensemble.npz (137), pilot model (90), six-measure solver (112)
"""
import importlib.util as ilu
import numpy as np
from matplotlib.colors import Normalize
from scipy.stats import spearmanr
import fig_ms_style as S
plt = S.plt


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


MEAS = [("forest", "Afforestation"), ("soil", "Soil carbon"), ("biochar", "Biochar"), ("wood", "Wood products"),
        ("beccs", "BECCS"), ("daccs", "DACCS")]
PAR = [("c_forest", "Afforestation cost"), ("c_beccs", "BECCS cost"), ("c_daccs", "DACCS cost"), ("c_biochar", "Biochar cost"),
       ("c_wood", "Wood-products cost"), ("c_soil", "Soil-carbon cost"), ("capmul", "Durable-measure capacity"),
       ("gamma", "Cost convexity $\\gamma$"), ("sf", "Shared fire response $\\sigma$"), ("so", "Shared other response $\\sigma$"),
       ("nu", "Copula degrees of freedom"), ("phi", "Persistence $\phi$")]


def main():
    m1 = _load("m1", "fig_ms_1.py")
    m90 = _load("m90", "90_plan_portfolio_west.py")
    m112 = _load("m112", "112_six_measures.py")
    md = m90.Model("ssp370", 1.0)
    c = md.c
    z = np.load("out/wu/pilot_metrics.npz")
    e = np.load("out/wu/ensemble.npz")
    from scipy.cluster.vq import kmeans2
    xy = np.c_[c["lat"], c["lon"] * np.cos(np.deg2rad(c["lat"]))]
    _, lab = kmeans2(xy, 12, minit="++", seed=96)
    T = np.load("out/wu/engine_t_phi0.npz")["T"]
    H = m90.H
    Lc = np.where(T < H, md.dl[np.minimum(T, H - 1)], 0.0)
    r_risk = m112.solve(md, Lc, m112.COST_IPCC, labels=lab)
    r_none = m112.solve(md, Lc, m112.COST_IPCC, labels=lab, risk=False)
    lines = m1.state_lines()

    fig = plt.figure(figsize=(S.W2, 105 * S.MM))
    boxes = ([0.01, 0.17, 0.205, 0.76], [0.225, 0.17, 0.205, 0.76])
    for k, (key, v, title) in enumerate((("a", z["t_phi0_o2_uf"], "Afforestation"), ("b", z["t_phi0_o2_us"], "Soil carbon"))):
        ax = fig.add_axes(boxes[k])
        G, ext = m1.grid(c["lat"], c["lon"], v)
        im = ax.imshow(G, extent=ext, cmap=S.SEQ2, norm=Normalize(0, 1), origin="upper", interpolation="nearest", zorder=1)
        for main_, x, y in lines:
            ax.plot(x, y, color=S.INK2 if main_ else S.AXIS, lw=0.4 if main_ else 0.3, zorder=2)
        ax.set_xlim(-125, -116.3); ax.set_ylim(32.4, 49.1); ax.set_aspect(1 / np.cos(np.deg2rad(41)))
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(True)
        ax.text(0.5, 1.01, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=6.5)
        S.label(ax, key, x=-0.05, y=1.06)
    fig.canvas.draw()
    p0, p1 = fig.axes[0].get_position(), fig.axes[1].get_position()
    cax = fig.add_axes([p0.x0 + 0.01, p0.y0 - 0.075, p1.x1 - p0.x0 - 0.02, 0.016])
    S.colorbar(fig, im, cax, "Deployment (units per cell)")
    # c shares
    ax = fig.add_axes([0.6, 0.68, 0.385, 0.2])
    cols = [S.CAT[1], S.CAT[3], S.GREYS[1], S.CAT[2], S.CAT[0], S.CAT[5]]
    hatches = ["", "////", "", "....", "", "xxxx"]
    for y, (r, nm) in enumerate(((r_risk, "With reversal risk"), (r_none, "Without reversal risk"))):
        x0 = 0.0
        for (key, lab_), col, hz in zip(MEAS, cols, hatches):
            w = 100 * r["share"].get(key, 0.0)
            ax.barh(y, w, left=x0, color=col, edgecolor="white", lw=0.6, hatch=hz, height=0.62)
            if w >= 6:
                ax.text(x0 + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=5.6, color=S.INK,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))
            x0 += w
    ax.set_yticks([0, 1]); ax.set_yticklabels(["With reversal risk", "Without reversal risk"])
    ax.set_xlim(0, 100); ax.set_xlabel("Share of cooling delivered (%)")
    ax.invert_yaxis()
    from matplotlib.patches import Patch
    ax.legend([Patch(facecolor=cc, hatch=h, edgecolor="white") for cc, h in zip(cols, hatches)], [l for _, l in MEAS],
              loc="lower left", bbox_to_anchor=(-0.44, 1.02), ncol=6, fontsize=5.6, columnspacing=0.6, handlelength=1.2,
              handletextpad=0.4, borderaxespad=0.0)
    ax.tick_params(axis="y", length=0)
    S.label(ax, "c", x=-0.33, y=1.32)
    # d ensemble shares
    ax = fig.add_axes([0.545, 0.13, 0.14, 0.42])
    a, b = 100 * e["share_forest_norisk"], 100 * e["share_forest_risk"]
    ok = np.isfinite(a) & np.isfinite(b)
    for ai, bi in zip(a[ok], b[ok]):
        ax.plot([0, 1], [ai, bi], color=S.GREYS[3], lw=0.4, zorder=1)
    rng = np.random.default_rng(4)
    ax.scatter(np.zeros(ok.sum()) + rng.uniform(-0.05, 0.05, ok.sum()), a[ok], s=5, color=S.GREYS[1], zorder=2, lw=0)
    ax.scatter(np.ones(ok.sum()) + rng.uniform(-0.05, 0.05, ok.sum()), b[ok], s=5, color=S.CAT[1], zorder=2, lw=0)
    for x, v, col in ((0, a[ok], S.INK), (1, b[ok], S.CAT[1])):
        q = np.quantile(v, [0.05, 0.5, 0.95])
        ax.plot([x + 0.16] * 2, [q[0], q[2]], color=col, lw=1.0)
        ax.plot(x + 0.16, q[1], "o", color=col, ms=3.2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Without\nreversal risk", "With\nreversal risk"])
    ax.set_xlim(-0.35, 1.4); ax.set_ylabel("Afforestation share of cooling (%)")
    S.label(ax, "d", x=-0.5, y=1.06)
    # e rank correlations
    ax = fig.add_axes([0.86, 0.13, 0.125, 0.42])
    rho = []
    for k, (key, lab_) in enumerate(PAR):
        x = np.where(np.isinf(e[key]), 100.0, e[key])
        mk = ok & np.isfinite(x)
        rho.append(spearmanr(x[mk], b[mk])[0] if np.ptp(x[mk]) > 0 else 0.0)
    order = np.argsort(np.abs(rho))
    ax.barh(np.arange(len(PAR)), np.array(rho)[order], color=[S.CAT[0] if v > 0 else S.CAT[1] for v in np.array(rho)[order]], height=0.6)
    ax.set_yticks(np.arange(len(PAR))); ax.set_yticklabels([PAR[i][1] for i in order], fontsize=5.6)
    ax.axvline(0, color=S.INK, lw=0.5)
    ax.set_xlim(-1, 1); ax.set_xlabel("Rank correlation with\nafforestation share")
    ax.tick_params(axis="y", length=0)
    S.label(ax, "e", x=-1.2, y=1.06)
    S.save(fig, "Fig4", raster=True)


if __name__ == "__main__":
    main()
