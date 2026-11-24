"""Manuscript Figure 2 - Correlated reversal inflates the tail of the aggregate loss, and adding projects inside a
footprint stops reducing it.
a  exceedance probability of the aggregate cooling loss of uniform afforestation (share of the no-reversal cooling)
b  standard deviation of the aggregate loss relative to independent cells, by dependence configuration; the main
   configuration with the 5-95 % range of the uncertainty ensemble
c  CVaR_0.95 of the loss per unit of credited removal against the number of projects M sharing a fixed credited
   removal, for footprints of radius 50 km, 250 km and the whole domain (t copula, main) and for independent cells
Inputs: out/wu/pilot_metrics.npz (132), out/wu/finite_M.npz (135), out/wu/ensemble.npz (137, optional)
"""
import os
import numpy as np
import fig_ms_style as S
plt = S.plt

CONF = [("t_phi0", "$t$, $\\phi$ = 0, shared (main)"), ("t_post", "$t$, posterior $\\phi$, shared"),
        ("t_phi0.9_ann", "$t$, $\\phi$ = 0.9, shared"), ("t_phi0_nosig", "$t$, $\\phi$ = 0, not shared"),
        ("t_phi1", "$t$, $\\phi$ = 1, shared, single draw"), ("g_phi0.9_ann", "Gaussian, $\\phi$ = 0.9, shared"),
        ("g_phi1", "Gaussian, $\\phi$ = 1, shared, single draw"), ("g_phi0", "Gaussian, $\\phi$ = 0, shared"),
        ("g_phi0_single", "Gaussian, $\\phi$ = 0, shared, single draw"),
        ("g_phi0_nosig", "Gaussian, $\\phi$ = 0, not shared"), ("indep", "Independent cells")]


def main():
    z = np.load("out/wu/pilot_metrics.npz")
    f = np.load("out/wu/finite_M.npz")
    ens = np.load("out/wu/ensemble.npz") if os.path.exists("out/wu/ensemble.npz") else None
    fig = plt.figure(figsize=(S.W2, 62 * S.MM))
    # a: exceedance curves
    ax = fig.add_axes([0.06, 0.17, 0.25, 0.76])
    binf_full = None
    show = [("indep", "Independent cells", S.GREYS[2], (0, (1.2, 1.4))), ("g_phi0", "Gaussian copula", S.CAT[0], S.DASH[1]),
            ("t_phi0", "$t$ copula (main)", S.CAT[1], "-")]
    for tag, lab, col, ls in show:
        x = np.sort(z[f"{tag}_Lc_total"])
        full = 1803 * 19.78
        x = 100 * x / full
        p = 1 - np.arange(1, len(x) + 1) / len(x)
        ax.step(x, np.maximum(p, 1 / len(x)), where="post", color=col, ls=ls, lw=1.1, label=lab)
        cv = z[f"{tag}_cool_scal"][8] * 100
        ax.axvline(cv, color=col, lw=0.6, ls=(0, (2, 2)), alpha=0.9)
    ax.plot([], [], color=S.GREYS[1], lw=0.6, ls=(0, (2, 2)), label="CVaR$_{0.95}$ of each")
    ax.set_yscale("log"); ax.set_ylim(2e-4, 1.2); ax.set_xlim(30, 85)
    ax.set_xlabel("Aggregate cooling loss (% of cooling credited)")
    ax.set_ylabel("Probability of exceedance")
    ax.legend(loc="lower left", fontsize=5.8)
    S.label(ax, "a", x=-0.24)
    # b: SD ratio dot plot
    ax = fig.add_axes([0.53, 0.17, 0.15, 0.76])
    ys = np.arange(len(CONF))[::-1]
    for y, (tag, lab) in zip(ys, CONF):
        v = z[f"{tag}_cool_scal"][2]
        col = S.CAT[1] if tag.startswith("t_") else (S.CAT[0] if tag.startswith("g_") else S.GREYS[1])
        mk = "s" if tag.startswith("t_") else ("^" if tag.startswith("g_") else "o")
        ax.plot([1, v], [y, y], color=S.GRID, lw=0.8, zorder=1)
        ax.plot(v, y, marker=mk, color=col, ms=3.4, ls="none", zorder=3)
        ax.text(v * 1.22, y, f"{v:.1f}", va="center", fontsize=5.8, color=S.INK2)
        if tag == "t_phi0" and ens is not None:
            lo, hi = np.nanquantile(ens["sd_ratio"], [0.05, 0.95])
            ax.plot([lo, hi], [y, y], color=S.CAT[1], lw=2.4, alpha=0.35, solid_capstyle="butt", zorder=2)
    ax.set_yticks(ys); ax.set_yticklabels([lab for _, lab in CONF], fontsize=5.8)
    ax.set_xscale("log"); ax.set_xlim(0.8, 40); ax.set_xticks([1, 2, 5, 10, 20]); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_xlabel("SD relative to independence")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    S.label(ax, "b", x=-1.12)
    # c: finite M
    ax = fig.add_axes([0.765, 0.17, 0.2, 0.76])
    ms = f["ms"]
    for k, (R, lab) in enumerate(((50, "50 km"), (250, "250 km"), (5000, "whole domain"))):
        for tag, col, ls in (("t_phi0", S.CAT[1], S.DASH[k]), ("indep", S.GREYS[1], S.DASH[k])):
            cv = f[f"{tag}_{R}_cvar"]
            med = np.nanmedian(cv, 1)
            ok = np.isfinite(med)
            if tag == "t_phi0":
                lo, hi = np.nanquantile(cv[ok], [0.25, 0.75], axis=1)
                ax.fill_between(ms[ok], lo, hi, color=col, alpha=0.12, lw=0)
            ax.plot(ms[ok], med[ok], color=col, ls=ls, lw=1.0, marker=S.MARK[k], ms=2.6,
                    label=(f"$t$ copula, {lab}" if tag == "t_phi0" else f"independent, {lab}"))
    ax.set_xscale("log"); ax.set_xlim(0.8, 1300); ax.set_ylim(0.3, 1.05)
    ax.set_xticks([1, 10, 100, 1000]); ax.set_xticklabels(["1", "10", "100", "1,000"])
    ax.set_xlabel("Projects sharing one unit of credited removal, $M$")
    ax.set_ylabel("CVaR$_{0.95}$ of loss per unit credited")
    ax.legend(loc="lower left", fontsize=5.4, ncol=1)
    S.label(ax, "c", x=-0.24)
    S.save(fig, "Fig2", raster=False)


if __name__ == "__main__":
    main()
