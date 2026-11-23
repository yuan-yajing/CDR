"""Extended Data Figure 6 - Time weighting of the reversal loss (redraw of res_05_cooling_vs_carbon; hypothesis H3).
a  cost of a reversal in year t as a share of the no-reversal value (T = 100 years), for a one-off permanent store and
   for afforestation filling with an e-folding time of 28 years, in cooling units (solid) and carbon units (dashed)
b  cooling-weighted / carbon-weighted expected loss under a constant hazard against the mean reversal time tau (curves)
   and for the 1,803 pilot cells under SSP3-7.0 (points at the tau with the same century reversal probability)
Inputs: out/wu/fig_results.npz (fig_results_compute.py), Psi from 90_plan_portfolio_west.py
"""
import importlib.util as ilu
import numpy as np
from matplotlib.ticker import NullFormatter
import fig_ms_style as S
plt = S.plt
H = 100


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main():
    Z = np.load("out/wu/fig_results.npz")
    m90 = _load("m90", "90_plan_portfolio_west.py")
    ts = np.arange(H) + 0.5
    dl = Z["dl"] / Z["binf"]
    A = (1 - np.exp(-ts / 28)) / (1 - np.exp(-H / 28))
    perm = np.array([m90.Psi(H - t) for t in ts]) / m90.Psi(H)
    tau, cp, ca = Z["h3_tau"], Z["h3_const_perm"], Z["h3_const_aff"]
    p = Z["h3_p"]
    teq = -H / np.log(1 - np.clip(p, 1e-9, 1 - 1e-9))
    CP, CA = S.CAT[0], S.CAT[1]

    fig = plt.figure(figsize=(S.W2, 62 * S.MM))
    gs = fig.add_gridspec(1, 2, width_ratios=(1, 1.2), wspace=0.27, left=0.06, right=0.99, top=0.95, bottom=0.17)
    # a
    ax = fig.add_subplot(gs[0])
    me = dict(markevery=(4, 10), ms=2.6)
    ax.plot(ts, perm, color=CP, ls="-", marker="o", lw=1.0, label="Permanent store, cooling", **me)
    ax.plot(ts, np.ones_like(ts), color=CP, ls=S.DASH[1], marker="o", mfc="white", lw=1.0, label="Permanent store, carbon", **me)
    ax.plot(ts, dl, color=CA, ls="-", marker="s", lw=1.0, label="Afforestation, cooling", **me)
    ax.plot(ts, A, color=CA, ls=S.DASH[1], marker="s", mfc="white", lw=1.0, label="Afforestation, carbon", **me)
    ax.set_xlim(0, 100); ax.set_ylim(0, 1.06)
    ax.set_xlabel("Year of reversal after deployment, $t$ (years)")
    ax.set_ylabel("Share of the no-reversal amount lost")
    ax.legend(loc="lower left", bbox_to_anchor=(0.2, 0.0), fontsize=5.8, handlelength=3.0)
    S.label(ax, "a", x=-0.13, y=1.01)
    # b
    ax = fig.add_subplot(gs[1])
    ax.axhline(1, color=S.INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.scatter(teq, Z["h3_perm"], s=2.2, color=CP, alpha=0.35, lw=0, zorder=2, rasterized=True)
    ax.scatter(teq, Z["h3_aff"], s=2.2, color=CA, alpha=0.35, lw=0, zorder=2, rasterized=True)
    ax.plot(tau, cp, color=CP, lw=1.2, ls="-", zorder=3, label="Permanent store, constant hazard")
    ax.plot(tau, ca, color=CA, lw=1.2, ls=S.DASH[1], zorder=3, label="Afforestation, constant hazard")
    ax.plot([], [], ls="none", marker="o", ms=2.4, color=CP, alpha=0.6, label="Permanent store, pilot cells")
    ax.plot([], [], ls="none", marker="o", ms=2.4, color=CA, alpha=0.6, label="Afforestation, pilot cells")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200", "500", "1,000", "2,000"])
    ax.set_yticks([0.4, 0.5, 0.7, 1, 1.5, 2, 3, 5]); ax.set_yticklabels(["0.4", "0.5", "0.7", "1", "1.5", "2", "3", "5"])
    ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(2, 2000); ax.set_ylim(0.4, 7)
    ax.set_xlabel("Mean reversal time under a constant hazard, $\\tau$ (years)")
    ax.set_ylabel("Cooling-weighted / carbon-weighted\nexpected loss")
    ax.legend(loc="upper right", fontsize=5.8, handlelength=3.0)
    S.label(ax, "b", x=-0.13, y=1.01)
    S.save(fig, "ED_Fig6", raster=False)
    for t0 in (5, 20, 100, 500):
        k = int(np.argmin(np.abs(tau - t0)))
        print(f"tau={tau[k]:.1f}: perm {cp[k]:.2f} aff {ca[k]:.2f}")
    print("pilot median perm", np.median(Z["h3_perm"]), "aff", np.median(Z["h3_aff"]), "n", len(p))
    print("tau where aff = 1:", np.interp(1.0, ca[::-1], tau[::-1]))


if __name__ == "__main__":
    main()
