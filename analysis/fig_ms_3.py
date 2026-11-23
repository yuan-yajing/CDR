"""Manuscript Figure 3 - The optimal buffer against the contributions and the ledgers of current registries.
a  newsvendor buffer, in carbon units (share of the stock credited), against c_b/c_u for uniform afforestation
   on the pilot cells: t copula (main) and Gaussian lower bound; registry contribution rates as horizontal lines
b  the same in cooling units (share of the cooling credited)
c  pool balance per credit issued over the horizon under each registry's own rules (closed pool of the pilot
   portfolio, t copula): median and 5-95 % range
d  recorded buffer contributions and compensated unintentional reversals of the 29 California compliance forest
   projects with mapped boundaries in the three states (CARB issuance table)
Inputs: out/wu/pilot_metrics.npz (132), out/wu/registry_rule_sim.npz (138), paper/notes/carb_29_projects_issuance.csv,
        out/wu/pacific_nfhl_hydro.npz (ACR ratings)
"""
import numpy as np
import pandas as pd
import fig_ms_style as S
plt = S.plt

CSV29 = "out/wu/carb_29_projects_issuance.csv"


def main():
    z = np.load("out/wu/pilot_metrics.npz")
    r = np.load("out/wu/registry_rule_sim.npz")
    d29 = pd.read_csv(CSV29)
    acr = np.load("out/wu/pacific_nfhl_hydro.npz")["acr_mid"] / 100
    cg = z["cgrid"]
    rates = [("CARB (median of 29 projects)", float(np.median(d29.buffer_share)), S.GREYS[0], "-"),
             ("ACR (median of pilot cells)", float(np.median(acr)), S.GREYS[1], (0, (5, 1.6))),
             ("Verra (tool floor)", 0.12, S.GREYS[2], (0, (1.2, 1.4)))]
    fig = plt.figure(figsize=(S.W2, 118 * S.MM))
    gs = fig.add_gridspec(2, 2, wspace=0.28, hspace=0.5, left=0.075, right=0.985, top=0.95, bottom=0.085)
    for k, (unit, lab, key) in enumerate((("carb", "Buffer (% of carbon stock credited)", "a"),
                                          ("cool", "Buffer (% of cooling credited)", "b"))):
        ax = fig.add_subplot(gs[0, k])
        for tag, nm, col, ls, mk in (("t_phi0", "$t$ copula (main)", S.CAT[1], "-", "s"), ("g_phi0", "Gaussian copula", S.CAT[0], S.DASH[1], "^"),
                                     ("indep", "Independent cells", S.GREYS[2], (0, (1.2, 1.4)), "o")):
            y = 100 * z[f"{tag}_{unit}_buf_full"]
            ax.plot(cg, y, color=col, ls=ls, marker=mk, ms=2.6, lw=1.0, label=nm, zorder=3)
        el = 100 * z[f"t_phi0_{unit}_scal"][0]
        ax.axhline(el, color=S.CAT[1], lw=0.5, ls=(0, (3, 2)), zorder=2)
        ax.text(0.0052, el - 0.8, "expected loss", fontsize=5.6, color=S.CAT[1], va="top", ha="left")
        if unit == "carb":
            for nm, v, col, ls in rates:
                ax.axhline(100 * v, color=col, lw=0.9, ls=ls, zorder=2)
                ax.text(0.5, 100 * v + 0.6, nm, fontsize=5.6, color=col, va="bottom", ha="right")
        ax.axvspan(0.054, 0.16, color=S.GREYS[3], alpha=0.35, lw=0, zorder=0)
        ax.text(0.093, 3, "credit price /\nsocial cost of carbon", fontsize=5.4, color=S.INK2, ha="center", va="bottom")
        ax.set_xscale("log"); ax.set_xlim(0.0045, 0.55); ax.set_ylim(0, 80)
        ax.set_xticks([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5]); ax.set_xticklabels(["0.005", "0.01", "0.02", "0.05", "0.1", "0.2", "0.5"])
        ax.set_xlabel("Cost ratio $c_b/c_u$ (confidence level $\\beta$ = 1 − $c_b/c_u$)")
        ax.set_ylabel(lab)
        if k == 1:
            ax.legend(loc="upper right", fontsize=5.8)
        S.label(ax, key, x=-0.13)
    # c: pool balance trajectories
    ax = fig.add_subplot(gs[1, 0])
    yrs = 2021 + np.arange(100)
    rules = [("CARB", "renewed", "CARB", S.CAT[0], "-"), ("ACR", "renewed", "ACR, term renewed", S.CAT[2], S.DASH[1]),
             ("ACR", "one term", "ACR, one 40-year term", S.CAT[2], S.DASH[2]), ("Verra", "renewed", "Verra, renewed", S.CAT[5], S.DASH[3]),
             ("Verra", "one term", "Verra, 40-year longevity", S.CAT[5], S.DASH[4])]
    for rn, term, lab, col, ls in rules:
        tr = r[f"t_phi0|all cells|{rn}|{term}|traj"]
        if rn == "CARB":
            ax.fill_between(yrs, 100 * tr[:, 0], 100 * tr[:, 4], color=col, alpha=0.13, lw=0)
        ax.plot(yrs, 100 * tr[:, 2], color=col, ls=ls, lw=1.0, label=lab)
    ax.axhline(0, color=S.INK, lw=0.6)
    ax.set_xlim(2021, 2120); ax.set_ylim(-70, 25)
    ax.set_xlabel("Year"); ax.set_ylabel("Pool balance (% of credits issued)")
    ax.legend(loc="lower left", fontsize=5.6, ncol=1)
    S.label(ax, "c", x=-0.13)
    # d: recorded contributions vs reversals
    ax = fig.add_subplot(gs[1, 1])
    d = d29.sort_values("issued_incl_buffer", ascending=False).reset_index(drop=True)
    x = np.arange(len(d))
    ax.bar(x - 0.2, d.buffer_contrib / 1e6, width=0.4, color=S.GREYS[2], label="Buffer contributed", zorder=2)
    ax.bar(x + 0.2, d.unintentional_reversal / 1e6, width=0.4, color=S.CAT[1], label="Unintentional reversal compensated", zorder=2)
    ax.set_yscale("symlog", linthresh=0.05); ax.set_ylim(0, 8)
    ax.set_yticks([0, 0.05, 0.1, 0.5, 1, 5]); ax.set_yticklabels(["0", "0.05", "0.1", "0.5", "1", "5"])
    ax.set_xticks(x); ax.set_xticklabels(d.state, fontsize=4.6, rotation=90)
    ax.set_xlim(-0.8, len(d) - 0.2)
    ax.set_xlabel("Projects, by credits issued (state)"); ax.set_ylabel("Million credits")
    tot_c, tot_r = d29.buffer_contrib.sum() / 1e6, d29.unintentional_reversal.sum() / 1e6
    ax.text(0.98, 0.80, f"Total contributed {tot_c:.2f} M\ntotal compensated {tot_r:.2f} M", transform=ax.transAxes, ha="right",
            va="top", fontsize=5.8, color=S.INK2)
    ax.legend(loc="upper right", fontsize=5.6)
    S.label(ax, "d", x=-0.13)
    S.save(fig, "Fig3", raster=False)


if __name__ == "__main__":
    main()
