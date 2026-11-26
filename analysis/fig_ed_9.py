"""Extended Data Figure 9 - Term structure of the risk premium (redraw of res_08_risk_premium; hypothesis H4).
a  alpha_risk/alpha against the confidence level beta, uniform afforestation on the 1,803 pilot cells, T = 100 years,
   under independent reversals, the main configuration t(0, sigma) (12,000 scenarios), G(0, sigma), t(0.9, sigma)
   year by year and t(1, sigma) single draw (4,000 scenarios each)
b  the same against the policy horizon T for beta = 0.90, 0.95, 0.99, main configuration (solid) and independent
   reversals (dashed); reversal within T and the cooling kernel Psi(T - t) for each T, from the same scenarios
c  copula family on the synthetic 24 x 24 grid: Gaussian against t copulas matched at the portfolio's own reversal
   probability (0.318), Europe (nu = 4) and Oceania (nu = 2.5)
Inputs: out/wu/fig_results_t.npz (142), out/summary_79b.txt (79b)
"""
import re
import numpy as np
import fig_ms_style as S
plt = S.plt
AR = "$\\alpha^{\\mathrm{risk}}/\\alpha$"


def read(name):
    return open(f"out/summary_{name}.txt", encoding="utf-8").read().splitlines()


def nums(s):
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", s)]


def main():
    Z = np.load("out/wu/fig_results_t.npz")
    b = Z["betas"]
    fig = plt.figure(figsize=(S.W2, 56 * S.MM))
    gs = fig.add_gridspec(1, 3, wspace=0.3, left=0.055, right=0.985, top=0.95, bottom=0.17)
    # a
    ax = fig.add_subplot(gs[0])
    sets = (("ind", "Independent", S.GREYS[1], S.DASH[2], "o", 0.9),
            ("g0", "Gaussian, $\\phi$ = 0", S.CAT[0], S.DASH[1], "^", 0.9),
            ("t1s", "$t$, $\\phi$ = 1, single draw", S.CAT[3], S.DASH[3], "D", 0.9),
            ("t0", "$t$, $\\phi$ = 0 (main)", S.CAT[1], "-", "s", 1.3),
            ("t09", "$t$, $\\phi$ = 0.9", S.CAT[2], S.DASH[4], "v", 0.9))
    for k, lab, col, ls, mk, lw in sets:
        ax.plot(b, Z[f"ratio100_{k}"], color=col, ls=ls, lw=lw, marker=mk, ms=2.4, markevery=(2, 4), label=lab)
    top = max(Z[f"ratio100_{k}"].max() for k, *_ in sets)
    ax.set_xlim(0.5, 1.0); ax.set_ylim(0.95, top * 1.03)
    ax.set_xlabel("Confidence level, $\\beta$")
    ax.set_ylabel(f"Risk-adjusted ratio, {AR}")
    ax.legend(loc="upper left", fontsize=5.6, handlelength=3.0, borderaxespad=0.2, labelspacing=0.35)
    S.label(ax, "a", x=-0.2, y=1.0)
    # b
    ax = fig.add_subplot(gs[1])
    T = Z["T_list"]
    for j, bb in enumerate((0.90, 0.95, 0.99)):
        k = int(np.argmin(np.abs(b - bb)))
        col = S.SEQ(0.5 + 0.22 * j)
        v = [Z[f"ratioT{t}_t0"][k] for t in T]
        vi = [Z[f"ratioT{t}_ind"][k] for t in T]
        ax.plot(T, v, color=col, marker=S.MARK[j], ms=2.8, lw=1.0)
        ax.plot(T, vi, color=col, marker=S.MARK[j], ms=2.2, mfc="white", lw=0.8, ls=S.DASH[1])
        ax.annotate(f"$\\beta$ = {bb:.2f}", (T[-1], v[-1]), xytext=(5, 0), textcoords="offset points", ha="left",
                    va="center", fontsize=5.8, color=S.INK2)
    ax.plot([], [], color=S.INK2, marker="o", ms=2.8, lw=1.0, label="$t$, $\\phi$ = 0 (main)")
    ax.plot([], [], color=S.INK2, marker="o", ms=2.2, mfc="white", lw=0.8, ls=S.DASH[1], label="Independent")
    ax.set_xticks(T); ax.set_xlim(12, 122); ax.set_ylim(0.95, top * 1.03)
    ax.set_xlabel("Policy horizon, $T$ (years)")
    ax.set_ylabel(AR)
    ax.legend(loc="upper left", fontsize=5.6, handlelength=3.0, borderaxespad=0.2)
    S.label(ax, "b", x=-0.2, y=1.0)
    # c
    ax = fig.add_subplot(gs[2])
    rows = {}
    for l in read("79b"):
        if "solved" in l:
            rows[l.split("solved")[0].strip()] = nums(l)[-7:-2]
    bt = [0.50, 0.75, 0.90, 0.95, 0.99]
    for nm, lab, col, ls, mk, mfc in (("欧洲 高斯", "Europe, Gaussian", S.CAT[0], "-", "o", None),
                                      ("欧洲 t(ν=4)", "Europe, $t$, 4 degrees of freedom", S.CAT[0], S.DASH[1], "o", "white"),
                                      ("大洋洲 高斯", "Oceania, Gaussian", S.CAT[1], "-", "s", None),
                                      ("大洋洲 t(ν=2.5)", "Oceania, $t$, 2.5 degrees of freedom", S.CAT[1], S.DASH[1], "s",
                                       "white")):
        key = next(k for k in rows if k.startswith(nm))
        ax.plot(bt, rows[key], color=col, ls=ls, marker=mk, ms=2.8, mfc=mfc or col, lw=1.0, label=lab)
        print(lab, rows[key])
    ax.set_xlim(0.48, 1.0)
    ax.set_xlabel("Confidence level, $\\beta$")
    ax.set_ylabel(AR)
    ax.legend(loc="upper left", fontsize=5.6, handlelength=3.0, borderaxespad=0.2)
    S.label(ax, "c", x=-0.2, y=1.0)
    S.save(fig, "ED_Fig9", raster=False)
    print("pT", [round(float(Z[f"pT{t}"]), 2) for t in T])


if __name__ == "__main__":
    main()
