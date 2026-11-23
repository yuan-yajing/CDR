"""Extended Data Figure 5 - From annual synchrony to century correlation (redraw of res_04_horizon_correlation).
a  transfer function g(rho_a; phi): century-equivalent latent correlation implied by an annual latent correlation rho_a
   when the annual field is AR(1) with persistence phi (two cells with century reversal probability 0.3); phi = 1 dashed
b  latent correlation rho_sigma equivalent to a lognormal hazard multiplier shared by all cells, for century reversal
   probabilities 0.1, 0.3, 0.5; vertical lines: pilot values for fire (0.31) and other disturbance (0.44)
c  synthetic 24 x 24 grid (European annual correlation, no shared multiplier): alpha_risk/alpha at beta = 0.95, 0.99
   and Phi*/E[L] at c = 0.10 against phi (year-by-year simulation)
d  check: alpha_risk/alpha at beta = 0.95 from one draw with rho_H (B + C) against the year-by-year simulation (A + C)
Inputs: out/summary_83.txt (83), out/summary_81.txt (81)
"""
import re
import numpy as np
import fig_ms_style as S
plt = S.plt


def read(name):
    return open(f"out/summary_{name}.txt", encoding="utf-8").read().splitlines()


def nums(s):
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", s)]


def section(lines, start, stop=None):
    i = next(k for k, l in enumerate(lines) if l.startswith(start))
    j = next((k for k, l in enumerate(lines[i + 1:], i + 1) if stop and l.startswith(stop)), len(lines))
    return lines[i + 1:j]


def load():
    s83 = read("83")
    rows = [nums(l) for l in section(s83, "一", "二") if l.strip() and l.split()[0][0].isdigit()]
    B = np.array([r for r in rows if len(r) == 16])
    sig = np.array([nums(l) for l in section(s83, "二", "三") if l.strip().startswith("σ =")])
    chk = {"A": [], "B": []}
    for l in section(s83, "三", "读法"):
        if ("A+C" in l or "B+C" in l) and len(nums(l)) >= 8:
            v = nums(l)
            chk["A" if "A+C" in l else "B"].append((v[0], v[1], v[5]))
    r81 = []
    for l in section(read("81"), "一", "二"):
        t = l.split()
        if t and t[0][0].isdigit() and len(nums(l)) >= 7:
            v = nums(l)
            r81.append([v[0]] + v[-6:])
    return B, sig, np.array(chk["A"]), np.array(chk["B"]), np.array(r81)


def main():
    B, sig, A_, B_, R81 = load()
    ra = B[:, 0]
    phis = [0.0, 0.5, 0.8, 0.9, 0.95]
    fig = plt.figure(figsize=(S.W2, 52 * S.MM))
    gs = fig.add_gridspec(1, 4, width_ratios=(1, 1, 1, 0.92), wspace=0.42, left=0.055, right=0.99, top=0.93, bottom=0.2)
    # a: transfer function
    ax = fig.add_subplot(gs[0])
    ax.plot([0, 1], [0, 1], color=S.INK, lw=0.7, ls=(0, (3, 2)), zorder=2, label="$\\phi$ = 1 (annual = century)")
    for k, phi in enumerate(phis[::-1]):
        kk = phis.index(phi)
        ax.plot(ra, B[:, 1 + 3 * kk + 1], color=S.SEQ(0.95 - 0.15 * k), marker=S.MARK[k], ms=2.4, lw=0.9, zorder=3,
                label=f"$\\phi$ = {phi:g}")
    ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1.0)
    ax.set_xlabel("Annual latent correlation, $\\rho_a$")
    ax.set_ylabel("Century-equivalent correlation, $g(\\rho_a;\\phi)$")
    ax.legend(loc="upper left", fontsize=5.6, handlelength=2.2, borderaxespad=0.2, labelspacing=0.3)
    S.label(ax, "a", x=-0.27)
    # b: shared multiplier
    ax = fig.add_subplot(gs[1])
    for k, p in enumerate((0.5, 0.3, 0.1)):
        col = 3 - k
        ax.plot(sig[:, 0], sig[:, col], color=S.SEQ(0.95 - 0.25 * k), marker=S.MARK[k], ms=2.6, lw=0.9, zorder=3,
                label=f"$p$ = {p:g}")
    for s_, nm, dx, ha in ((0.31, "Fire", -0.015, "right"), (0.44, "Other", 0.015, "left")):
        ax.axvline(s_, color=S.AXIS, lw=0.6, ls=(0, (1.2, 1.4)), zorder=1)
        ax.text(s_ + dx, 0.425, nm, fontsize=5.6, color=S.INK2, ha=ha, va="top")
    ax.set_xlim(0, 1.05); ax.set_ylim(0, 0.44)
    ax.set_xlabel("Spread of the shared multiplier, $\\sigma$")
    ax.set_ylabel("Equivalent latent correlation, $\\rho_\\sigma$")
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=5.6, handlelength=2.0, borderaxespad=0.2)
    S.label(ax, "b", x=-0.27)
    # c: synthetic portfolio
    ax = fig.add_subplot(gs[2])
    x = np.arange(len(R81))
    for k, (col, lab) in enumerate(((3, "$\\alpha^{\\mathrm{risk}}/\\alpha$, $\\beta$ = 0.95"),
                                    (4, "$\\alpha^{\\mathrm{risk}}/\\alpha$, $\\beta$ = 0.99"),
                                    (5, "$\\Phi^{*}/E[L]$, $c_b/c_u$ = 0.10"))):
        st = S.style_series(k)
        ax.plot(x, R81[:, col], color=st["color"], ls=st["linestyle"], marker=st["marker"], ms=2.8, lw=1.0, label=lab)
    ax.set_xticks(x); ax.set_xticklabels([f"{v:g}" for v in R81[:, 0]])
    ax.set_xlim(-0.4, x[-1] + 0.4); ax.set_ylim(1.0, 2.9)
    ax.set_xlabel("Persistence of annual shocks, $\\phi$")
    ax.set_ylabel("Ratio")
    ax.legend(loc="upper left", fontsize=5.6, handlelength=2.4, borderaxespad=0.2)
    S.label(ax, "c", x=-0.24)
    # d: check
    ax = fig.add_subplot(gs[3])
    ax.plot([1.1, 2.4], [1.1, 2.4], color=S.INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for k, phi in enumerate((0.0, 0.9, 1.0)):
        mk = A_[:, 0] == phi
        st = S.style_series(k)
        ax.plot(A_[mk, 2], B_[mk, 2], ls="none", marker=st["marker"], color=st["color"], ms=3.2, zorder=3,
                label=f"$\\phi$ = {phi:g}")
    ax.set_xlim(1.1, 2.4); ax.set_ylim(1.1, 2.4); ax.set_aspect("equal")
    ax.set_xticks([1.2, 1.6, 2.0, 2.4]); ax.set_yticks([1.2, 1.6, 2.0, 2.4])
    ax.set_xlabel("Year-by-year simulation (A + C)")
    ax.set_ylabel("Single draw with $\\rho_H$ (B + C)")
    ax.legend(loc="upper left", fontsize=5.6, borderaxespad=0.2, handletextpad=0.2)
    S.label(ax, "d", x=-0.3)
    S.save(fig, "ED_Fig5", raster=False)
    print("c: beta=0.95", R81[:, 3], "beta=0.99", R81[:, 4], "Phi*/EL", R81[:, 5])
    print("d: max rel diff", np.max(np.abs(B_[:, 2] / A_[:, 2] - 1)))


if __name__ == "__main__":
    main()
