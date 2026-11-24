"""Extended Data Figure 5 - From annual synchrony to century correlation (redraw of res_04_horizon_correlation).
a  transfer function g(rho_a; phi): century-equivalent latent correlation implied by an annual latent correlation rho_a
   when the annual field is AR(1) with persistence phi (two cells with century reversal probability 0.3); phi = 1 dashed
b  latent correlation rho_sigma equivalent to a lognormal hazard multiplier shared by all cells, for century reversal
   probabilities 0.1, 0.3, 0.5; vertical lines: pilot values for fire (0.31) and other disturbance (0.44)
c  synthetic 24 x 24 grid (European annual correlation, no shared multiplier): alpha_risk/alpha at beta = 0.95, 0.99
   and Phi*/E[L] at c = 0.10 against phi (year-by-year simulation)
d  check: alpha_risk/alpha at beta = 0.95 from one draw with rho_H (B + C) against the year-by-year simulation (A + C)
e  posterior density of the persistence phi (t copula, uniform prior) from each record and from all three (140)
f  SD ratio and g carbon buffer at c_b/c_u = 0.05 of uniform afforestation against phi, year-by-year engine with
   persistent shocks (t: phi = 0-0.95; Gaussian: 0, 0.9), single draws at phi = 1 (open) and the posterior-
   predictive set (diamond, at the posterior mean); shading: 95% posterior interval of phi
Inputs: out/summary_83.txt (83), out/summary_81.txt (81), out/wu/phi_posterior.npz (140), out/wu/pilot_metrics.npz (132)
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


RECORDS = (("CAL FIRE California 1950-2024", "CAL FIRE 1950–2024 (main)"),
           ("GFED5 North America 2001-2020", "GFED5 2001–2020"),
           ("GFC pilot 2001-2022", "GFC pilot 2001–2022"),
           ("all three records", "All three records"))
T_NODES = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)


def persistence_row(fig):
    """e posterior of phi; f SD ratio and g carbon buffer of uniform afforestation against phi (scripts 140, 132)."""
    zp = np.load("out/wu/phi_posterior.npz")
    zm = np.load("out/wu/pilot_metrics.npz")
    gs = fig.add_gridspec(1, 3, wspace=0.38, left=0.055, right=0.99, top=0.47, bottom=0.085)
    x = zp["phis"]
    dx = np.diff(np.r_[0.0, (x[:-1] + x[1:]) / 2, 0.95])
    # e posterior
    ax = fig.add_subplot(gs[0])
    ax.plot(x, np.full(len(x), 1 / 0.95), color=S.GREYS[2], lw=0.8, ls=(0, (1.2, 1.4)), label="Prior (uniform)")
    for k, (key, lab) in enumerate(RECORDS):
        post = zp[f"t|{key}|uniform phi|post"] / dx
        st = S.style_series(k)
        ax.plot(x, post, color=st["color"], ls=st["linestyle"], marker=st["marker"], ms=2.2, lw=1.2 if k == 0 else 0.9,
                label=lab, zorder=4 - k)
    ax.set_xlim(0, 0.95); ax.set_ylim(0, None)
    ax.set_xlabel("Persistence of annual shocks, $\\phi$")
    ax.set_ylabel("Posterior density")
    ax.legend(loc="upper right", fontsize=5.4, handlelength=2.2, borderaxespad=0.2, labelspacing=0.3)
    S.label(ax, "e", x=-0.2)
    # f, g against phi
    tag = lambda cop, p: f"{cop}_phi0" if p == 0 else f"{cop}_phi{p:g}_ann"
    post_mean = float(zp[str(zp["main"]) + "|post"] @ x)
    for k, (key, ylab, idx, scale) in enumerate((("cool_scal", "SD relative to independence", 2, 1.0),
                                                 ("carb_buf_full", "Buffer at $c_b/c_u$ = 0.05 (% of stock)", 4, 100.0))):
        ax = fig.add_subplot(gs[1 + k])
        for j, (cop, nodes, lab) in enumerate((("t", T_NODES, "$t$ copula, year by year"),
                                               ("g", (0.0, 0.9), "Gaussian copula, year by year"))):
            ph = [p for p in nodes if f"{tag(cop, p)}_{key}" in zm.files]
            v = [scale * zm[f"{tag(cop, p)}_{key}"][idx] for p in ph]
            col = S.CAT[1] if cop == "t" else S.CAT[0]
            ax.plot(ph, v, color=col, marker="s" if cop == "t" else "^", ms=3.0, lw=1.0, label=lab, zorder=3)
            if f"{cop}_phi1_{key}" in zm.files:
                ax.plot([1.0], [scale * zm[f"{cop}_phi1_{key}"][idx]], ls="none", marker="s" if cop == "t" else "^",
                        mfc="white", color=col, ms=3.0, zorder=3, label="Single draw, $\\phi$ = 1" if j == 0 else None)
        if f"t_post_{key}" in zm.files:
            ax.plot([post_mean], [scale * zm[f"t_post_{key}"][idx]], ls="none", marker="D", color=S.INK, ms=3.4, zorder=4,
                    label="$t$ copula, posterior of $\\phi$")
        ax.axvspan(0, float(np.interp(0.95, np.cumsum(zp[str(zp["main"]) + "|post"]), x)), color=S.GREYS[3], alpha=0.35,
                   lw=0, zorder=0)
        ax.set_xlim(-0.03, 1.03)
        ax.set_xlabel("Persistence of annual shocks, $\\phi$")
        ax.set_ylabel(ylab)
        if k == 0:
            ax.legend(loc="center", bbox_to_anchor=(0.47, 0.45), fontsize=5.4, handlelength=2.0, borderaxespad=0.2,
                      labelspacing=0.3)
        S.label(ax, "fg"[k], x=-0.2)


def main():
    B, sig, A_, B_, R81 = load()
    ra = B[:, 0]
    phis = [0.0, 0.5, 0.8, 0.9, 0.95]
    fig = plt.figure(figsize=(S.W2, 112 * S.MM))
    gs = fig.add_gridspec(1, 4, width_ratios=(1, 1, 1, 0.92), wspace=0.42, left=0.055, right=0.99, top=0.965, bottom=0.6)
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
    persistence_row(fig)
    S.save(fig, "ED_Fig5", raster=False)
    print("c: beta=0.95", R81[:, 3], "beta=0.99", R81[:, 4], "Phi*/EL", R81[:, 5])
    print("d: max rel diff", np.max(np.abs(B_[:, 2] / A_[:, 2] - 1)))


if __name__ == "__main__":
    main()
