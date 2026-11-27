"""Manuscript Figure 5 - Validation against observed losses.
a, b  retrospective buffer test: annual burned area (bars) in California (all land, CAL FIRE) and in the forests of
      Australia outside the Northern Territory (Geoscience Australia, fire years), with the buffer set at the start
      of each year from earlier years: the lognormal 95 % quantile (framework) and 1.18 x the historical mean
      (protocol proxy); years exceeding the framework buffer are marked
c     coverage of the 95 % buffers with Clopper-Pearson 95 % intervals
d     continuous ranked probability score relative to the protocol proxy (lower is better)
e     reliability of annual cell-level event forecasts on the pilot cells (fit 2001-2015, test 2016-2022)
Inputs: out/wu/validation_scores.npz (136), out/wu/effis_retro.npz (154: Mediterranean forests, five countries)
"""
import numpy as np
import fig_ms_style as S
plt = S.plt

METH = [("lognormal", "Lognormal (framework)", S.CAT[1], "s"), ("lognormal+trend", "Lognormal with trend", S.CAT[3], "D"),
        ("empirical", "Empirical quantile", S.CAT[2], "^"), ("proportional", "1.18 × mean (protocol proxy)", S.GREYS[1], "o")]


def series(ax, v, reg, key, unit):
    yrs, y = v[f"{reg}_years"], v[f"{reg}_y"] / unit
    qf, qp = v[f"{reg}_lognormal_q"] / unit, v[f"{reg}_proportional_q"] / unit
    exc = y > qf
    ax.bar(yrs, y, width=0.75, color=np.where(exc, S.GREYS[0], S.GREYS[3]), zorder=2)
    ax.step(yrs, qf, where="mid", color=S.CAT[1], lw=1.1, zorder=3, label="Framework buffer (lognormal 95% quantile)")
    ax.step(yrs, qp, where="mid", color=S.GREYS[1], lw=1.0, ls=(0, (5, 1.6)), zorder=3, label="Protocol proxy (1.18 × mean)")
    top = np.max(np.r_[qf, qp]) * 1.6
    for t, val in zip(yrs, y):
        if val > top:
            ax.text(t, top * 0.97, f"{val:.0f}", ha="center", va="top", fontsize=5.4, color="white", fontweight="bold", zorder=4)
    ax.set_ylim(0, top)
    ax.set_xlim(yrs[0] - 0.7, yrs[-1] + 0.7)
    ax.set_ylabel("Burned area (10$^3$ km$^2$)")
    from matplotlib.patches import Patch
    h, l = ax.get_legend_handles_labels()
    h += [Patch(color=S.GREYS[0]), Patch(color=S.GREYS[3])]
    l += ["Year exceeding the framework buffer", "Year covered"]
    if key == "a":  # the symbols are the same in a and b; one legend
        ax.legend(h, l, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=5.6, ncol=4, columnspacing=1.6, borderaxespad=0.3)
    S.label(ax, key, x=-0.07, y=1.16)


REGS = (("California", -0.25), ("Australia", 0.0), ("Mediterranean", 0.25))


def main():
    v = np.load("out/wu/validation_scores.npz")
    vm = np.load("out/wu/effis_retro.npz")
    fig = plt.figure(figsize=(S.W2, 120 * S.MM))
    gs = fig.add_gridspec(2, 1, height_ratios=(1, 1.05), hspace=0.5, left=0.07, right=0.99, top=0.9, bottom=0.08)
    top = gs[0].subgridspec(1, 2, wspace=0.18)
    series(fig.add_subplot(top[0]), v, "California", "a", 1e3)
    series(fig.add_subplot(top[1]), v, "Australia", "b", 1e3)
    bot = gs[1].subgridspec(1, 3, wspace=0.42, width_ratios=(1, 1, 1.05))
    # c coverage
    ax = fig.add_subplot(bot[0])
    for j, (reg, off) in enumerate(REGS):
        src = vm if reg == "Mediterranean" else v
        for k, (m, lab, col, mk) in enumerate(METH):
            c = src[f"{reg}_{m}_cover"]
            p, lo, hi = c[0] / c[1], c[2], c[3]
            ax.errorbar(k + off, p, yerr=[[p - lo], [hi - p]], fmt=mk, color=col, ms=3.4, lw=0.8, capsize=1.6,
                        mfc=col if j != 1 else "white", fillstyle="left" if j == 2 else "full")
    ax.axhline(0.95, color=S.INK, lw=0.6, ls=(0, (3, 2)))
    ax.text(3.45, 0.955, "nominal 0.95", fontsize=5.4, ha="right", va="bottom", color=S.INK2)
    ax.set_xticks(range(4)); ax.set_xticklabels(["Lognormal", "Lognormal\n+ trend", "Empirical", "Protocol\nproxy"], fontsize=5.8)
    ax.set_ylim(0.15, 1.04); ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel("Share of test years covered")
    ax.plot([], [], "s", color=S.INK2, ms=3.2, label="California (filled)")
    ax.plot([], [], "s", color=S.INK2, mfc="white", ms=3.2, label="Australia (open)")
    ax.plot([], [], "s", color=S.INK2, fillstyle="left", ms=3.2, label="Mediterranean (half, hatched)")
    ax.legend(loc="lower left", fontsize=5.6)
    S.label(ax, "c", x=-0.3)
    # d CRPS relative to proxy
    ax = fig.add_subplot(bot[1])
    for j, (reg, off) in enumerate(REGS):
        src = vm if reg == "Mediterranean" else v
        base = src[f"{reg}_proportional_crps"].mean()
        for k, (m, lab, col, mk) in enumerate(METH[:3]):
            val = src[f"{reg}_{m}_crps"].mean() / base
            ax.bar(k + off, val, width=0.24, color=col if j == 0 else "white", edgecolor=col, lw=0.8, zorder=2,
                   hatch="//////" if j == 2 else None)
    ax.axhline(1.0, color=S.INK, lw=0.6, ls=(0, (3, 2)))
    ax.text(2.45, 1.01, "protocol proxy", fontsize=5.4, ha="right", va="bottom", color=S.INK2)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Lognormal", "Lognormal\n+ trend", "Empirical"], fontsize=5.8)
    ax.set_ylim(0, 1.12); ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("CRPS relative to protocol proxy")
    S.label(ax, "d", x=-0.3)
    # e reliability
    ax = fig.add_subplot(bot[2])
    ax.plot([0, 0.5], [0, 0.5], color=S.INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for k, (nm, lab, col, mk) in enumerate((("Cox model", "Cox model (framework)", S.CAT[1], "s"),
                                            ("shrunk frequency", "Shrunk cell frequency", S.CAT[2], "^"),
                                            ("ACR rating (calibrated)", "ACR rating, calibrated", S.GREYS[1], "o"))):
        rows = v[f"cell_{nm}_rows"]
        sc = v[f"cell_{nm}_scores"]
        ax.errorbar(rows[:, 0], rows[:, 1], yerr=[rows[:, 1] - rows[:, 2], rows[:, 3] - rows[:, 1]], fmt=mk + "-", color=col,
                    ms=2.8, lw=0.8, capsize=1.2, label=f"{lab}, BSS {sc[1]:+.3f}")
    ax.set_xlim(0, 0.42); ax.set_ylim(0, 0.42)
    ax.set_xlabel("Forecast probability of an annual event")
    ax.set_ylabel("Observed frequency, 2016–2022")
    ax.legend(loc="upper left", fontsize=5.4)
    S.label(ax, "e", x=-0.28)
    S.save(fig, "Fig5", raster=False)


if __name__ == "__main__":
    main()
