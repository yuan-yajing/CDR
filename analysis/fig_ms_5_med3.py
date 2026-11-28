"""Manuscript Figure 5 - Validation against observed losses, with a third series panel for the Mediterranean forests
(replaces the two-panel version of fig_ms_5.py, which is kept unchanged and supplies the series panel).
a, b, c  retrospective buffer test: annual burned area (bars) in California (CAL FIRE, all land), the forests of
         Australia outside the Northern Territory (Geoscience Australia, fire years) and the forest cells of the five
         Mediterranean countries (EFFIS perimeters >= 30 ha), with the lognormal 95 % quantile and 1.18 x the mean
d        coverage with Clopper-Pearson 95 % intervals
e        CRPS relative to the protocol proxy
f        reliability of annual cell-level event forecasts on the pilot cells
Inputs: out/wu/validation_scores.npz (136), out/wu/effis_retro.npz (154)
Output: <MS_FIG_DIR>/Fig5.{pdf,png}
"""
import os
import importlib.util as ilu
import numpy as np
from matplotlib.ticker import MultipleLocator
import fig_ms_style as S
plt = S.plt


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


F5 = _load("f5", "fig_ms_5.py")
METH, REGS, series = F5.METH, F5.REGS, F5.series


def main():
    v = np.load("out/wu/validation_scores.npz")
    vm = np.load("out/wu/effis_retro.npz")
    fig = plt.figure(figsize=(S.W2, 120 * S.MM))
    gs = fig.add_gridspec(2, 1, height_ratios=(1, 1.05), hspace=0.5, left=0.07, right=0.99, top=0.9, bottom=0.08)
    top = gs[0].subgridspec(1, 3, wspace=0.3)
    series(fig.add_subplot(top[0]), v, "California", "a", 1e3)
    series(fig.add_subplot(top[1]), v, "Australia", "b", 1e3)
    series(fig.add_subplot(top[2]), vm, "Mediterranean", "c", 1e3)
    for ax, txt in zip(fig.axes, ("California", "Australia (forests)", "Mediterranean (forests)")):
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, ha="left", va="top", fontsize=6.0, color=S.INK)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        for t in ax.texts:                       # value of a truncated bar: the bars are too narrow to hold it
            if t.get_color() == "white":
                x, y = t.get_position()
                t.set_position((x + 0.6, y)); t.set_ha("left"); t.set_color(S.INK); t.set_fontweight("normal")
    bot = gs[1].subgridspec(1, 3, wspace=0.42, width_ratios=(1, 1, 1.05))
    # d coverage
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
    S.label(ax, "d", x=-0.3)
    # e CRPS relative to proxy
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
    S.label(ax, "e", x=-0.3)
    # f reliability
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
    S.label(ax, "f", x=-0.28)
    S.save(fig, "Fig5", raster=False)


if __name__ == "__main__":
    main()
