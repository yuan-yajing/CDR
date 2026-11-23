"""Extended Data Figure 12 - Robustness of the dependence estimates.
a  latent-scale diversification floor 1/rho_bar(D) by region and event definition (loss >= 0.1 %, 1 %, 5 % of the
   canopy) at D = 100 km and 1,000 km
b  the same for the record periods 2001-2014 and 2015-2022 (event = loss >= 1 %)
c  posterior sensitivity and specificity of the disturbance products in the multi-product measurement-error model
   (pilot cells; GFC before and after the 2015 algorithm change)
d  latent correlation of annual events against distance from the GFC record alone and from the multi-product
   latent events (posterior median and 90 % interval over 20 draws)
Inputs: out/wu/floor_robustness.csv (134), out/wu/measurement_error.npz and out/summary_133c.txt (133c)
"""
import importlib.util as ilu
import re
import numpy as np
import pandas as pd
import fig_ms_style as S
plt = S.plt

REG = ["North America", "Europe", "Northern Asia", "South America", "Oceania"]
ABBR = ["N. Am.", "Europe", "N. Asia", "S. Am.", "Oceania"]


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def se_sp():
    rows = []
    for line in open("out/summary_133c.txt", encoding="utf-8"):
        m = re.match(r"\s+(.+?)\s{2,}(pre-2015|post-2015|all)\s+se ([\d.]+) \[([\d.]+), ([\d.]+)\]\s+sp ([\d.]+) \[([\d.]+), ([\d.]+)\]", line)
        if m:
            rows.append((m.group(1).strip(), m.group(2), *map(float, m.groups()[2:])))
    return rows


def main():
    fr = pd.read_csv("out/wu/floor_robustness.csv")
    me = np.load("out/wu/measurement_error.npz")
    m130 = _load("m130", "130_tail_dependence.py")
    fig = plt.figure(figsize=(S.W2, 105 * S.MM))
    gs = fig.add_gridspec(2, 2, wspace=0.3, hspace=0.55, left=0.07, right=0.99, top=0.94, bottom=0.1)
    # a, b
    for k, (key, variants, labs) in enumerate((("a", ["thr 0.1%", "thr 1% (main)", "thr 5%"], ["≥ 0.1%", "≥ 1% (main)", "≥ 5%"]),
                                               ("b", ["2001-2014", "thr 1% (main)", "2015-2022"], ["2001–2014", "2001–2022 (main)", "2015–2022"]))):
        ax = fig.add_subplot(gs[0, k])
        x = np.arange(len(REG))
        for j, (v, lab) in enumerate(zip(variants, labs)):
            sub = fr[fr.variant == v].set_index("region").loc[REG]
            st = S.style_series(j)
            ax.plot(x + (j - 1) * 0.18, sub["floor_100"], ls="none", marker=st["marker"], color=st["color"], ms=3.4, label=f"{lab}, 100 km")
            ax.plot(x + (j - 1) * 0.18, sub["floor_1000"], ls="none", marker=st["marker"], color=st["color"], mfc="white", ms=3.4,
                    label=f"{lab}, 1,000 km")
        ax.set_yscale("log"); ax.set_ylim(1, 400)
        ax.set_yticks([1, 2, 5, 10, 20, 50]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50"])
        ax.set_xticks(x); ax.set_xticklabels(ABBR)
        ax.set_ylabel("Diversification floor, $1/\\bar\\rho(D)$")
        ax.legend(loc="upper right", fontsize=5.4, ncol=2, columnspacing=0.8, handletextpad=0.3)
        S.label(ax, key, x=-0.12)
    # c sensitivity / specificity
    ax = fig.add_subplot(gs[1, 0])
    pos = ax.get_position()
    x0c = 0.165  # room for the product names inside the figure width
    ax.set_position([x0c, pos.y0, pos.x1 - x0c, pos.height])
    xlab_c = (0.07 - 0.12 * pos.width - x0c) / (pos.x1 - x0c)  # panel label aligned with a
    rows = se_sp()
    names = [r[0].replace("<=", "≤").replace("-1.5", "−1.5") + ("" if r[1] == "all" else f" ({r[1]})") for r in rows]
    y = np.arange(len(rows))[::-1]
    for yy, r in zip(y, rows):
        ax.errorbar(r[2], yy + 0.12, xerr=[[r[2] - r[3]], [r[4] - r[2]]], fmt="o", color=S.CAT[0], ms=3, lw=0.8, capsize=1.2)
        ax.errorbar(r[5], yy - 0.12, xerr=[[r[5] - r[6]], [r[7] - r[5]]], fmt="s", color=S.CAT[1], ms=3, lw=0.8, capsize=1.2)
    ax.plot([], [], "o", color=S.CAT[0], ms=3, label="Sensitivity")
    ax.plot([], [], "s", color=S.CAT[1], ms=3, label="Specificity")
    ax.axhline(len(rows) - 4.5, color=S.GRID, lw=0.6)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=5.6)
    ax.set_xlim(-0.02, 1.02); ax.set_xlabel("Posterior mean (90% interval)")
    ax.legend(loc="upper left", fontsize=5.6)
    ax.tick_params(axis="y", length=0)
    S.label(ax, "c", x=xlab_c)
    # d correlation vs distance
    ax = fig.add_subplot(gs[1, 1])
    d = np.geomspace(16, 1500, 80)
    rg = m130.rho_of(me["theta_gfc"], d)[0]
    rd = np.array([m130.rho_of(t, d)[0] for t in me["theta_draws"]])
    ax.fill_between(d, np.quantile(rd, 0.05, 0), np.quantile(rd, 0.95, 0), color=S.CAT[2], alpha=0.25, lw=0)
    ax.plot(d, np.median(rd, 0), color=S.CAT[2], lw=1.1, ls=S.DASH[1], label="Multi-product latent events")
    ax.plot(d, rg, color=S.INK, lw=1.1, label="GFC record alone")
    ax.set_xscale("log"); ax.set_xlim(16, 1500); ax.set_ylim(0, 0.75)
    ax.set_xticks([20, 50, 100, 200, 500, 1000]); ax.set_xticklabels(["20", "50", "100", "200", "500", "1,000"])
    ax.set_xlabel("Distance between cells (km)"); ax.set_ylabel("Latent correlation of annual events")
    ax.legend(loc="upper right", fontsize=5.8)
    S.label(ax, "d", x=-0.12)
    S.save(fig, "ED_Fig12", raster=False)


if __name__ == "__main__":
    main()
