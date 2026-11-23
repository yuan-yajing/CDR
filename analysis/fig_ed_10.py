"""Extended Data Figure 10 - Upper-tail dependence of annual disturbance (redraw of res_02_latent_correlation).
a-e  latent correlation between two cells against distance, by continental region, obtained by inverting under the
     Gaussian copula the frequency of co-occurring annual events, for three event definitions (annual loss >= 0.1 %,
     1 %, 5 % of the canopy); same cells for all thresholds; not corrected for estimator bias
Inputs: out/summary_67.txt (67)
"""
import re
import numpy as np
import fig_ms_style as S
plt = S.plt

REG_ZH = ["北美", "欧洲", "北亚", "南美", "大洋洲"]
REGIONS = ["North America", "Europe", "Northern Asia", "South America", "Oceania"]
LABS = {0.001: "≥ 0.1%", 0.01: "≥ 1%", 0.05: "≥ 5%"}


def read(name):
    return open(f"out/summary_{name}.txt", encoding="utf-8").read().splitlines()


def nums(s):
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", s)]


def section(lines, start, stop=None):
    i = next(k for k, l in enumerate(lines) if l.startswith(start))
    j = next((k for k, l in enumerate(lines[i + 1:], i + 1) if stop and l.startswith(stop)), len(lines))
    return lines[i + 1:j]


def main():
    scan, ncell = {}, {}
    for l in section(read("67"), "一", "二"):
        t = l.split()
        if t and t[0] in REG_ZH and len(nums(l)) == 7:
            v = nums(l)
            scan.setdefault(t[0], []).append((v[0], v[3:7]))
            ncell[t[0]] = int(v[1])
    D4 = np.array([20, 100, 500, 2000])
    fig = plt.figure(figsize=(S.W2, 46 * S.MM))
    gs = fig.add_gridspec(1, 5, wspace=0.12, left=0.065, right=0.995, top=0.9, bottom=0.21)
    for k, (zh, en) in enumerate(zip(REG_ZH, REGIONS)):
        ax = fig.add_subplot(gs[k])
        ax.axhline(0, color=S.GRID, lw=0.6, zorder=1)
        for j, (thr, r) in enumerate(scan[zh]):
            ax.plot(D4, r, color=S.SEQ(0.5 + 0.22 * j), marker=S.MARK[j], ms=2.8, lw=1.0, zorder=3, label=LABS[thr])
        ax.set_xscale("log")
        ax.set_xticks(D4); ax.set_xticklabels(["20", "100", "500", "2,000"])
        ax.minorticks_off()
        ax.set_xlim(13, 3100); ax.set_ylim(-0.1, 1.0)
        ax.text(0.97, 0.98, en, transform=ax.transAxes, ha="right", va="top", fontsize=6.2, color=S.INK)
        if k == 0:
            ax.set_ylabel("Latent correlation of annual events")
            ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=5.8, title="Annual canopy loss",
                      title_fontsize=5.8, handlelength=2.2, borderaxespad=0.2)
        else:
            ax.set_yticklabels([])
        S.label(ax, "abcde"[k], x=-0.1 if k else -0.36, y=1.04)
        print(en, ncell[zh], [(thr, r) for thr, r in scan[zh]])
    fig.text(0.53, 0.035, "Distance between cells (km)", ha="center", va="bottom", fontsize=6.5)
    S.save(fig, "ED_Fig10", raster=False)


if __name__ == "__main__":
    main()
