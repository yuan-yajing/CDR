"""Extended Data Figure 7 - Hypotheses H3b and H6 in the pilot (redraw of res_11_h3b_h6).
a  share of the expected loss from disturbance other than fire for the two-measure portfolio optimised on present-day
   hazards, as designed (historical hazard) and as realised under SSP3-7.0 hazards, for horizons of 50 and 100 years;
   the factor above each pair is the realised / designed share
b  attainable confidence ceiling eta_max (Theorem reversal-ceiling) for afforestation alone over portfolios of decreasing
   extent, with independent and with correlated (phi = 0.9 + sigma) reversals; dashed line: ceiling without reversal
   risk (0.78); numbers: reduction by correlation (shown where >= 0.004)
Inputs: out/summary_142.txt (142; the H3b and H6 parts of script 97 in t(0, sigma))
"""
import re
import numpy as np
import fig_ms_style as S
plt = S.plt

NAMES = ["All 1,803 cells", "California", "Oregon", "Washington", "N. California, $r$ = 250 km",
         "N. California, $r$ = 50 km", "C. Oregon, $r$ = 250 km", "C. Oregon, $r$ = 50 km"]


def read(name):
    return open(f"out/summary_{name}.txt", encoding="utf-8").read().splitlines()


def nums(s):
    return [float(x) for x in re.findall(r"[-+]?\d+\.?\d*(?:e[-+]?\d+)?", s)]


def section(lines, start, stop=None):
    i = next(k for k, l in enumerate(lines) if l.startswith(start))
    j = next((k for k, l in enumerate(lines[i + 1:], i + 1) if stop and l.startswith(stop)), len(lines))
    return lines[i + 1:j]


def main():
    s97 = read("142")
    h3b = [nums(l) for l in section(s97, "H3b", "  （") if l.strip() and l.split()[0].isdigit()]
    h6 = np.array([nums(l)[-6:] for l in section(s97, "H6", "读法") if "│" in l and not l.strip().startswith("组合")])
    fig = plt.figure(figsize=(S.W15, 58 * S.MM))
    gs = fig.add_gridspec(1, 2, width_ratios=(0.62, 1), wspace=0.78, left=0.085, right=0.985, top=0.95, bottom=0.17)
    # a: H3b
    ax = fig.add_subplot(gs[0])
    x = np.arange(len(h3b))
    w = 0.36
    for k, (nm, col, idx) in enumerate((("Designed (historical hazard)", S.GREYS[3], 4), ("Realised (SSP3-7.0 hazard)", S.CAT[1], 6))):
        v = [r[idx] for r in h3b]
        bars = ax.bar(x + (k - 0.5) * w, v, width=w - 0.04, color=col, label=nm, zorder=2)
        for b_, vv in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, vv + 0.06, f"{vv:.1f}", ha="center", va="bottom", fontsize=5.8, color=S.INK2)
    for k, r in enumerate(h3b):
        top = max(r[4], r[6])
        ax.plot([x[k] - w / 2, x[k] + w / 2], [top + 0.42] * 2, color=S.INK2, lw=0.5)
        ax.text(x[k], top + 0.48, f"× {r[7]:.2f}", ha="center", va="bottom", fontsize=5.8, color=S.INK)
    ax.set_xticks(x); ax.set_xticklabels([f"{int(r[0])} years" for r in h3b])
    ax.set_xlim(-0.6, len(h3b) - 0.4)
    ax.set_ylim(0, 4.6)
    ax.set_xlabel("Horizon")
    ax.set_ylabel("Non-fire share of expected loss (%)")
    ax.legend(loc="upper left", fontsize=5.6, handlelength=1.4, borderaxespad=0.1)
    S.label(ax, "a", x=-0.36, y=1.0)
    # b: H6
    ax = fig.add_subplot(gs[1])
    y = np.arange(len(NAMES))[::-1]
    for i in range(len(NAMES)):
        ax.plot([h6[i, 3], h6[i, 1]], [y[i], y[i]], color=S.GREYS[3], lw=1.0, zorder=1)
    ax.plot(h6[:, 1], y, ls="none", marker="o", ms=3.4, mfc="white", mec=S.INK2, mew=0.8, zorder=3, label="Independent reversals")
    ax.plot(h6[:, 3], y, ls="none", marker="s", ms=3.2, color=S.CAT[0], zorder=3, label="Correlated reversals")
    for i in range(len(NAMES)):
        if h6[i, 4] >= 0.004:
            ax.annotate(f"−{h6[i, 4]:.3f}", (h6[i, 3], y[i]), xytext=(-4, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=5.6, color=S.INK2)
    ax.axvline(0.78, color=S.INK, lw=0.6, ls=(0, (3, 2)), zorder=0)
    ax.text(0.7785, y[0] + 0.62, "No reversal risk", ha="right", va="bottom", fontsize=5.6, color=S.INK2)
    ax.set_yticks(y); ax.set_yticklabels(NAMES)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0.693, 0.787); ax.set_ylim(-0.6, len(NAMES) + 0.15)
    ax.set_xticks([0.70, 0.72, 0.74, 0.76, 0.78])
    ax.set_xlabel("Attainable confidence ceiling, $\\eta_{\\max}$")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=5.6, borderaxespad=0.1, handletextpad=0.3)
    S.label(ax, "b", x=-0.62, y=1.0)
    S.save(fig, "ED_Fig7", raster=False)
    print("H3b rows", h3b)
    print("H6", h6)


if __name__ == "__main__":
    main()
