"""结果图（一）：直接由各脚本的汇总表画。
  res_02  潜在尺度相关随距离的衰减，三个事件阈值（脚本 67；尾部相依）
  res_03  分散化地板 1/ρ̄(D) 与试点的 M_eff、α 比随覆盖范围（脚本 70、90 第四节；H2）
  res_04  年度相关换算到百年相关（脚本 81、83；rem:horizon-scale）
  res_10  回溯押金检验：澳洲林地与加州（脚本 80 的函数；H7）
  res_11  H3b 与 H6（脚本 97）
"""
import sys
import importlib.util as ilu
import numpy as np
from fig_style import AR, MEFF, ETA, PHIS, FLOOR, RA_, RC_, RH_, plt, CAT, BLUE, INK, INK2, MUTED, NEUTRAL, REGIONS, REG_ZH, REG_COL, ramp, read, nums, end_label, note, save


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def section(lines, start, stop=None):
    i = next(k for k, l in enumerate(lines) if l.startswith(start))
    j = next((k for k, l in enumerate(lines[i + 1:], i + 1) if stop and l.startswith(stop)), len(lines))
    return lines[i + 1:j]


def fig02():
    S = read("67")
    scan = {}
    for l in section(S, "一", "二"):
        t = l.split()
        if t and t[0] in REG_ZH and len(nums(l)) == 7:
            v = nums(l)
            scan.setdefault(t[0], []).append((v[0], v[3:7]))
    fit = {}
    for l in section(S, "二", "三"):
        t = l.split()
        if t and t[0] in REG_ZH:
            v = nums(l)
            fit[t[0]] = v[6:10]
    d = np.geomspace(5, 3000, 200)
    D4 = np.array([20, 100, 500, 2000])
    fig, axs = plt.subplots(1, 5, figsize=(12.5, 3.3), sharey=True)
    cols = ramp(3, 2, 6)
    labs = {0.001: "≥ 0.1% of canopy", 0.01: "≥ 1%", 0.05: "≥ 5%"}
    for ax, zh, en in zip(axs, REG_ZH, REGIONS):
        for (thr, r), cl in zip(scan[zh], cols):
            ax.plot(D4, r, color=cl, marker="o", ms=4.5, mec="#fcfcfb", mew=1.0, zorder=3, label=labs[thr])
        ax.axhline(0, color="#c3c2b7", lw=0.6)
        ax.set_xscale("log")
        ax.set_xticks([20, 100, 500, 2000])
        ax.set_xticklabels(["20", "100", "500", "2000"])
        ax.set_xlim(12, 3000)
        ax.set_ylim(-0.1, 1.0)
        ax.set_title(en)
        ax.set_xlabel("Distance between cells, km")
    axs[0].set_ylabel("Latent correlation of annual\ndisturbance events")
    h, lb = axs[0].get_legend_handles_labels()
    axs[0].legend(h, lb, loc="upper right", title="Event: annual loss", title_fontsize=7.5)
    note(fig, "Tetrachoric inversion of co-occurring annual stand-replacing natural disturbance (GFC × drivers, 2001–2022, 1/6° forest cells "
              "with events at all three thresholds; uncorrected for estimator bias).\nUnder a Gaussian copula the three curves would differ only by that bias, "
              "which in simulation separates the 0.1% and 5% curves by about 0.09 at 20 km and 0.03 at 100 km;\nthe larger rise with threshold is "
              "tail dependence (Remark tail-dependence, script 67).")
    fig.tight_layout(rect=(0, 0.13, 1, 0.92), w_pad=1.0)
    save(fig, "res_02_latent_correlation")


def fig03():
    S = read("70")
    obs, lat, reg = {}, {}, None
    for l in S:
        t = l.split()
        if not t:
            continue
        if t[0] in REG_ZH:
            reg = t[0]
        if "观测" in l and reg and len(nums(l)) == 5:
            obs[reg] = nums(l)
        if "潜在" in l and reg and len(nums(l)) == 5:
            lat[reg] = nums(l)
    D = np.array([100, 250, 500, 1000, 2000])
    P = [nums(l) for l in section(read("90"), "四", "五") if l.strip() and l.split()[0].isdigit()]
    P = np.array(P)
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.9), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    ax = axs[0]
    for zh, en in zip(REG_ZH, REGIONS):
        cl = REG_COL[en]
        ax.plot(D, obs[zh], color=cl, lw=1.2, ls=(0, (3, 2)), alpha=0.9)
        ax.plot(D, lat[zh], color=cl, marker="o", ms=4.5, mec="#fcfcfb", mew=1.0, label=en)
    for zh, en in zip(REG_ZH, REGIONS):
        end_label(ax, 2000, lat[zh][-1], en, dx=6, dy={"北美": -5, "北亚": 5}.get(zh, 0))
    ax.plot([], [], color=MUTED, lw=1.2, ls=(0, (3, 2)), label="Observed (indicator) scale")
    ax.plot([], [], color=MUTED, marker="o", ms=4.5, label="Latent scale")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(D)
    ax.set_xticklabels([str(x) for x in D])
    ax.set_yticks([2, 5, 10, 20, 50, 100])
    ax.set_yticklabels(["2", "5", "10", "20", "50", "100"])
    ax.set_xlim(80, 5200)
    ax.set_xlabel("Portfolio footprint D, km")
    ax.set_ylabel(f"Diversification floor {FLOOR}")
    ax.set_title("a  Diversification floor")
    h, lb = ax.get_legend_handles_labels()
    ax.legend(h[-2:], lb[-2:], loc="upper left")
    ax = axs[1]
    for col, nm, cl in ((2, "Annual shocks independent (φ = 0) + σ", CAT[0]), (5, "Persistent shocks (φ = 0.9) + σ", CAT[1])):
        ax.plot(P[:, 0], P[:, col], color=cl, marker="o", ms=4.5, mec="#fcfcfb", mew=1.0, label=nm)
    ax.set_xscale("log")
    ax.set_xticks(P[:, 0])
    ax.set_xticklabels([f"{int(x)}" for x in P[:, 0]])
    ax.set_ylim(0, 11)
    ax.set_xlabel("Radius of the portfolio, km")
    ax.set_ylabel(f"Effective number of projects {MEFF}")
    ax.set_title(f"b  Pilot: {MEFF} against radius")
    ax.legend(loc="lower right")
    m_ind = nums(next(l for l in read("90") if l.strip().startswith("独立")))[2]
    ax.text(0.02, 0.97, f"Independence: {MEFF} = {m_ind:.0f} for the full set of 1803 cells", transform=ax.transAxes, va="top", fontsize=7, color=INK2)
    ax = axs[2]
    ax.plot(P[:, 0], P[:, 3], color=CAT[0], marker="o", ms=4.5, mec="#fcfcfb", mew=1.0, label="φ = 0 + σ")
    ax.plot(P[:, 0], P[:, 6], color=CAT[1], marker="o", ms=4.5, mec="#fcfcfb", mew=1.0, label="φ = 0.9 + σ")
    ax.plot(P[:, 0], P[:, 4], color=CAT[0], lw=1.2, ls=(0, (3, 2)))
    ax.plot(P[:, 0], P[:, 7], color=CAT[1], lw=1.2, ls=(0, (3, 2)))
    ax.plot([], [], color=MUTED, marker="o", ms=4.5, label=f"{AR}, β = 0.95")
    ax.plot([], [], color=MUTED, lw=1.2, ls=(0, (3, 2)), label=f"{PHIS}/E[L], c = 0.10")
    ax.set_xscale("log")
    ax.set_xticks(P[:, 0])
    ax.set_xticklabels([f"{int(x)}" for x in P[:, 0]])
    ax.set_ylim(1.0, max(P[:, [3, 4, 6, 7]].max() * 1.04, 1.75))
    ax.set_xlabel("Radius of the portfolio, km")
    ax.set_ylabel("Ratio")
    ax.set_title("c  Pilot: premium and buffer")
    ax.legend(loc="upper right")
    note(fig, "a: annual events ≥ 1% of canopy, two-scale fits of Remark footprint (scripts 67, 70); the floor is lower for larger events. "
              "b, c: Pacific-states pilot (SSP3-7.0, uniform afforestation within radius D of 20 random centres, median), century-scale correlation "
              "ρ_H of Remark horizon-scale.")
    fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=2.0)
    save(fig, "res_03_diversification_floor")


def fig04():
    S = read("83")
    rows = [nums(l) for l in section(S, "一", "二") if l.strip() and l.split()[0][0].isdigit()]
    B = np.array([r for r in rows if len(r) == 16])
    ra = B[:, 0]
    phis = [0.0, 0.5, 0.8, 0.9, 0.95]
    sig = np.array([nums(l) for l in section(S, "二", "三") if l.strip().startswith("σ =")])
    chk = {"A": [], "B": []}
    for l in section(S, "三", "读法"):
        if ("A+C" in l or "B+C" in l) and len(nums(l)) >= 8:
            v = nums(l)
            chk["A" if "A+C" in l else "B"].append((v[0], v[1], v[5]))
    R81 = []
    for l in section(read("81"), "一", "二"):
        t = l.split()
        if t and t[0][0].isdigit() and len(nums(l)) >= 7:
            v = nums(l)
            R81.append([v[0]] + v[-6:])
    R81 = np.array(R81)
    fig, axs = plt.subplots(1, 4, figsize=(13.5, 3.7), gridspec_kw=dict(width_ratios=[1.15, 1, 1.15, 0.85]))
    ax = axs[0]
    cols = ramp(5, 1, 6)
    for k, (phi, cl) in enumerate(zip(phis, cols)):
        ax.plot(ra, B[:, 1 + 3 * k + 1], color=cl, marker="o", ms=3.5, mec="#fcfcfb", mew=0.8)
        end_label(ax, ra[-1], B[-1, 1 + 3 * k + 1], f"φ = {phi:g}", dx=5, dy=(k - 2) * 9, color=INK2)
    ax.plot([0, 1], [0, 1], color=INK2, lw=1.0, ls=(0, (4, 2)))
    diag = ax
    ax.set_xlim(0, 1.18)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlabel(f"Annual latent correlation {RA_}")
    ax.set_ylabel(f"Century-equivalent correlation g({RA_}; φ)")
    ax.set_title("a  Persistence (option B)")
    ax = axs[1]
    for k, (p, cl) in enumerate(zip((0.1, 0.3, 0.5), ramp(3, 2, 6))):
        ax.plot(sig[:, 0], sig[:, 1 + k], color=cl, marker="o", ms=3.5, mec="#fcfcfb", mew=0.8)
        end_label(ax, sig[-1, 0], sig[-1, 1 + k], f"p = {p:g}", dx=5)
    for s, nm in ((0.31, "fire σ"), (0.44, "other σ")):
        ax.axvline(s, color=NEUTRAL, lw=0.8, zorder=1)
        ax.text(s, 0.43, nm, rotation=90, ha="right", va="top", fontsize=7, color=INK2)
    ax.set_xlim(0, 1.15)
    ax.set_ylim(0, 0.45)
    ax.set_xlabel("Spread σ of the shared hazard multiplier")
    ax.set_ylabel(f"Equivalent latent correlation {RC_}")
    ax.set_title("b  Shared multiplier (option C)")
    ax = axs[2]
    x = np.arange(len(R81))
    ax.plot(x, R81[:, 3], color=CAT[0], marker="o", ms=4.5, mec="#fcfcfb", mew=1.0, label=f"{AR}, β = 0.95")
    ax.plot(x, R81[:, 4], color=CAT[1], marker="o", ms=4.5, mec="#fcfcfb", mew=1.0, label=f"{AR}, β = 0.99")
    ax.plot(x, R81[:, 5], color=CAT[2], marker="o", ms=4.5, mec="#fcfcfb", mew=1.0, label=f"{PHIS}/E[L], c = 0.10")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{v:g}" for v in R81[:, 0]])
    ax.set_xlabel("AR(1) persistence φ of annual shocks")
    ax.set_ylabel("Ratio")
    ax.set_ylim(1.0, 2.9)
    ax.set_title("c  Synthetic portfolio")
    ax.legend(loc="upper left")
    ax.text(x[-1], 1.05, "plan before:\nφ = 1", ha="center", va="bottom", fontsize=7, color=INK2)
    ax = axs[3]
    a, b = np.array(chk["A"]), np.array(chk["B"])
    for k, (phi, cl) in enumerate(zip((0.0, 0.9, 1.0), (CAT[0], CAT[1], CAT[2]))):
        mk = a[:, 0] == phi
        ax.scatter(a[mk, 2], b[mk, 2], s=28, color=cl, edgecolor="#fcfcfb", lw=1.0, zorder=3, label=f"φ = {phi:g}")
    ax.plot([1.1, 2.4], [1.1, 2.4], color=INK2, lw=1.0, ls=(0, (4, 2)))
    ax.set_xlim(1.1, 2.4)
    ax.set_ylim(1.1, 2.4)
    ax.set_aspect("equal")
    ax.set_xlabel("Year-by-year simulation (A + C)")
    ax.set_ylabel(f"One draw with {RH_} (B + C)")
    ax.set_title(f"d  Check: {AR}, β = 0.95")
    ax.legend(loc="upper left", title="each: σ = 0, 0.3, 0.6", title_fontsize=7)
    note(fig, "ρ_H = ρ_σ + (1 − ρ_σ)·g(ρ_a; φ) (Remark horizon-scale). a: two cells with century reversal probability 0.3; the e-folding time −1/ln φ "
              "is 1, 4, 9 and 19 years for φ = 0.5, 0.8, 0.9, 0.95.\nb: σ markers are the North American forest values used in the pilot "
              "(ISIMIP3b fire, CMIP6 drought). c, d: 24 × 24 grid, European annual correlation, century reversal probability 0.10–0.50 (scripts 81, 83).")
    fig.tight_layout(rect=(0, 0.09, 1, 1), w_pad=1.6)
    fig.canvas.draw()
    p0, p1 = diag.transData.transform((0.2, 0.2)), diag.transData.transform((0.6, 0.6))
    ang = np.degrees(np.arctan2(p1[1] - p0[1], p1[0] - p0[0]))
    diag.text(0.36, 0.39, "φ = 1 (annual = century)", rotation=ang, rotation_mode="anchor", ha="center", va="bottom",
              fontsize=7.5, color=INK2)
    save(fig, "res_04_horizon_correlation")


def fig10():
    m80 = _load("m80", "80_au_validation.py")
    frac, years, lat, lon, forest, land = m80.au_forest_cells()
    keep = years <= 2023
    frac, years = frac[keep], years[keep]
    lf = (frac[:, forest] * 256.0).sum(1)
    sp = m80.spei_series({(int(y), 6) for y in years}, lat=lat[forest], lon=lon[forest])
    x6 = np.array([sp[(int(y), 6)] for y in years])
    au, aty, ayt = m80.evaluate(list(years), lf, {"cond": x6}, 2000)
    g = np.load("out/g10_retro.npz")
    cy, ca = g["years"], g["annual"]
    msp = m80.spei_series({(int(y), 5) for y in cy}, box=m80.CA)
    c5 = np.array([msp[(int(y), 5)] for y in cy])
    ca_, cty, cyt = m80.evaluate(list(cy), ca, {"cond": c5}, 2010)
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw=dict(width_ratios=[1.5, 1]))
    meth = (("对数正态", "Lognormal 95% quantile (framework margin)", CAT[0], "-"),
            ("cond", "Conditioned on pre-season SPEI", CAT[2], "-"),
            ("固定比例", "Fixed proportion (protocol proxy)", CAT[1], "-"))
    for ax, out, ty, yt, unit, title, sc in ((axs[0], au, aty, ayt, 1e3, "a  Australia, forest burned area (fire years 2000–2023)", "thousand km²"),
                                            (axs[1], ca_, cty, cyt, 1e3, "b  California, burned area (2010–2024)", "thousand km²")):
        q0 = out["对数正态"]["q"]
        ok = yt <= q0
        ax.bar(ty, yt / unit, width=0.72, color=np.where(ok, "#d6d5cf", "#898781"), zorder=2)
        for key, nm, cl, ls in meth:
            r = out[key]
            ax.step(ty, r["q"] / unit, where="mid", color=cl, lw=1.8, zorder=3,
                    label=f"{nm}: covers {r['cover']}/{r['n']}, QS {r['qs'] / unit:.2f}")
        ax.set_title(title)
        ax.set_ylabel(f"Annual loss, {sc}")
        ax.set_xlim(ty[0] - 0.7, ty[-1] + 0.7)
        ax.legend(loc="upper left", fontsize=7)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylim(0, 95)
    axs[1].set_ylim(0, axs[1].get_ylim()[1] * 1.45)
    note(fig, "Each year's buffer is set from the record up to the year before (rolling, training from 1990 in Australia and 2000 in California); dark bars "
              "exceed the lognormal buffer. QS: quantile score of the 95% forecast, lower is better.\nThe fixed proportion is the historical mean × 1.18, a "
              "portfolio-level proxy for current protocols, not recorded contributions (scripts 34, 80; §4.6).")
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.0)
    save(fig, "res_10_retrospective")


def fig11():
    S = read("97")
    h3b = [nums(l) for l in section(S, "H3b", "  （") if l.strip() and l.split()[0].isdigit()]
    h6 = [nums(l)[-6:] for l in section(S, "H6", "读法") if "│" in l and not l.strip().startswith("组合")]
    names = ["All 1803 cells", "California", "Oregon", "Washington", "N. California, r = 250 km", "N. California, r = 50 km",
             "C. Oregon, r = 250 km", "C. Oregon, r = 50 km"]
    h6 = np.array(h6)
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 3.8), gridspec_kw=dict(width_ratios=[1, 1.35]))
    ax = axs[0]
    x = np.arange(2)
    w = 0.36
    for k, (nm, cl) in enumerate((("Design (historical hazard)", NEUTRAL), ("Realised (SSP3-7.0 hazard)", CAT[1]))):
        v = [r[4 if k == 0 else 6] for r in h3b]
        bars = ax.bar(x + (k - 0.5) * w, v, width=w - 0.04, color=cl, label=nm, zorder=2)
        for b_, vv in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, vv + 0.1, f"{vv:.1f}%", ha="center", va="bottom", fontsize=7.5, color=INK2)
    for k, r in enumerate(h3b):
        ax.text(x[k], max(r[4], r[6]) + 0.75, f"share × {r[7]:.2f}", ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(r[0])}-year horizon" for r in h3b])
    ax.set_ylim(0, max(max(r[4], r[6]) for r in h3b) * 1.6)
    ax.set_ylabel("Share of expected loss from\nnon-fire disturbance, %")
    ax.set_title("a  H3b: portfolio sited on historical hazard")
    ax.legend(loc="upper left")
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    y = np.arange(len(names))[::-1]
    for i in range(len(names)):
        ax.plot([h6[i, 3], h6[i, 1]], [y[i], y[i]], color="#d6d5cf", lw=2.0, zorder=1)
    ax.scatter(h6[:, 1], y, s=34, color=NEUTRAL, edgecolor="#fcfcfb", lw=1.0, zorder=3, label="Independent reversals")
    ax.scatter(h6[:, 3], y, s=34, color=CAT[0], edgecolor="#fcfcfb", lw=1.0, zorder=3, label="Correlated (φ = 0.9 + σ)")
    for i in range(len(names)):
        if h6[i, 4] >= 0.004:
            end_label(ax, h6[i, 3], y[i], f"−{h6[i, 4]:.3f}", dx=-6, ha="right")
    ax.axvline(0.78, color=INK2, lw=0.8, ls=(0, (4, 2)))
    ax.text(0.7795, y[0] + 0.55, "no reversal risk: 0.78", ha="right", va="bottom", fontsize=7, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0.705, 0.79)
    ax.set_ylim(-0.6, len(names) - 0.1)
    ax.set_xlabel(f"Attainable confidence ceiling {ETA}")
    ax.set_title("b  H6: reduction of the attainable confidence ceiling")
    ax.legend(loc="upper left")
    ax.grid(axis="y", visible=False)
    note(fig, "Pacific-states pilot, SSP3-7.0. a: two-measure optimum designed with present-day hazard and evaluated under projected hazard "
              f"(fire multiplier 1.46, other 2.23 at 2071–2100);\nat 100 years its realised CVaR is {h3b[1][8]:.2f} × the design limit. "
              "b: Theorem reversal-ceiling, Σ_R from 20 000 scenarios, afforestation only (script 97).")
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    save(fig, "res_11_h3b_h6")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["02", "03", "04", "10", "11"]
    for k in todo:
        globals()[f"fig{k}"]()
