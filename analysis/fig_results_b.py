"""结果图（二）：由 fig_results_compute.py 的试点计算（out/wu/fig_results.npz）画。
  res_05  冷却加权 / 碳加权的期望损失随平均逆转时间（H3）
  res_06  试点最优选址地图（§5.3；H5）
  res_07  边际押金贡献地图与 ACR 对照（推论 spatial-buffer；§5.1）
  res_08  风险溢价期限结构：α^risk/α 随置信度 β 与核算期（H4；§5.6），及 t copula 敏感性（脚本 79b）
  res_09  与现行协议的押金对比（§4.6；H5、H7；脚本 93）
  res_12  第五级检验：高斯闭式、Vasicek 与抽样（§4.7，附录）
"""
import sys
import numpy as np
import pyogrio
import shapely
from scipy.stats import norm, multivariate_normal
from fig_style import (AR, PHIS, DPHI, plt, CAT, BLUE, SEQ, DIV, INK, INK2, MUTED, NEUTRAL, LAND, BORDER, SURF, ramp, read, nums,
                       end_label, note, save)
from matplotlib.colors import Normalize, LinearSegmentedColormap

Z = np.load("out/wu/fig_results.npz")
H = 100


# ---------- 地图 ----------
_OUT = None


def outlines():
    global _OUT
    if _OUT is None:
        meta, _, wkb, f = pyogrio.raw.read("../protocols/inputs/census/cb_2023_us_county_500k.shp", columns=["STUSPS"])
        st, g = f[0], shapely.from_wkb(wkb)
        lines = []
        for s in ("CA", "OR", "WA", "NV", "ID", "AZ", "MT", "UT"):
            u = shapely.union_all(g[st == s]).simplify(0.01)
            for p in getattr(u, "geoms", [u]):
                x, y = p.exterior.xy
                lines.append((s in ("CA", "OR", "WA"), np.asarray(x), np.asarray(y)))
        _OUT = lines
    return _OUT


def grid(v):
    lat, lon = Z["lat"], Z["lon"]
    la0, lo0 = lat.max(), lon.min()
    i = np.rint((la0 - lat) * 6).astype(int)
    j = np.rint((lon - lo0) * 6).astype(int)
    G = np.full((i.max() + 1, j.max() + 1), np.nan)
    G[i, j] = v
    ext = (lo0 - 1 / 12, lo0 + j.max() / 6 + 1 / 12, la0 - i.max() / 6 - 1 / 12, la0 + 1 / 12)
    return G, ext


def mapax(ax, v, cmap, norm_, title, label, ticks=None, ticklabels=None, extend="neither"):
    G, ext = grid(v)
    ax.set_facecolor(SURF)
    im = ax.imshow(G, extent=ext, cmap=cmap, norm=norm_, origin="upper", interpolation="nearest", zorder=1)
    for main, x, y in outlines():
        ax.plot(x, y, color=BORDER if main else "#c9c8c1", lw=0.5 if main else 0.35, zorder=2)
    ax.set_xlim(-125, -116.3)
    ax.set_ylim(32.4, 49.1)
    ax.set_aspect(1 / np.cos(np.deg2rad(41)))
    ax.grid(False)
    ax.set_xticks([-124, -120, -116])
    ax.set_xticklabels(["124°W", "120°W", "116°W"])
    ax.set_yticks([34, 38, 42, 46])
    ax.set_yticklabels(["34°N", "38°N", "42°N", "46°N"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=9)
    cb = plt.colorbar(im, ax=ax, orientation="horizontal", fraction=0.045, pad=0.06, aspect=24, extend=extend)
    cb.outline.set_linewidth(0.4)
    cb.outline.set_edgecolor("#c3c2b7")
    cb.ax.tick_params(labelsize=7, length=2, color="#898781")
    if ticks is not None:
        cb.set_ticks(ticks)
        if ticklabels is not None:
            cb.set_ticklabels(ticklabels)
    cb.set_label(label, fontsize=7.3, color=INK2)
    return im


SEQ0 = LinearSegmentedColormap.from_list("seq0", ["#e2e1db"] + BLUE[1:])      # 0 为浅灰（林地格点未部署），非林地为底色


def fig06():
    st = Z["state"]
    fig, axs = plt.subplots(1, 4, figsize=(12.5, 5.6))
    mapax(axs[0], Z["p"], SEQ, Normalize(0, 0.8), "a  Reversal probability by 2120", "P(reversal by 2120), SSP3-7.0", extend="max")
    uf, us, ua = Z["uf_both"], Z["us_both"], Z["uf_aff"]
    sh = lambda u: "/".join(f"{u[st == k].sum() / u.sum():.0%}" for k in range(3))
    mapax(axs[1], uf, SEQ0, Normalize(0, 1), "b  Afforestation, two measures", f"Units per cell (CA/OR/WA {sh(uf)})")
    mapax(axs[2], us, SEQ0, Normalize(0, 1), "c  Soil carbon, two measures", f"Units per cell (CA/OR/WA {sh(us)})")
    mapax(axs[3], ua, SEQ0, Normalize(0, 1), "d  Afforestation only", f"Units per cell (CA/OR/WA {sh(ua)})")
    note(fig, "Pacific-states pilot (1803 forest cells, 1/6°, 2021–2120, SSP3-7.0, φ = 0.9 + σ): minimum cost subject to expected delivered "
              "cooling ≥ 25% of full afforestation and CVaR_0.95 ≤ 1.2 × its attainable minimum.\nUnit costs are uniform (IPCC AR6 midpoints, "
              "γ = 1.6), so siting is driven by risk alone; soil carbon has no reversal events, only drought-driven attrition (scripts 90, 96). "
              "Cells: CA/OR/WA = 37%/34%/29%.")
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.8)
    save(fig, "res_06_pilot_siting")


def fig07():
    mu = Z["mu_phi09s_k"] * 100
    mb = Z["mb_phi09s_k"] * 100
    eu = Z["eul_phi09s_k"] * 100
    acr = Z["acr_lo"]
    mbi = Z["mb_ind_k"] * 100
    fig = plt.figure(figsize=(12.5, 5.6))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.35])
    axs = [fig.add_subplot(gs[0, k]) for k in range(4)]
    nb = Normalize(0, 80)
    mapax(axs[0], mu, SEQ, nb, "a  Expected loss of the cell", "% of credited carbon, by 2120", extend="max")
    mapax(axs[1], mb, SEQ, nb, "b  Marginal buffer contribution", f"{DPHI}, % of credited carbon (c = 0.10)", extend="max")
    mapax(axs[2], acr, SEQ, nb, "c  ACR v2.0 buffer rate", "% of credits (hydrologic 0%)", extend="max")
    ax = axs[3]
    st = Z["state"]
    for k, (nm, cl) in enumerate(zip(("California", "Oregon", "Washington"), CAT[:3])):
        mk = st == k
        ax.scatter(acr[mk], mb[mk], s=6, color=cl, alpha=0.55, lw=0, label=nm, zorder=2)
    ax.plot([0, 100], [0, 100], color=INK2, lw=1.0, ls=(0, (4, 2)), zorder=1)
    end_label(ax, 60, 60, "equal", dx=4, dy=-6)
    ax.set_xlim(10, 70)
    ax.set_ylim(0, 100)
    ax.set_xlabel("ACR v2.0 buffer rate, %")
    ax.set_ylabel("Framework marginal buffer contribution, %")
    ax.set_title("d  Cell by cell", fontsize=9)
    ax.legend(loc="upper left", markerscale=2.5)
    r = np.corrcoef(acr, mb)[0, 1]
    ax.text(0.98, 0.03, f"correlation {r:.2f}\nframework median {np.median(mb):.0f}%, ACR median {np.median(acr):.0f}%",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2, color=INK2)
    ax.set_box_aspect(1.0)
    rr = np.corrcoef(mb, eu)[0, 1]
    note(fig, "Uniform afforestation on all 1803 cells, SSP3-7.0, φ = 0.9 + σ, carbon units (tonnes cancelled at reversal, as the protocols count them). "
              "b: Corollary spatial-buffer, ∂Φ*/∂u = ∂μ_L/∂u + z_0.90 ∂σ_L/∂u, from 12 000 scenarios;\nthe contributions sum to the Gaussian Φ*. "
              f"Euler allocation from scenarios near the quantile, without the Gaussian approximation, correlates {rr:.2f} with b. "
              f"The correlation term adds a median {np.median(mb - mu):.0f} points to the expected loss (a); under independent reversals it would add "
              f"{np.median(Z['mb_ind_k'] - Z['mu_ind_k']) * 100:.1f}. c: WHP 2023 and NIDRM 2012 per cell (script 93).")
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.0)
    save(fig, "res_07_marginal_buffer")


# ---------- 曲线 ----------
def fig05():
    tau, cp, ca = Z["h3_tau"], Z["h3_const_perm"], Z["h3_const_aff"]
    p = Z["h3_p"]
    teq = -H / np.log(1 - np.clip(p, 1e-9, 1 - 1e-9))
    fig, axs = plt.subplots(1, 2, figsize=(12.0, 4.0), gridspec_kw=dict(width_ratios=[1, 1.3]))
    ax = axs[0]
    ts = np.arange(H) + 0.5
    dl = Z["dl"] / Z["binf"]
    A = (1 - np.exp(-ts / 28)) / (1 - np.exp(-H / 28))
    ax.plot(ts, dl, color=CAT[1], label="Afforestation, cooling lost Δ(t)/b∞")
    ax.plot(ts, A, color=CAT[1], lw=1.2, ls=(0, (3, 2)), label="Afforestation, carbon lost A(t)/A(T)")
    import importlib.util as ilu
    sp = ilu.spec_from_file_location("m90", "90_plan_portfolio_west.py")
    m90 = ilu.module_from_spec(sp)
    sp.loader.exec_module(m90)
    perm = np.array([m90.Psi(H - t) for t in ts]) / m90.Psi(H)
    ax.plot(ts, perm, color=CAT[0], label="Permanent store, cooling lost Ψ(T − t)/Ψ(T)")
    ax.plot(ts, np.ones_like(ts), color=CAT[0], lw=1.2, ls=(0, (3, 2)), label="Permanent store, carbon lost")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7)
    ax.set_xlabel("Year of reversal after deployment, t")
    ax.set_ylabel("Share of the no-reversal amount lost")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.05)
    ax.set_title("a  What a reversal in year t costs (T = 100)")
    ax = axs[1]
    ax.scatter(teq, Z["h3_perm"], s=4, color=CAT[0], alpha=0.35, lw=0, zorder=2)
    ax.scatter(teq, Z["h3_aff"], s=4, color=CAT[1], alpha=0.35, lw=0, zorder=2)
    ax.plot(tau, cp, color=CAT[0], zorder=3, label="One-off permanent store")
    ax.plot(tau, ca, color=CAT[1], zorder=3, label="Afforestation (uptake e-folding 28 years)")
    ax.axhline(1, color=INK2, lw=0.8, ls=(0, (4, 2)))
    ax.text(2.2, 1.04, "cooling and carbon weights equal", fontsize=7, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000])
    ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200", "500", "1000", "2000"])
    ax.set_xlim(2, 2000)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 0.7, 1, 1.5, 2, 3, 5])
    ax.set_yticklabels(["0.5", "0.7", "1", "1.5", "2", "3", "5"])
    ax.set_ylim(0.45, 7)
    from matplotlib.ticker import NullFormatter
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("Mean reversal time τ under a constant hazard, years")
    ax.set_ylabel("Cooling-weighted / carbon-weighted\nexpected loss")
    ax.set_title("b  H3: the time weighting of reversal risk")
    ax.scatter([], [], s=12, color=MUTED, label="Pilot cells (τ with the same century probability)")
    ax.legend(loc="upper right")
    note(fig, "a: cooling lost by an afforestation store when it reverses in year t (Definition cooling-loss, Ψ with carbon–climate feedback) and the carbon "
              "lost, both relative to the store's no-reversal value. Early reversals lose cooling not yet taken up,\nso the cooling share exceeds the carbon "
              "share. b: curves under a constant hazard 1/τ; points are the 1803 pilot cells under SSP3-7.0, whose rising hazard moves reversals later "
              "and lowers the ratio (script 97).")
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    fig.canvas.draw()
    save(fig, "res_05_cooling_vs_carbon")


def fig08():
    b = Z["betas"]
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 4.0))
    ax = axs[0]
    sets = (("ind", "Independent", NEUTRAL), ("phi1", "φ = 1, annual correlation as century (before)", CAT[3]),
            ("phi0s", "φ = 0 + σ", CAT[0]), ("phi09s", "φ = 0.9 + σ (main)", CAT[1]), ("phi1s", "φ = 1 + σ", CAT[2]))
    for k, nm, cl in sets:
        ax.plot(b, Z[f"ratio100_{k}"], color=cl, label=nm, lw=2.2 if k == "phi09s" else 1.8)
    ax.set_xlabel("Confidence level β")
    ax.set_ylabel(f"Risk-adjusted compensation ratio {AR}")
    ax.set_xlim(0.5, 0.995)
    top = max(Z[f"ratio100_{k}"].max() for k, _, _ in sets)
    ax.set_ylim(0.95, top * 1.03)
    ax.set_title("a  Against confidence, T = 100 years")
    ax.legend(loc="upper left")
    ax = axs[1]
    T = Z["T_list"]
    for bb, cl in zip((0.90, 0.95, 0.99), ramp(3, 2, 6)):
        k = int(np.argmin(np.abs(b - bb)))
        v = [Z[f"ratioT{t}_phi09s"][k] for t in T]
        ax.plot(T, v, color=cl, marker="o", ms=4.5, mec="#fcfcfb", mew=1.0)
        end_label(ax, T[-1], v[-1], f"β = {bb:.2f}", dx=6)
        vi = [Z[f"ratioT{t}_ind"][k] for t in T]
        ax.plot(T, vi, color=cl, lw=1.1, ls=(0, (3, 2)))
    ax.plot([], [], color=MUTED, marker="o", ms=4.5, label="φ = 0.9 + σ")
    ax.plot([], [], color=MUTED, lw=1.1, ls=(0, (3, 2)), label="Independent")
    ax.set_xticks(T)
    ax.set_xlim(15, 118)
    ax.set_ylim(0.95, top * 1.03)
    ax.set_xlabel("Policy horizon T, years")
    ax.set_ylabel(AR)
    ax.set_title("b  Term structure: against the horizon")
    ax.legend(loc="upper left")
    pr = [float(Z[f"pT{t}"]) for t in T]
    ax.text(0.98, 0.97, "median reversal probability\nby T: " + ", ".join(f"{p:.2f}" for p in pr), transform=ax.transAxes,
            ha="right", va="top", fontsize=6.8, color=INK2)
    ax = axs[2]
    rows = {}
    for l in read("79b"):
        if "solved" in l:
            v = nums(l)
            rows[l.split("solved")[0].strip()] = v[-7:-2]
    bt = [0.50, 0.75, 0.90, 0.95, 0.99]
    for (nm, lab, cl, ls) in (("欧洲 高斯", "Europe, Gaussian", CAT[0], "-"), ("欧洲 t(ν=4)", "Europe, t (ν = 4)", CAT[0], (0, (3, 2))),
                              ("大洋洲 高斯", "Oceania, Gaussian", CAT[1], "-"), ("大洋洲 t(ν=2.5)", "Oceania, t (ν = 2.5)", CAT[1], (0, (3, 2)))):
        key = next(k for k in rows if k.startswith(nm))
        ax.plot(bt, rows[key], color=cl, ls=ls, marker="o", ms=4, mec="#fcfcfb", mew=0.8, label=lab)
    ax.set_xlabel("Confidence level β")
    ax.set_ylabel(AR)
    ax.set_xlim(0.48, 1.0)
    ax.set_title("c  Copula family (synthetic 24 × 24 grid)")
    ax.legend(loc="upper left")
    note(fig, "α^risk/α = mean delivered cooling / its (1 − β) quantile. a, b: Pacific-states pilot, uniform afforestation on 1803 cells, SSP3-7.0, "
              "12 000 (a) and 10 000 (b) scenarios; for each horizon T the reversal probabilities, the T-year transfer g(ρ_a; φ) and Ψ(T − t) are recomputed.\n"
              "c: t copula matched to the Gaussian at the portfolio's own reversal probability (0.32), so the two differ only in the tail "
              "(Remark tail-dependence, script 79b).")
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.0)
    save(fig, "res_08_risk_premium")


def fig09():
    S = read("93")
    i = next(k for k, l in enumerate(S) if l.startswith("相关 φ=0.9 + σ"))
    rows = [nums(l.split("│", 1)[1]) for l in S[i + 2:i + 5]]
    names = ["All 1803 cells", "California only", f"Cells of {int(Z['carb_nproj'])} CARB projects"]
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axs[0]
    y = np.arange(3)[::-1] * 1.0
    for k, (r, yy) in enumerate(zip(rows, y)):
        acr_lo, acr_hi, ver, el_k, el_c, f1, f2, f3, pa, pv = r
        ax.plot([acr_lo, acr_hi], [yy + 0.22] * 2, color=CAT[1], lw=6, solid_capstyle="round", zorder=2)
        ax.scatter([ver], [yy + 0.22], s=40, color=CAT[3], edgecolor="#fcfcfb", lw=1, zorder=3)
        ax.plot([f3, f1], [yy - 0.18] * 2, color=CAT[0], lw=6, solid_capstyle="round", zorder=2)
        ax.scatter([f2], [yy - 0.18], s=30, color="#fcfcfb", edgecolor=CAT[0], lw=1.6, zorder=3)
        ax.scatter([el_k], [yy - 0.18], s=40, marker="|", color=INK, lw=1.6, zorder=4)
        ax.text(max(f1, acr_hi) + 1.2, yy, f"P(ACR pool exhausted) {pa:.0f}%\nP(Verra pool exhausted) {pv:.0f}%", va="center", fontsize=7.2, color=INK2)
    ax.scatter([], [], s=40, color=CAT[3], label="Verra v5.0 (lower bound)")
    ax.plot([], [], color=CAT[1], lw=6, label="ACR v2.0 (flood zones from NFHL)")
    ax.plot([], [], color=CAT[0], lw=6, label=f"Framework {PHIS}, c = 0.162 to 0.054 (dot 0.10)")
    ax.scatter([], [], s=40, marker="|", color=INK, label="Expected loss")
    ax.set_yticks(y)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 68)
    ax.set_ylim(-0.6, 3.05)
    ax.set_xlabel("Buffer, % of credited carbon")
    ax.set_title("a  Protocol buffers against the framework on the same portfolios")
    ax.legend(loc="upper left", ncol=2, fontsize=7)
    ax.grid(axis="y", visible=False)
    ax = axs[1]
    M = len(Z["lat"])
    L = Z["Lk_phi09s"] / (M * float(Z["Afull"])) * 100
    Li = Z["Lk_ind"] / (M * float(Z["Afull"])) * 100
    bins = np.linspace(15, 50, 71)
    ax.hist(L, bins=bins, color=BLUE[3], zorder=2, label="φ = 0.9 + σ")
    ax.hist(Li, bins=bins, histtype="step", color=INK2, lw=1.2, zorder=3, label="Independent reversals")
    r = rows[0]
    ax.axvspan(r[0], r[1], color=CAT[1], alpha=0.18, lw=0, zorder=1)
    ax.axvline(r[2], color=CAT[3], lw=1.6, zorder=3)
    ax.axvline(np.quantile(L, 0.9), color=CAT[0], lw=1.6, ls=(0, (3, 2)), zorder=3)
    top = ax.get_ylim()[1]
    ax.text(r[1] + 0.3, top * 0.92, "ACR", color=INK2, fontsize=7.5)
    ax.text(r[2] + 0.3, top * 0.92, "Verra", color=INK2, fontsize=7.5)
    ax.text(np.quantile(L, 0.9) + 0.3, top * 0.92, f"{PHIS}, c = 0.10", color=INK2, fontsize=7.5)
    ax.set_xlabel("Carbon cancelled by 2120, % of credited carbon")
    ax.set_ylabel("Scenarios")
    ax.set_title("b  Loss distribution, all cells")
    ax.legend(loc="upper left", bbox_to_anchor=(0.1, 0.86))
    ax.grid(axis="x", visible=False)
    note(fig, "Pacific-states pilot, uniform afforestation, SSP3-7.0, φ = 0.9 + σ; each 1/6° cell treated as a project. ACR: WHP 2023, NIDRM 2012, "
              "hydrologic from FEMA NFHL county files, 0% or 5% in counties not downloaded; Verra: internal and external risk set to 0, so a lower bound.\n"
              "Exhaustion probability: share of scenarios in which carbon cancelled within 100 years exceeds the pool (scripts 93, 99, 121).")
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    save(fig, "res_09_protocol_buffers")


def fig12():
    rng = np.random.default_rng(12)
    M, p, rho, K = 2000, 0.3, 0.1, 20000
    zp = norm.ppf(p)
    X = rng.standard_normal(K)
    q = norm.cdf((zp - np.sqrt(rho) * X) / np.sqrt(1 - rho))
    frac = rng.binomial(M, q) / M
    p2 = multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([zp, zp])
    sd = np.sqrt(p * (1 - p) / M + (M - 1) / M * (p2 - p * p))
    x = np.linspace(0.02, 0.85, 600)
    zx = norm.ppf(x)
    vas = np.sqrt((1 - rho) / rho) * np.exp(0.5 * zx ** 2 - (np.sqrt(1 - rho) * zx - zp) ** 2 / (2 * rho))
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9))
    ax = axs[0]
    ax.hist(frac, bins=np.linspace(0, 0.85, 86), density=True, color="#d6d5cf", zorder=1, label="Simulated indicators (20 000)")
    ax.plot(x, norm.pdf(x, p, sd), color=CAT[1], label="Gaussian closed form", zorder=3)
    ax.plot(x, vas, color=CAT[0], ls=(0, (3, 2)), label="Vasicek large-portfolio limit", zorder=3)
    ax.set_xlim(0, 0.85)
    ax.set_xlabel("Fraction of projects reversed")
    ax.set_ylabel("Density")
    ax.set_title("a  Equicorrelated portfolio: ρ = 0.1, p = 0.3, M = 2000")
    ax.legend(loc="upper right")
    ax.grid(axis="x", visible=False)
    ax = axs[1]
    pr = (np.arange(1, 2001) - 0.5) / 2000
    zq = norm.ppf(pr)
    for k, nm, cl in (("ind", "Pilot, independent", NEUTRAL), ("phi09s", "Pilot, φ = 0.9 + σ", CAT[0])):
        Lk = Z[f"Lc_{k}"].astype(float)
        s = (Lk - Lk.mean()) / Lk.std()
        ax.plot(zq, np.quantile(s, pr), color=cl, lw=2.0, label=nm)
    s = (frac - frac.mean()) / frac.std()
    ax.plot(zq, np.quantile(s, pr), color=CAT[1], lw=2.0, label="Equicorrelated (panel a)")
    ax.plot([-4, 4], [-4, 4], color=INK2, lw=0.9, ls=(0, (4, 2)))
    ax.set_xlim(-3.6, 3.6)
    ax.set_ylim(-3.6, 4.6)
    ax.set_xlabel("Standard normal quantile")
    ax.set_ylabel("Quantile of standardised total loss")
    ax.set_title("b  Normal quantile plot")
    ax.legend(loc="upper left")
    note(fig, "Tier 5 of §4.7. The Gaussian closed form of Corollary cvar-closed holds for a large independent portfolio and fails for a fixed footprint "
              "with correlation, where the loss distribution is skewed;\nthere the Vasicek limit or the scenarios themselves are used "
              "(Remark fixed-footprint-limit; script 98: KS 0.037 against N(0, 1), 0.008 against Vasicek).")
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.5)
    save(fig, "res_12_validation")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["05", "06", "07", "08", "09", "12"]
    for k in todo:
        globals()[f"fig{k}"]()
