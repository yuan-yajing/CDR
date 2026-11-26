"""144 - Multi-region portfolio (script 116) in the main dependence configuration: year-by-year t copula with
independent years and shared climate-response multipliers, replacing the single-draw Gaussian construction with
phi = 0.9 of script 116.

Cells, hazards, multipliers, costs and the optimisation problems are those of script 116 (same 5 x 1,000 cells).
For each mechanism (wildfire, other natural disturbance) and scenario k:
  shared multiplier of region r   M_kr = exp(sigma_r xi_kr - sigma_r^2 / 2), xi_k ~ N(0, Kappa) across regions
                                  (Kappa: correlation of the climate responses across regions, script 115a)
  annual field of region r        Z_t ~ N(0, R_r), R_r the two-scale t-copula correlation of the region (script 143)
                                  W_t ~ chi2_nu_r / nu_r, one per region and year, independent across regions
  event                           F_nu_r(Z_t / sqrt(W_t)) > exp(-M_kr dH_t)
so every cell keeps the reversal-time distribution of its hazard model given the multiplier. Between regions the
annual fields are independent (script 115b: mean latent correlation +0.02); the variant "annual rho across regions"
adds the point estimates of 115b as constant cross-region correlations of Z_t. The variant "phi = 0.9" uses the
persistent engine of scripts 130b/131 with thresholds calibrated for each region's nu.
Outputs: out/summary_144.txt (format of summary_116), out/wu/multi_region_t.npz
"""
import importlib.util as ilu
import os
import time
import numpy as np
from scipy.special import ndtr, stdtr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m116 = _load("m116", "116_multi_region.py")
m130 = _load("m130", "130_tail_dependence.py")
m130b = _load("m130b", "130b_persistence_tables.py")
m90, m88, m112 = m116.m90, m116.m88, m116.m112
REG, NR = m116.REG, m116.NR
SUMMARY, OUT = "out/summary_144.txt", "out/wu/multi_region_t.npz"
K, SEED = m90.K, 1440
FITS = np.load("out/wu/region_tcopula.npz")
PAR = {r: dict(zip(("a1", "l1", "a2", "l2"), m130.rho_of(FITS[f"{r}|theta"][int(np.argmax(FITS[f"{r}|logcl"]))], np.array([1.0]))[1]))
       for r in REG}
NU = {r: float(FITS[f"{r}|nu"]) for r in REG}
_TAB = {}
t0 = time.time()


def log(s):
    print(f"[{(time.time() - t0) / 60:5.1f} min] {s}", flush=True)


def unit_corr(Kp):
    w, V = np.linalg.eigh((Kp + Kp.T) / 2)
    Lk = V * np.sqrt(np.clip(w, 0, None))
    s = np.sqrt((Lk ** 2).sum(1))
    return Lk / s[:, None]


def psd_factor(C):
    """Square root of the nearest positive semi-definite matrix (eigenvalues clipped at zero), rows rescaled to unit
    variance; the constant cross-region blocks can exceed the long-range correlation inside a region."""
    w, V = np.linalg.eigh(C)
    F = V * np.sqrt(np.clip(w, 0, None))
    return F / np.sqrt((F ** 2).sum(1))[:, None]


def ratio_table(nu, phi):
    key = (nu, phi)
    if key not in _TAB:
        _TAB[key] = m130b.calibrate(phi, nu, np.random.default_rng(1441), n=400_000)
    return _TAB[key]


def simulate(md, Hc, mech, kappa="est", sig_on=True, cross_annual=False, phi=0.0, seed=SEED):
    """First-event years (K x M) of one mechanism."""
    M, H = md.M, Hc.shape[0]
    rng = np.random.default_rng(seed)
    dH = np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0)
    sig = m116.SIG[f"{mech}_sigma"] if sig_on else np.zeros(NR)
    Kp = m116.SIG[f"{mech}_kappa"] if kappa == "est" else np.where(np.eye(NR, dtype=bool), 1.0, float(kappa))
    xi = rng.standard_normal((K, NR)) @ unit_corr(Kp).T
    reg = md.c["reg"]
    mult = np.exp(sig[reg][None, :] * xi[:, reg] - sig[reg][None, :] ** 2 / 2)
    blocks = []
    for a, ia in enumerate(md.idx):
        R = m116.two_scale(m88.gc_dist(md.c["lat"][ia], md.c["lon"][ia]), PAR[REG[a]])
        np.fill_diagonal(R, 1.0)
        blocks.append(R)
    if cross_annual:
        C = np.zeros((M, M))
        for a, ia in enumerate(md.idx):
            for b, ib in enumerate(md.idx):
                C[np.ix_(ia, ib)] = blocks[a] if a == b else max(m116.CROSS[a, b], 0.0)
        chol = [(np.arange(M), psd_factor(C))]
    else:
        chol = [(ia, np.linalg.cholesky(blocks[a] + 1e-9 * np.eye(len(ia)))) for a, ia in enumerate(md.idx)]
    a_ = np.sqrt(1 - phi * phi)
    tabs = [ratio_table(NU[r], phi) if phi > 0 else None for r in REG]
    T = np.full((K, M), H, np.int16)
    alive = np.ones((K, M), bool)
    Z = np.empty((K, M))
    G = rng.standard_normal((K, NR))
    for t in range(H):
        for idx, Lc in chol:
            e = (Lc @ rng.standard_normal((len(idx), K))).T
            Z[:, idx] = e if (t == 0 or phi == 0) else phi * Z[:, idx] + a_ * e
        if t > 0:
            G = phi * G + a_ * rng.standard_normal((K, NR)) if phi > 0 else rng.standard_normal((K, NR))
        U = np.empty((K, M))
        for a, ia in enumerate(md.idx):
            nu = NU[REG[a]]
            if np.isfinite(nu):
                W = m130b.w_of_g(G[:, a], nu)
                U[:, ia] = stdtr(nu, Z[:, ia] / np.sqrt(W)[:, None])
            else:
                U[:, ia] = ndtr(Z[:, ia])
        q = 1 - np.exp(-mult * dH[t][None, :])
        if phi > 0:
            for a, ia in enumerate(md.idx):
                q[:, ia] = m130b.inflate(q[:, ia], t, tabs[a])
        ev = alive & (U > 1 - q)
        T[ev & (T > t)] = t
        alive &= ~ev
    return T


def losses_t(md, **kw):
    """Cooling loss per unit (K x M) under the t engine; the second value replaces the latent correlation matrix of
    script 116 and is not used (M_eff is computed on the loss scale)."""
    T = np.minimum(simulate(md, md.Hf, "fire", seed=SEED, **kw), simulate(md, md.Ho, "other", seed=SEED + 1, **kw))
    H = md.Hf.shape[0]
    return np.where(T < H, md.dl[np.minimum(T, H - 1)], 0.0), None


def uniform_loss_scale(md, L, Cf, idx):
    """m116.uniform with the effective number on the loss scale, (sum s_m)^2 / Var(L) for unit deployment."""
    n = len(idx)
    mt = m90.metrics(L[:, idx], np.ones(n), np.zeros(n), md.binf, md.bs[idx], md.p[idx], np.eye(n))
    La = L[:, idx].sum(1)
    s = L[:, idx].std(0)
    mt.update(EL_abs=La.mean(), q90=np.quantile(La, 0.90), meff=s.sum() ** 2 / max(La.var(), 1e-12))
    return mt


m116.uniform = uniform_loss_scale


def main():
    cal = m116.floor_calibration()
    c = m116.cells()
    log(f"cells {c['M']}; regional t fits: " + ", ".join(f"{r} nu {NU[r]:g}" for r in REG))
    md = m116.MultiModel(c)
    L = ["=" * 78, f"144 — 多区域组合：五个大区各 {m116.N_PER} 个 1/6° 林地格点（SSP3-7.0，t copula 逐年、φ = 0 + σ，K = {K}），六种措施", "=" * 78,
         f"野火下限：{m116.FLOOR} × 大区 × 生物群区均值；试点三州 LANDFIRE 下限 / 州均值的中位数：CA {cal[0]:.2f}，OR {cal[1]:.2f}，WA {cal[2]:.2f}",
         "各区 t copula（脚本 143）：" + "，".join(f"{r} ν = {NU[r]:g}，a1 {PAR[r]['a1']:.2f}，l1 {PAR[r]['l1']:.0f} km，a2 {PAR[r]['a2']:.2f}，"
                                              f"l2 {PAR[r]['l2']:.0f} km" for r in REG), ""]
    Lm, Cf = losses_t(md)
    log("main scenarios")
    U, d_tot, d_ul = m116.diversification(md, Lm, Cf)
    L += ["", "一、各大区内均匀造林（每格点一单位，只有造林）与五区合并", m116.UHDR]
    L += [m116.urow(nm, mt) for nm, mt in U.items()]
    L += [f"  五区合并的押金 / 各大区押金之和 = {d_tot:.3f}；只算非预期部分（Φ* − E[L]）= {d_ul:.3f}"]
    print("\n".join(L[-9:]), flush=True)
    L += ["", f"二、最优组合（CVaR ≤ {m116.CAPF:.0%} × 中性目标；每行：成本/格点、各措施占期望交付冷却的份额、风险指标、造林单位按大区的分布）", m116.OHDR]
    opt = {}
    for ex, tag in ((False, "两措施"), (True, "六措施")):
        for k, r in enumerate(REG):
            opt[(tag, r)] = m116.optimum(md, Lm, md.idx[k], ex, 12)
            L.append(m116.orow(f"{tag}，只在{r}", opt[(tag, r)]))
        opt[(tag, "五区")] = m116.optimum(md, Lm, np.arange(md.M), ex, 4)
        L.append(m116.orow(f"{tag}，五区合并", opt[(tag, "五区")]))
        opt[(tag, "试点规则")] = m116.optimum(md, Lm, np.arange(md.M), ex, 4, cap_frac="pilot")
        L.append(m116.orow(f"{tag}，五区，试点 CVaR 规则", opt[(tag, "试点规则")]))
        ok = [opt[(tag, r)] for r in REG]
        if all(o is not None for o in ok) and opt[(tag, "五区")] is not None:
            sc = sum(o["cost"] for o in ok)
            sq = sum(o["q90"] for o in ok)
            pool = np.quantile(sum(Lm[:, md.idx[k]] @ o["uf"] for k, o in enumerate(ok)), 0.90)
            L.append(f"  {tag}：五区合并成本 / 各区单独最优成本之和 = {opt[(tag, '五区')]['cost'] / sc:.3f}；"
                     f"押金 / 各区押金之和 = {opt[(tag, '五区')]['q90'] / sq:.3f}（含造林在大区之间的重新分配）；"
                     f"各区单独最优不变、只共用一个押金池 = {pool / sq:.3f}")
        log(f"optima {tag}")
    L += ["", "三、敏感性（五区合并；均匀造林的风险指标与分散比，两措施最优的成本与造林分区）",
          f"  {'情形':26s} │ {'E[L]/全额':>7s} {'α比.95':>6s} {'Φ*/E[L]':>7s} {'押金/全额':>8s} │ {'分散比 总':>8s} {'非预期':>6s} │ "
          f"{'成本/格点':>7s} {'Φ*/E[L]':>7s} │ " + " ".join(f"{r:>5s}" for r in REG)]

    def vrow(nm, mdx, Lx, Cx):
        U2, dt, du = m116.diversification(mdx, Lx, Cx)
        a = U2["五区"]
        o = m116.optimum(mdx, Lx, np.arange(mdx.M), False, 4)
        tail = (f"{o['cost_cell']:7.2f} {o['buf']:7.2f} │ " + " ".join(f"{v:5.0%}" for v in o["reg_units"])) if o else "求解失败"
        return (f"  {nm:26s} │ {a['EL']:7.3f} {a['r0.95']:6.2f} {a['phi1']:7.2f} {a['q90'] / (a['EL_abs'] / a['EL']):8.1%} │ "
                f"{dt:8.3f} {du:6.3f} │ " + tail), U2

    rows = {}
    L.append(vrow("主口径（κ 取 115a）", md, Lm, Cf)[0])
    del Lm
    for nm, kw in (("κ = 0（共同倍增因子跨区独立）", dict(kappa=0)), ("κ = 1（跨区完全共享）", dict(kappa=1)),
                   ("σ = 0（没有气候响应不确定性）", dict(sig_on=False)), ("跨区年度相关取 115b 点估计", dict(cross_annual=True)),
                   ("φ = 0.9（逐年，阈值标定）", dict(phi=0.9))):
        Lx, Cx = losses_t(md, **kw)
        s, rows[nm] = vrow(nm, md, Lx, Cx)
        L.append(s)
        log(nm)
    for nm, kw in (("野火下限 0（只收缩）", dict(floor=0.0)), ("野火下限 1 × 群区均值", dict(floor=1.0)),
                   ("各区危险率缩放到同一均值", dict(equal_risk=True))):
        mdx = m116.MultiModel(c, **kw)
        Lx, Cx = losses_t(mdx)
        s, rows[nm] = vrow(nm, mdx, Lx, Cx)
        L.append(s)
        log(nm)
    L += ["", "  「各区危险率缩放到同一均值」时的各大区均匀造林：", m116.UHDR] + [m116.urow(nm, mt) for nm, mt in rows["各区危险率缩放到同一均值"].items()]
    L += ["", "读法", "  · 同脚本 116；相关改为各区 t copula 逐年模拟（φ = 0）与共同倍增因子；M_eff 在损失尺度上计算（(Σ s_m)² / Var(L)）"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    o6, o2 = opt[("六措施", "五区")], opt[("两措施", "五区")]
    np.savez(OUT, regions=np.array(REG), lat=c["lat"], lon=c["lon"], reg=c["reg"], p=md.p, pf=md.pf, po=md.po,
             r_fire=c["r_fire"], r_other=c["r_other"], uf6=o6["uf"] if o6 else np.nan, uf2=o2["uf"] if o2 else np.nan,
             uni_q90=np.array([U[r]["q90"] for r in REG + ("五区",)]), uni_el=np.array([U[r]["EL_abs"] for r in REG + ("五区",)]),
             uni_full=np.array([U[r]["EL_abs"] / U[r]["EL"] for r in REG + ("五区",)]), div=np.array([d_tot, d_ul]),
             nu=np.array([NU[r] for r in REG]))
    log("done")


if __name__ == "__main__":
    main()
