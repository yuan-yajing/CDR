"""142 - Pilot analyses recomputed in the main dependence configuration t(0, sigma) (year-by-year engine, t copula,
independent years, shared climate-response multiplier); they were computed before in G(0.9, sigma) by
fig_results_compute.py, scripts 97 and 103.

1 term structure: alpha_risk/alpha on the beta grid at T_H = 100 for independent reversals, t(0, sigma) (12,000
  scenarios), the posterior-predictive set, G(0, sigma), t(0.9, sigma) year by year and t(1, sigma) single draw;
  against the horizon T_H = 20, 30, 50, 75, 100 for t(0, sigma) and independent reversals. With the year-by-year
  engine the scenarios of the whole century serve every horizon: a cell reverses within T_H if its first event
  falls before T_H, and the cooling loss uses the kernel of the horizon (script 97).
2 marginal buffer contributions at c_b/c_u = 0.10 (uniform afforestation and the two-measure optimum): the normal
  form mu_m + z Cov(L_m, L)/sigma_L and the Euler allocation E[L_m | L near its quantile] (scenarios within +-2% of
  the quantile level), in cooling and carbon units (fig_results_compute.marginal).
3 H3b: the two-measure portfolio optimised on present-day hazards evaluated on the SSP3-7.0 hazards (horizons 50 and
  100 years), with common random numbers for the two hazard sets (script 97, part H3b).
4 H6: attainable confidence ceiling with the reversal covariance estimated from the 12,000 scenarios of t(0, sigma)
  (script 97, part H6).
5 tier five: Kolmogorov-Smirnov statistic of the standardised aggregate loss against the normal distribution.
6 cross-mechanism correlation: the fire and other-disturbance fields share Z_t and W_t (rho_x = 1) against
  independent mechanisms; two-measure optimum cost and alpha_risk/alpha at beta = 0.95.
Outputs: out/wu/fig_results_t.npz, out/summary_142.txt (parts 3 and 4 in the format of summary_97)
"""
import importlib.util as ilu
import time
import types
import numpy as np
from scipy.special import ndtr, stdtr
from scipy.stats import norm, kstest


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
m97 = _load("m97", "97_h3_h3b_h6.py")
m131 = _load("m131", "131_annual_engine.py")
frc = _load("frc", "fig_results_compute.py")
H = m90.H
OUT = "out/wu/fig_results_t.npz"
SUMMARY = "out/summary_142.txt"
BETAS, T_LIST, C_BUF = frc.BETAS, frc.T_LIST, frc.C_BUF
A = frc.A
t0 = time.time()


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


def loss_from_T(T, dl, horizon=H):
    hit = T < horizon
    Tc = np.minimum(T, horizon - 1)
    return np.where(hit, dl[Tc], 0.0), np.where(hit, A(Tc + 0.5), 0.0)


def engine_split(Hf, Ho, sig_f, sig_o, D, nu, par, K, seed):
    """Year-by-year engine of script 131 returning the first-event year of each mechanism separately."""
    M = Hf.shape[1]
    rng = np.random.default_rng(seed)
    Lc = np.linalg.cholesky(m131.corr_matrix(D, par) + 1e-9 * np.eye(M))
    out = []
    for Hc, sig in ((Hf, sig_f), (Ho, sig_o)):
        dH = np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0)
        mult = np.exp(sig * rng.standard_normal(K) - sig * sig / 2)
        T = np.full((K, M), H, np.int16)
        alive = np.ones((K, M), bool)
        for t in range(H):
            Z = (Lc @ rng.standard_normal((M, K))).T
            U = stdtr(nu, Z / np.sqrt(rng.chisquare(nu, K) / nu)[:, None])
            ev = alive & (U > np.exp(-mult[:, None] * dH[t][None, :]))
            T[ev] = t
            alive &= ~ev
        out.append(T)
    return out


def engine_xmech(md, D, nu, par, K, seed):
    """Year-by-year engine (script 131) with one annual field and mixing variable shared by both mechanisms."""
    M = md.M
    rng = np.random.default_rng(seed)
    T = np.full((K, M), H, np.int16)
    Lc = np.linalg.cholesky(m131.corr_matrix(D, par) + 1e-9 * np.eye(M))
    dHs = [np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for Hc in (md.Hf, md.Ho)]
    mult = [np.exp(s * rng.standard_normal(K) - s * s / 2) for s in (md.sig_f, md.sig_o)]
    alive = np.ones((K, M), bool)
    for t in range(H):
        Z = (Lc @ rng.standard_normal((M, K))).T
        U = stdtr(nu, Z / np.sqrt(rng.chisquare(nu, K) / nu)[:, None])
        ev = np.zeros((K, M), bool)
        for dH, mu in zip(dHs, mult):
            ev |= U > np.exp(-mu[:, None] * dH[t][None, :])
        ev &= alive
        T[ev & (T > t)] = t
        alive &= ~ev
    return T


def main():
    md = m90.Model("ssp370", 1.0)
    M, c = md.M, md.c
    f = m131.fitted()
    D = m88.gc_dist(c["lat"], c["lon"])
    old = np.load("out/wu/fig_results.npz")
    R = {k: old[k] for k in ("lat", "lon", "state", "acr_lo", "acr_hi", "verra", "carb_cells", "carb_nproj", "r_fire", "r_other",
                             "pf", "po", "p", "bs", "binf", "dl")}
    R.update(betas=BETAS, T_list=np.array(T_LIST), Afull=A(H))
    L = ["=" * 78, "142 - pilot analyses in t(0, sigma) (year-by-year t copula, independent years, shared multiplier)", "=" * 78, ""]
    uni = np.ones(M)
    # 1 term structure at T_H = 100 for the configurations
    sets = {"ind": "indep_k12", "t0": "t_phi0_k12", "tpost": "t_post", "g0": "g_phi0", "t09": "t_phi0.9_ann", "t1s": "t_phi1",
            "g09": "g_phi0.9_ann"}
    TT = {}
    for k, tag in sets.items():
        T = np.load(f"out/wu/engine_{tag}.npz")["T"]
        Lc, Lk = loss_from_T(T, md.dl)
        R[f"Lc_{k}"] = Lc.sum(1).astype(np.float32)
        R[f"Lk_{k}"] = Lk.sum(1).astype(np.float32)
        R[f"ratio100_{k}"] = frc.ratio_curve(M * md.binf - R[f"Lc_{k}"].astype(np.float64))
        if k in ("ind", "t0"):
            TT[k] = T
            for unit, Lm, full in (("c", Lc, md.binf), ("k", Lk, A(H))):
                g, e, mu, chk = frc.marginal(Lm, uni)
                R[f"mb_{k}_{unit}"], R[f"eul_{k}_{unit}"], R[f"mu_{k}_{unit}"] = g / full, e / full, mu / full
                L.append(f"marginal contributions {k}/{unit}: sum normal form {chk['sum_gauss']:.1f} (= mu + z sd {chk['phi_gauss']:.1f}); "
                         f"empirical quantile {chk['phi_emp']:.1f}; sum Euler {chk['sum_euler']:.1f}; corr(normal, Euler) "
                         f"{np.corrcoef(g, e)[0, 1]:.3f}")
            if k == "t0":
                uf = np.load("out/wu/pilot_metrics.npz")["t_phi0_o2_uf"]
                g, e, mu, chk = frc.marginal(Lc, uf)
                R["mb_opt_c"], R["eul_opt_c"], R["uf_opt"] = g / md.binf, e / md.binf, uf
                L.append(f"marginal contributions, two-measure optimum (cooling): sum normal form {chk['sum_gauss']:.1f}, "
                         f"empirical quantile {chk['phi_emp']:.1f}, sum Euler {chk['sum_euler']:.1f}")
                La = Lc @ uni
                ks = kstest((La - La.mean()) / La.std(), "norm")
                R["ks_t0"] = np.array([ks.statistic, 1.36 / np.sqrt(len(La))])
                L.append(f"tier five: KS statistic of the standardised loss {ks.statistic:.3f} against the 5% critical value "
                         f"{1.36 / np.sqrt(len(La)):.3f} ({len(La)} scenarios)")
        log(f"configuration {k}: alpha ratio at 0.95 {R[f'ratio100_{k}'][BETAS.searchsorted(0.95)]:.3f}")
    # horizons
    for T_H in T_LIST:
        binfT, dlT = (md.binf, md.dl) if T_H == H else m97.horizon_cooling(T_H)
        for k in ("ind", "t0"):
            Lc, _ = loss_from_T(TT[k], dlT, T_H)
            R[f"ratioT{T_H}_{k}"] = frc.ratio_curve(M * binfT - Lc @ uni)
        R[f"pT{T_H}"] = np.median((TT["t0"] < T_H).mean(0))
        L.append(f"horizon {T_H:3d}: median reversal probability {R[f'pT{T_H}']:.3f}; alpha ratio at beta 0.95 independent "
                 f"{R[f'ratioT{T_H}_ind'][BETAS.searchsorted(0.95)]:.3f}, t(0, sigma) {R[f'ratioT{T_H}_t0'][BETAS.searchsorted(0.95)]:.3f}, "
                 f"at 0.99 {R[f'ratioT{T_H}_t0'][BETAS.searchsorted(0.99)]:.3f}")
    log("term structure")
    L.append("")
    # 3 H3b (format of summary_97)
    L += ["H3b　按历史危险率选址的组合，在 SSP3-7.0 危险率下的表现（两措施，CVaR 上限按各自危险率的最小可达值 × 1.2）",
          f"  {'核算期':6s} {'倍增因子（火 / 其他，远期中位）':>26s} │ {'设计：火/其他 期望损失份额':>24s} {'实际':>14s} {'其他份额之比':>10s} │ "
          f"{'实际 CVaR / 设计上限':>16s} {'按情景优化的成本差':>14s}"]
    fn, ff = m88.multipliers(c, "fire", "ssp370")
    on, of = m90.mult_other(c, "ssp370")
    sims = {}
    for tag, (a1, b1, a2, b2) in (("hist", (np.ones(M), np.ones(M), np.ones(M), np.ones(M))), ("proj", (fn, ff, on, of))):
        Hf, pf, _ = m90.path(c["r_fire"], a1, b1)
        Ho, po, mdd = m90.path(c["r_other"], a2, b2)
        Tf, To = engine_split(Hf, Ho, md.sig_f, md.sig_o, D, f["nu"], f["t"], m90.K, 1420)   # common random numbers
        sims[tag] = (Tf, To, mdd)
        log(f"H3b scenarios {tag}")
    for T_H in (50, 100):
        binf, dl = m97.horizon_cooling(T_H) if T_H != H else (md.binf, md.dl)
        out = {}
        for tag, (Tf, To, mdd) in sims.items():
            Tm = np.minimum(Tf, To)
            hit = Tm < T_H
            Lm = np.where(hit, dl[np.minimum(Tm, T_H - 1)], 0.0)
            out[tag] = dict(L=Lm, fire=(Tf <= To) & hit, other=(To < Tf) & hit, bs=m97.soil_T(mdd[:T_H], T_H))
        md_b, md_d = md.binf, md.dl
        md.binf, md.dl = binf, dl
        res = {}
        for tag in ("hist", "proj"):
            md.bs = out[tag]["bs"]
            res[tag] = m90.optimise(md, out[tag]["L"], m90.COST_IPCC, True)
        md.binf, md.dl = md_b, md_d
        u = res["hist"][0]["uf"]
        sh = lambda o: (((o["L"] * o["fire"]) @ u).mean(), ((o["L"] * o["other"]) @ u).mean())
        dsg, act = sh(out["hist"]), sh(out["proj"])
        dsh, ash = dsg[1] / sum(dsg), act[1] / sum(act)
        Lp = out["proj"]["L"] @ u
        cvar = np.sort(Lp)[int(m90.BETA * len(Lp)):].mean()
        L.append(f"  {T_H:4d} 年 {np.median(ff):11.2f} / {np.median(of):.2f}{'':10s} │ {1 - dsh:10.1%} / {dsh:6.1%}  {1 - ash:6.1%} / {ash:5.1%} "
                 f"{ash / max(dsh, 1e-12):10.2f} │ {cvar / res['hist'][1]:16.2f} {(res['hist'][0]['cost'] / res['proj'][0]['cost'] - 1) * 100:+13.1f}%")
        log(L[-1])
    md.bs = m90.Model("ssp370", 1.0).bs
    L.append("")
    # 4 H6
    Tt, Ti = TT["t0"], TT["ind"]
    Lc, _ = loss_from_T(Tt, md.dl)
    Li, _ = loss_from_T(Ti, md.dl)
    mu = md.binf - Lc.mean(0)
    P = m88.m59.xyz(c["lat"], c["lon"])

    def disc(la, lo, Rk):
        q = m88.m59.xyz(np.array([la]), np.array([lo]))
        d = 2 * 6371 * np.arcsin(np.clip(np.linalg.norm(P - q, axis=1) / 2, 0, 1))
        return d <= Rk
    regs = {"全部格点": np.ones(M, bool), "只加州": c["state"] == 0, "只俄勒冈": c["state"] == 1, "只华盛顿": c["state"] == 2,
            "加州北部半径 250 km": disc(40.5, -122.5, 250), "加州北部半径 50 km": disc(40.5, -122.5, 50),
            "俄勒冈中部半径 250 km": disc(44.0, -121.5, 250), "俄勒冈中部半径 50 km": disc(44.0, -121.5, 50)}
    L += [f"H6　可达置信度上限 η_max（定理 reversal-ceiling；无逆转风险时为 {m97.ETA0}；Σ_R 由 {Lc.shape[0]} 个情景估计；只造林）",
          f"  {'组合范围':22s} {'格点':>5s} │ {'独立（解析）':>10s} {'独立（样本）':>10s} {'相关':>8s} │ {'相关使上限降低':>12s} {'最优方向的有效格点':>14s}"]
    for nm, mk in regs.items():
        n = int(mk.sum())
        if n < 3:
            continue
        mus = md.binf - Li[:, mk].mean(0)
        var_i = Li[:, mk].var(0, ddof=1)
        VR_ind = 1 / np.sum(mus ** 2 / np.maximum(var_i, 1e-12))
        VR_is, _, _ = m97.ceiling_VR(Li[:, mk], mus)
        VR_c, d, st = m97.ceiling_VR(Lc[:, mk], mu[mk])
        neff = d.sum() ** 2 / (d ** 2).sum()
        e_i, e_is, e_c = m97.eta(VR_ind), m97.eta(VR_is), m97.eta(VR_c)
        L.append(f"  {nm:22s} {n:5d} │ {e_i:10.3f} {e_is:10.3f} {e_c:8.3f} │ {e_i - e_c:12.3f} {neff:14.0f}")
        log(L[-1])
    L.append("")
    # 6 cross-mechanism correlation
    Tx = engine_xmech(md, D, f["nu"], f["t"], 4000, 1422)
    T0 = np.load("out/wu/engine_t_phi0.npz")["T"]
    rows = []
    for nm, T in (("independent mechanisms (t_phi0)", T0), ("shared field, rho_x = 1", Tx)):
        Lc4, _ = loss_from_T(T, md.dl)
        o, cap = m90.optimise(md, Lc4, m90.COST_IPCC, True)
        a95 = frc.ratio_curve(M * md.binf - Lc4 @ uni)[BETAS.searchsorted(0.95)]
        rows.append((nm, o["cost"] if o["ok"] else np.nan, a95))
        L.append(f"cross-mechanism: {nm:32s} two-measure cost {rows[-1][1]:.0f}, alpha ratio at 0.95 {a95:.3f}")
    L.append(f"cross-mechanism: cost change {100 * (rows[1][1] / rows[0][1] - 1):+.1f}%, alpha change {rows[1][2] - rows[0][2]:+.3f}")
    np.savez_compressed(OUT, **R)
    text = "\n".join(L)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    print(text)
    log("done")


if __name__ == "__main__":
    main()
