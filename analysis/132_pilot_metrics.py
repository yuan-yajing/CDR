"""132 - Pilot metrics under the revised dependence model (reviewer comments 2, 3, 4, 5, 10, 12).

Input: reversal-time scenarios out/wu/engine_<tag>.npz (script 131) on the 1,803 pilot cells.
For uniform afforestation (one unit per cell) and for each configuration:
  cooling loss  L = sum_i Delta(T_i)  and carbon loss  L_C = sum_i A(T_i)  (stock lost at reversal; A(t) = 1 - e^{-t/28})
  expected loss, SD and the ratio of the SD to its value for independent cells with the same margins;
  one effective number M_eff = M (sd_indep / sd)^2 on the loss scale (= M / (1 + (M - 1) rho_bar_L) for equal
  projects), so that SD ratio = sqrt(M / M_eff);
  CVaR_beta and VaR_beta at beta = 0.90, 0.95, 0.99;
  newsvendor buffer Phi*(c) = (1 - c)-quantile of L for c = c_b/c_u on a grid, as a share of the expected loss and
  of the no-reversal cooling (cooling units) or of the credited stock (carbon units);
  risk-adjusted ratio alpha_risk/alpha at beta = 1 - c, i.e. mean delivered cooling over its c-quantile.
Optimum (two measures; six measures, script 112's solver) with CVaR_0.95 <= 1.2 x the afforestation-only minimum.
Outputs: out/summary_132.txt, out/wu/pilot_metrics.npz
"""
import sys
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_132.txt"
OUT = "out/wu/pilot_metrics.npz"
TAGS = ("indep", "t_phi0", "g_phi0", "t_phi0_nosig", "g_phi0_nosig", "g_phi0_single", "g_phi09", "g_phi1", "t_phi1",
        "t_phi0.3_ann", "t_phi0.5_ann", "t_phi0.7_ann", "t_phi0.8_ann", "t_phi0.9_ann", "t_phi0.95_ann", "g_phi0.9_ann",
        "t_post")
NO_OPT = {"g_phi0_single", "t_phi0.3_ann", "t_phi0.5_ann", "t_phi0.7_ann", "t_phi0.8_ann", "t_phi0.95_ann"}   # metrics only
CGRID = np.array([0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30, 0.50])
BETAS = (0.90, 0.95, 0.99)


def cvar(x, b):
    q = np.quantile(x, b)
    return q + np.mean(np.maximum(x - q, 0)) / (1 - b)


def losses(T, dl, H, tau_g=28.0):
    hit = T < H
    Lc = np.where(hit, dl[np.minimum(T, H - 1)], 0.0)
    A = 1 - np.exp(-(np.minimum(T, H - 1) + 0.5) / tau_g)
    Lk = np.where(hit, A, 0.0)
    return Lc, Lk


def uniform_metrics(Lc, Lk, binf, sd_ind=None):
    M = Lc.shape[1]
    out = {}
    for unit, Lm, full in (("cool", Lc, M * binf), ("carb", Lk, M * (1 - np.exp(-100 / 28.0)))):
        L = Lm.sum(1)
        mu, sd = L.mean(), L.std()
        s_cell = Lm.std(0)
        Mw = s_cell.sum() ** 2 / np.sum(s_cell ** 2)   # weighted number of projects, (sum s_m)^2 / sum s_m^2
        r = dict(EL=mu / full, sd=sd / full, var={b: np.quantile(L, b) / full for b in BETAS},
                 cvar={b: cvar(L, b) / full for b in BETAS},
                 buf_EL=np.array([np.quantile(L, 1 - c) / mu for c in CGRID]),
                 buf_full=np.array([np.quantile(L, 1 - c) / full for c in CGRID]))
        Dv = full - L
        r["alpha"] = np.array([Dv.mean() / np.quantile(Dv, c) for c in CGRID])
        if sd_ind is not None:
            r["sd_ratio"] = sd / sd_ind[unit]
            r["meff"] = Mw * (sd_ind[unit] / sd) ** 2   # M_eff = M_w Var_perp / Var (loss scale)
        r["Mw"] = Mw
        out[unit] = r
    return out


def main(tags):
    m90 = _load("m90", "90_plan_portfolio_west.py")
    m112 = _load("m112", "112_six_measures.py")
    md = m90.Model("ssp370", 1.0)
    H = m90.H
    from scipy.cluster.vq import kmeans2
    xy = np.c_[md.c["lat"], md.c["lon"] * np.cos(np.deg2rad(md.c["lat"]))]
    _, lab = kmeans2(xy, 12, minit="++", seed=96)
    res, save = {}, {"cgrid": CGRID}
    sd_ind = None
    L_ = ["132 pilot metrics (uniform afforestation; then optima)", ""]
    for tag in tags:
        z = np.load(f"out/wu/engine_{tag}.npz")
        Lc, Lk = losses(z["T"], md.dl, H)
        if tag == "indep":
            sd_ind = {"cool": Lc.sum(1).std(), "carb": Lk.sum(1).std()}
        um = uniform_metrics(Lc, Lk, md.binf, sd_ind)
        res[tag] = dict(uniform=um)
        for unit in ("cool", "carb"):
            r = um[unit]
            for k in ("buf_EL", "buf_full", "alpha"):
                save[f"{tag}_{unit}_{k}"] = r[k]
            save[f"{tag}_{unit}_scal"] = np.array([r["EL"], r["sd"], r.get("sd_ratio", 1.0), r.get("meff", np.nan),
                                                   *[r["var"][b] for b in BETAS], *[r["cvar"][b] for b in BETAS]])
            save[f"{tag}_{unit}_Mw"] = np.float64(r["Mw"])
        save[f"{tag}_Lc_total"] = Lc.sum(1).astype(np.float32)
        save[f"{tag}_Lk_total"] = Lk.sum(1).astype(np.float32)
        # optima (skip for the check configuration)
        if tag not in NO_OPT:
            o2, _ = m90.optimise(md, Lc, m90.COST_IPCC, True)
            o6 = m112.solve(md, Lc, m112.COST_IPCC, labels=lab)
            o6n = m112.solve(md, Lc, m112.COST_IPCC, labels=lab, risk=False)
            res[tag].update(o2=o2, o6=o6, o6n=o6n)
            if o6 is not None:
                save[f"{tag}_o6_share"] = np.array([o6["share"].get(k, 0) for k in ("forest", "soil") + m112.EXTRA])
                save[f"{tag}_o6_uf"] = o6["uf"]
            if o2["ok"]:
                save[f"{tag}_o2_uf"], save[f"{tag}_o2_us"] = o2["uf"], o2["us"]
        c = um["cool"]; k = um["carb"]
        L_.append(f"{tag:14s} cooling: E[L] {c['EL']:.3f}  SD {c['sd']:.4f}  SDratio {c.get('sd_ratio', 1):5.2f}  Meff {c.get('meff', np.nan):7.1f}  "
                  f"CVaR.95 {c['cvar'][0.95]:.3f} CVaR.99 {c['cvar'][0.99]:.3f}  buf/EL c=.05 {c['buf_EL'][4]:.2f} c=.10 {c['buf_EL'][6]:.2f}  "
                  f"alpha b=.95 {c['alpha'][4]:.2f} b=.99 {c['alpha'][1]:.2f}")
        L_.append(f"{'':14s} carbon : E[L] {k['EL']:.3f}  SDratio {k.get('sd_ratio', 1):5.2f}  CVaR.95 {k['cvar'][0.95]:.3f} CVaR.99 {k['cvar'][0.99]:.3f}  "
                  f"buffer/stock c=.05 {k['buf_full'][4]:.3f} c=.10 {k['buf_full'][6]:.3f}")
        if "o6" in res[tag]:
            o6, o6n, o2 = res[tag]["o6"], res[tag]["o6n"], res[tag]["o2"]
            sh = lambda o: "fail" if o is None else " ".join(f"{k_}:{o['share'].get(k_, 0):.0%}" for k_ in ("forest", "soil") + m112.EXTRA)
            ca = (o2["uf"][md.c["state"] == 0].sum() / o2["uf"].sum()) if o2.get("ok") else np.nan
            L_.append(f"{'':14s} 2-measure optimum: ok {o2.get('ok')} cost {o2.get('cost', np.nan):.0f} CA share of afforestation {ca:.0%}")
            L_.append(f"{'':14s} 6-measure optimum: {sh(o6)}  | without reversal risk: {sh(o6n)}")
        print("\n".join(L_[-4:]), flush=True)
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L_) + "\n")
    np.savez(OUT, **save)


if __name__ == "__main__":
    main(sys.argv[1:] or list(TAGS))
