"""133c - Hierarchical Bayesian measurement-error model of annual natural disturbance from several products, and
the spatial dependence of the latent events (reviewer comment 5).

Latent processes per pilot cell i and year t (2001-2022): F_it (stand-replacing fire) and O_it (stand-replacing
or mortality-level other natural disturbance: insects, disease, drought). Observed products, each an imperfect
indicator of one latent process (event = share >= 1 %), conditionally independent given the latent state:
  fire  : GFC x driver wildfire loss (separate error rates before and after the 2015 algorithm change),
          MTBS high-severity area, GFED5 forest burned area (2001-2020)
  (the event threshold of each auxiliary product is set by quantile matching to the frequency of the GFC event,
   because the products measure area in different units and with different minimum mapping units)
  other : GFC x driver other-natural loss (pre/post 2015), USDA IDS insect and disease mortality footprint
          (only where at least half the cell was surveyed that year), SPEI-12 severe drought (minimum <= -1.5)
Model:  y_ikt | Z_it = z ~ Bernoulli(se_kp if z = 1 else 1 - sp_kp)          (k product, p period)
        Z_it | pi_i ~ Bernoulli(pi_i),  pi_i ~ Beta(mu_s kappa, (1 - mu_s) kappa),  mu_s ~ Beta(1, 1) (fire) or Beta(1, 199) (other), kappa = 20
        se ~ Beta(2, 2), sp ~ Beta(40, 1), with se > 1 - sp (labels fixed).
Gibbs sampling: Z by its full conditional, pi and (se, sp) by conjugate Beta updates, mu_s by random-walk
Metropolis on the logit scale; 3,000 iterations, 1,000 burn-in.
Dependence: for 20 posterior draws of the latent events E_it = F_it or O_it, the two-scale correlation of a
Gaussian copula is fitted by the pairwise composite likelihood of script 130 (binary events), and the fits are
combined across draws (Rubin's rules for the spread). The GFC-only fit on the same pairs is the reference.
Outputs: out/summary_133c.txt, out/wu/measurement_error.npz
"""
import importlib.util as ilu
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_133c.txt"
OUT = "out/wu/measurement_error.npz"
THR = 0.01
NIT, BURN, NDRAW = 3000, 1000, 20
KAPPA = 20.0
PRIOR = {"fire": (1.0, 1.0), "other": (1.0, 199.0)}   # Beta prior on the state mean prevalence; other
# disturbance is a rare stand-replacing event (prior mean 0.5 % a year), which keeps the latent class from
# collapsing onto drought years, a common but weak indicator


def indicators():
    m90 = _load("m90", "90_plan_portfolio_west.py")
    c = m90.m88.cells()
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    yrs = z["years"]
    T, M = len(yrs), c["M"]
    gf = np.nan_to_num(z["fire"][:, i, j]) >= THR
    go = np.nan_to_num(z["other"][:, i, j]) >= THR
    w = np.load("out/wu/pacific_mtbs_ads_16km.npz")
    hs = w["mtbs_high_severity"][:, i, j]
    ads = w["ads_mortality"][:, i, j]
    surv = w["ads_surveyed"][:, i, j]
    g5 = np.load("out/wu/gfed5_forest_annual.npz")
    gi = np.clip(((90 - c["lat"]) / 0.25).astype(int), 0, 719)
    gj = np.clip(((c["lon"] + 180) / 0.25).astype(int), 0, 1439)
    gfed = np.full((T, M), np.nan)
    for k, y in enumerate(g5["years"]):
        if y in yrs:
            gfed[list(yrs).index(y)] = g5["forest"][k][gi, gj]
    import xarray as xr
    d = xr.open_dataset("../spei/spei12.nc")
    sp = d["spei"].sel(time=slice("2001-01-01", "2022-12-31"))
    si = np.abs(d["lat"].values[:, None] - c["lat"][None]).argmin(0)
    sj = np.abs(d["lon"].values[:, None] - c["lon"][None]).argmin(0)
    arr = sp.values[:, si, sj]                                              # (months, M)
    dmin = np.stack([np.nanmin(arr[12 * k:12 * k + 12], 0) for k in range(T)])
    gfed = gfed / (773.0 * np.cos(np.deg2rad(c["lat"]))[None, :])               # km2 -> fraction of the 0.25-degree cell
    ads = np.where(np.nan_to_num(surv) < 0.5, np.nan, ads)

    def matched(x, ref):
        """Event threshold for an auxiliary product chosen so that its event frequency equals that of the reference
        GFC event over the cell-years where both are observed (quantile matching of the event definition)."""
        ok = ~np.isnan(x)
        q = 1 - ref[ok].mean()
        th = float(np.quantile(x[ok], q))
        return np.where(ok, (x > th).astype(float), np.nan), th

    hs_e, th_hs = matched(hs, gf)
    g5_e, th_g5 = matched(gfed, gf)
    ads_e, th_ads = matched(ads, go)
    obs = {"fire": {"GFC fire": gf.astype(float), "MTBS high severity": hs_e, "GFED5 forest burned": g5_e},
           "other": {"GFC other": go.astype(float), "IDS mortality": ads_e,
                     "SPEI-12 <= -1.5": np.where(np.isnan(dmin), np.nan, (dmin <= -1.5).astype(float))}}
    thr = {"MTBS high severity": th_hs, "GFED5 forest burned": th_g5, "IDS mortality": th_ads}
    return c, yrs, obs, m90, thr


def gibbs(obs, state, yrs, rng, prior=(1.0, 1.0)):
    names = list(obs)
    T, M = next(iter(obs.values())).shape
    period = np.where(yrs >= 2015, 1, 0)
    keys = [(k, p) for k in names for p in ((0, 1) if k.startswith("GFC") else (0,))]
    se = {kp: 0.7 for kp in keys}
    sp = {kp: 0.98 for kp in keys}
    pi = np.full(M, 0.05)
    mu = np.full(3, prior[0] / (prior[0] + prior[1]))
    keepZ, trace = [], {kp: [] for kp in keys}
    draw_at = set(np.linspace(BURN, NIT - 1, NDRAW).astype(int))
    pkey = lambda k: (lambda t: (k, int(period[t])) if k.startswith("GFC") else (k, 0))
    for it in range(NIT):
        l1 = np.log(pi)[None, :].repeat(T, 0)
        l0 = np.log1p(-pi)[None, :].repeat(T, 0)
        for k in names:
            y = obs[k]
            ok = ~np.isnan(y)
            for t in range(T):
                kp = pkey(k)(t)
                yt, m = y[t], ok[t]
                l1[t, m] += np.where(yt[m] == 1, np.log(se[kp]), np.log1p(-se[kp]))
                l0[t, m] += np.where(yt[m] == 1, np.log1p(-sp[kp]), np.log(sp[kp]))
        Z = rng.random((T, M)) < expit(l1 - l0)
        for k in names:
            y = obs[k]
            for p in ((0, 1) if k.startswith("GFC") else (0,)):
                rows = (period == p) if k.startswith("GFC") else np.ones(T, bool)
                yy, zz = y[rows], Z[rows]
                ok = ~np.isnan(yy)
                tp = np.sum((yy == 1) & zz & ok); fn = np.sum((yy == 0) & zz & ok)
                fp = np.sum((yy == 1) & ~zz & ok); tn = np.sum((yy == 0) & ~zz & ok)
                for _ in range(20):
                    s_ = rng.beta(2 + tp, 2 + fn); q_ = rng.beta(40 + tn, 1 + fp)
                    if s_ > 1 - q_:
                        break
                se[(k, p)], sp[(k, p)] = s_, q_
        nz = Z.sum(0)
        a, b = mu[state] * KAPPA, (1 - mu[state]) * KAPPA
        pi = np.clip(rng.beta(a + nz, b + T - nz), 1e-5, 1 - 1e-5)
        for s in range(3):
            ps = pi[state == s]
            prop = expit(logit(mu[s]) + 0.15 * rng.standard_normal())
            from scipy.special import gammaln
            f = lambda m_: (np.sum((m_ * KAPPA - 1) * np.log(ps) + ((1 - m_) * KAPPA - 1) * np.log1p(-ps))
                            - len(ps) * (gammaln(m_ * KAPPA) + gammaln((1 - m_) * KAPPA)) + np.log(m_ * (1 - m_))
                            + (prior[0] - 1) * np.log(m_) + (prior[1] - 1) * np.log1p(-m_))
            if np.log(rng.random()) < f(prop) - f(mu[s]):
                mu[s] = prop
        if it >= BURN:
            for kp in keys:
                trace[kp].append((se[kp], sp[kp]))
        if it in draw_at:
            keepZ.append(Z.copy())
    return keepZ, {kp: np.array(v) for kp, v in trace.items()}


def fit_binary(E, I, J, d, m130, theta0):
    """Gaussian-copula two-scale fit to binary annual events by pairwise composite likelihood."""
    p = np.clip(E.mean(0), 1e-3, 0.999)
    zi, zj = norm.ppf(1 - p[I]), norm.ppf(1 - p[J])
    ei, ej = E[:, I], E[:, J]
    n11 = (ei & ej).sum(0); n10 = (ei & ~ej).sum(0); n01 = (~ei & ej).sum(0); n00 = E.shape[0] - n11 - n10 - n01

    def nll(th):
        r, _ = m130.rho_of(th, d)
        p00 = m130.phi2(zi, zj, np.clip(r, 0, 0.995))
        p10 = (1 - p[J]) - p00                                   # i event, j none
        p01 = (1 - p[I]) - p00
        p11 = 1 - p00 - p10 - p01
        P = [np.clip(x, 1e-12, None) for x in (p00, p01, p10, p11)]
        return -float((n00 * np.log(P[0]) + n01 * np.log(P[1]) + n10 * np.log(P[2]) + n11 * np.log(P[3])).sum())
    r = minimize(nll, theta0, method="Nelder-Mead", options=dict(maxiter=800, xatol=1e-3, fatol=1e-2))
    return r.x


def main():
    rng = np.random.default_rng(133)
    c, yrs, obs, m90, thr = indicators()
    m130 = _load("m130", "130_tail_dependence.py")
    D = m90.m88.gc_dist(c["lat"], c["lon"])
    I, J, B = m130.sample_pairs(D, np.random.default_rng(130))
    d = D[I, J]
    L = ["133c measurement-error model (pilot cells, 2001-2022)",
         "  event thresholds of the auxiliary products (quantile-matched to the GFC event frequency): "
         + ", ".join(f"{k} > {v:.4f} of the cell" for k, v in thr.items()), ""]
    zs = {}
    for proc in ("fire", "other"):
        Zs, tr = gibbs(obs[proc], c["state"], yrs, rng, prior=PRIOR[proc])
        zs[proc] = Zs
        L.append(f"  {proc}: posterior mean [90% interval] of sensitivity and specificity")
        for kp, v in tr.items():
            L.append(f"    {kp[0]:22s} {'post-2015' if kp[1] else ('pre-2015' if kp[0].startswith('GFC') else 'all'):9s} "
                     f"se {v[:, 0].mean():.3f} [{np.quantile(v[:, 0], .05):.3f}, {np.quantile(v[:, 0], .95):.3f}]  "
                     f"sp {v[:, 1].mean():.4f} [{np.quantile(v[:, 1], .05):.4f}, {np.quantile(v[:, 1], .95):.4f}]")
        L.append(f"    latent event rate {np.mean([z.mean() for z in Zs]):.4f}; observed GFC rate {np.nanmean(list(obs[proc].values())[0]):.4f}")
        print("\n".join(L[-6:]), flush=True)
    th0 = np.array([0.0, 0.8, np.log(15.0), np.log(300.0)])
    Eg = (obs["fire"]["GFC fire"] + obs["other"]["GFC other"]) > 0
    tg = fit_binary(Eg, I, J, d, m130, th0)
    fits = [fit_binary(zf | zo, I, J, d, m130, tg) for zf, zo in zip(zs["fire"], zs["other"])]
    dd = np.array([16.0, 100.0, 500.0])
    rg = m130.rho_of(tg, dd)[0]
    rl = np.array([m130.rho_of(f, dd)[0] for f in fits])
    floor = lambda th: 1 / np.mean(m130.rho_of(th, D[np.triu_indices(c["M"], 1)])[0])
    fl = np.array([floor(f) for f in fits])
    L += ["", "  latent correlation of annual events (Gaussian copula), at 16 / 100 / 500 km:",
          f"    GFC only        {rg[0]:.3f} / {rg[1]:.3f} / {rg[2]:.3f};  floor of the whole pilot 1/rho_bar = {floor(tg):.1f}",
          f"    multi-product   " + " / ".join(f"{rl[:, k].mean():.3f} [{np.quantile(rl[:, k], .05):.3f}, {np.quantile(rl[:, k], .95):.3f}]" for k in range(3))
          + f";  floor {fl.mean():.1f} [{np.quantile(fl, .05):.1f}, {np.quantile(fl, .95):.1f}]"]
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")
    np.savez(OUT, theta_gfc=tg, theta_draws=np.array(fits), rho_gfc=rg, rho_draws=rl, floor_draws=fl)
    print("\n".join(L[-4:]))


if __name__ == "__main__":
    main()
