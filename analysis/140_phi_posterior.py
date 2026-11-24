"""140 - Posterior of the persistence phi of annual shocks and posterior-predictive reversal scenarios
(reviewer comment 3: "place a Bayesian prior over phi and propagate its uncertainty").

Likelihood. The records constrain phi through the year-to-year persistence of the regional shared shock. For each
record the statistics s = (r1, VR5) are computed as in script 81: the lag-1 autocorrelation and the variance ratio
of overlapping five-year means of the linearly detrended log regional total. Their distribution under the model
is simulated for each phi on a grid: the annual latent field of the pilot cells with the fitted two-scale
correlation and t copula (script 130), persistence phi of Z_t and of the driver G_t of the mixing variable as in
script 130b, present-day annual event probabilities (loss of at least 1% of the canopy, script 130), and the
regional series log(share of cells with an event + 1/M) over the record length; no trend and no shared multiplier,
which the detrending removes. A Gaussian synthetic likelihood (mean and covariance of s over the replicates,
smoothed in phi by cubic polynomials) gives log p(s | phi).
Records: CAL FIRE perimeters, California, 1950-2024 (main; California cells of the pilot); GFC loss of at least 1%
(detrended with a step in 2015, the change of the loss-detection algorithm)
on the pilot cells, 2001-2022; GFED5 forest burned area, North America, 2001-2020 (all pilot cells as analogue).
Priors: uniform on phi in [0, 0.95] (main); uniform on the e-folding time tau = -1/ln(phi) in [0, 19.5] years.
Persistence beyond phi = 0.95 is represented by the bound phi = 1 (single draw).

Posterior predictive. The posterior mass on the fine grid is assigned to the engine nodes phi = 0, 0.3, 0.5, 0.7,
0.8, 0.9, 0.95 by linear interpolation weights, and K scenarios are drawn from the node engines of script 131
in proportion (out/wu/engine_t_post.npz, engine_g_post.npz for the Gaussian copula when its nodes exist).

Usage: python 140_phi_posterior.py like    (likelihood and posterior; out/wu/phi_posterior.npz)
       python 140_phi_posterior.py mix     (posterior-predictive scenario sets; needs the node engines of 131)
Outputs: out/wu/phi_posterior.npz, out/wu/engine_t_post.npz, out/summary_140.txt
"""
import importlib.util as ilu
import sys
import numpy as np
from scipy.special import ndtr, stdtr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


PHI_FINE = np.round(np.arange(0.0, 0.9501, 0.05), 2)
NODES = (0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
REPS = 1000
OUT = "out/wu/phi_posterior.npz"
SUMMARY = "out/summary_140.txt"


def detrend_matrix(n, step=None):
    """Residual-maker of a regression on a constant, a linear trend and, optionally, a step at index `step`
    (the change of the GFC loss-detection algorithm in 2015)."""
    t = np.arange(n) - (n - 1) / 2
    X = np.c_[np.ones(n), t] if step is None else np.c_[np.ones(n), t, (np.arange(n) >= step).astype(float)]
    return np.eye(n) - X @ np.linalg.solve(X.T @ X, X.T)


def stats(a, step=None):
    """(r1, VR5) of the detrended series, as in script 81 (plus the optional step)."""
    a = np.asarray(a, float)
    return stats_many(a[None, :], step)[0]


def stats_many(A, step=None):
    """Row-wise stats of an (R, n) array of series."""
    n = A.shape[1]
    D = A @ detrend_matrix(n, step)
    x, y = D[:, :-1] - D[:, :-1].mean(1, keepdims=True), D[:, 1:] - D[:, 1:].mean(1, keepdims=True)
    r1 = (x * y).sum(1) / np.sqrt((x * x).sum(1) * (y * y).sum(1))
    c = np.cumsum(np.c_[np.zeros(len(D)), D - D.mean(1, keepdims=True)], 1)
    s5 = c[:, 5:] - c[:, :-5]
    vr = s5.var(1, ddof=1) / (5 * D.var(1, ddof=1))
    return np.c_[r1, vr]


def observed():
    m130 = _load("m130", "130_tail_dependence.py")
    c, cat, _ = m130.cells_and_categories()
    ev = (cat >= 2)
    out = {"GFC pilot 2001-2022": (stats(np.log(ev.mean(1) + 1 / ev.shape[1]), 14), ev.shape[0], "all", 14)}
    m34 = _load("m34", "34_g10_retro.py")
    d, _ = m34.read_dbf(m34.DBF, {"YEAR_", "GIS_ACRES"})
    yrs = np.array([int(float(v)) if v.replace(".", "", 1).isdigit() else -1 for v in d["YEAR_"]])
    ac = np.array([float(v) if v else np.nan for v in d["GIS_ACRES"]], float)
    ca = np.maximum(np.array([np.nansum(ac[yrs == y]) for y in range(1950, 2025)]), 1.0)
    out["CAL FIRE California 1950-2024"] = (stats(np.log(ca)), len(ca), "CA", None)
    m59 = _load("m59", "59_global_correlation.py")
    g = np.load("out/wu/gfed5_forest_annual.npz")
    glat = 89.875 - 0.25 * np.arange(720)
    glon = -179.875 + 0.25 * np.arange(1440)
    gla, glo = np.repeat(glat[:, None], 1440, 1), np.repeat(glon[None, :], 720, 0)
    tot = g["forest"][:, m59.CONTINENTS["北美"](glo, gla)].sum(1)
    out["GFED5 North America 2001-2020"] = (stats(np.log(np.maximum(tot, 1e-6))), len(tot), "all", None)
    return c, m130, out


def simulate(phi, nu, Lc, q, n, rng, R=REPS):
    """(R, n) regional series log(share of cells with an event + 1/M) under persistence phi."""
    m130b = _load("m130b", "130b_persistence_tables.py")
    M = Lc.shape[0]
    a = np.sqrt(1 - phi * phi)
    Z = Lc @ rng.standard_normal((M, R))
    G = rng.standard_normal(R)
    out = np.empty((R, n))
    for t in range(n):
        if t > 0:
            Z = phi * Z + a * (Lc @ rng.standard_normal((M, R)))
            G = phi * G + a * rng.standard_normal(R)
        U = stdtr(nu, Z / np.sqrt(m130b.w_of_g(G, nu))[None, :]) if np.isfinite(nu) else ndtr(Z)
        out[:, t] = np.log((U > 1 - q[:, None]).mean(0) + 1 / M)
    return out


def synth_loglik(S, s_obs):
    """Gaussian synthetic log-likelihood on the grid, with the mean and covariance smoothed in phi."""
    x = PHI_FINE
    mu = np.array([S[j].mean(0) for j in range(len(x))])
    cv = np.array([np.cov(S[j].T) for j in range(len(x))])
    mus = np.column_stack([np.polyval(np.polyfit(x, mu[:, k], 3), x) for k in range(2)])
    cvs = np.empty_like(cv)
    for a_ in range(2):
        for b_ in range(2):
            cvs[:, a_, b_] = np.polyval(np.polyfit(x, cv[:, a_, b_], 3), x)
    ll = np.empty(len(x))
    for j in range(len(x)):
        r = s_obs - mus[j]
        Ci = np.linalg.inv(cvs[j])
        ll[j] = -0.5 * r @ Ci @ r - 0.5 * np.log(np.linalg.det(cvs[j]))
    return ll, mu, cv


def priors():
    x = PHI_FINE
    edges = np.r_[0.0, (x[:-1] + x[1:]) / 2, 0.95]
    flat = np.diff(edges)
    tau = lambda p: np.where(p > 0, -1 / np.log(np.clip(p, 1e-12, 0.999999)), 0.0)
    etau = np.diff(tau(edges))
    return {"uniform phi": flat / flat.sum(), "uniform e-folding time": etau / etau.sum()}


def node_weights(post):
    """Assign fine-grid mass to the engine nodes by linear interpolation weights."""
    nodes = np.array(NODES)
    w = np.zeros(len(nodes))
    for p, m in zip(PHI_FINE, post):
        j = min(int(np.searchsorted(nodes, p, side="right")) - 1, len(nodes) - 2)
        f = (p - nodes[j]) / (nodes[j + 1] - nodes[j])
        w[j] += m * (1 - f)
        w[j + 1] += m * f
    return w


def summarise(x, post):
    cdf = np.cumsum(post)
    q = lambda a: float(np.interp(a, cdf, x))
    return dict(mean=float(post @ x), median=q(0.5), q90=q(0.9), q95=q(0.95), p_gt_05=float(post[x > 0.5].sum()))


def like():
    rng = np.random.default_rng(140)
    m131 = _load("m131", "131_annual_engine.py")
    c, m130, obs = observed()
    z = np.load("out/wu/tail_dependence_pilot.npz")
    f = m131.fitted()
    D = m131._load("m90", "90_plan_portfolio_west.py").m88.gc_dist(c["lat"], c["lon"])
    _, cat, _ = m130.cells_and_categories()
    qall = m130.margins(cat, c["state"])[1]                  # P(loss >= 1%) per year, shrunk
    res = dict(phis=PHI_FINE, nodes=np.array(NODES))
    L = ["140 posterior of the persistence phi of annual shocks (synthetic likelihood of detrended r1 and VR5)", ""]
    pri = priors()
    for cop, nu, par in (("t", f["nu"], f["t"]), ("g", np.inf, f["g"])):
        loglik = {}
        for name, (s_obs, n, sub, step) in obs.items():
            sel = np.ones(c["M"], bool) if sub == "all" else (c["state"] == 0)
            Lc = np.linalg.cholesky(m131.corr_matrix(D[np.ix_(sel, sel)], par) + 1e-9 * np.eye(sel.sum()))
            S = [stats_many(simulate(p, nu, Lc, qall[sel], n, rng), step) for p in PHI_FINE]
            ll, mu, cv = synth_loglik(S, s_obs)
            loglik[name] = ll
            res[f"{cop}|{name}|mu"] = mu
            res[f"{cop}|{name}|sd"] = np.sqrt(np.array([np.diag(v) for v in cv]))
            res[f"{cop}|{name}|obs"] = s_obs
            res[f"{cop}|{name}|loglik"] = ll
            L.append(f"[{cop}] {name}: n = {n}, observed r1 {s_obs[0]:+.2f}, VR5 {s_obs[1]:.2f}; "
                     f"simulated mean r1 at phi = 0 / 0.5 / 0.9: {mu[0, 0]:+.2f} / {mu[10, 0]:+.2f} / {mu[18, 0]:+.2f}")
        loglik["all three records"] = sum(loglik[k] for k in obs)
        for name, ll in loglik.items():
            for pn, pr in pri.items():
                post = pr * np.exp(ll - ll.max())
                post /= post.sum()
                s = summarise(PHI_FINE, post)
                res[f"{cop}|{name}|{pn}|post"] = post
                res[f"{cop}|{name}|{pn}|nodes"] = node_weights(post)
                L.append(f"    posterior [{cop}] {name:32s} prior {pn:24s}: mean {s['mean']:.2f}, median {s['median']:.2f}, "
                         f"90% {s['q90']:.2f}, 95% {s['q95']:.2f}, P(phi > 0.5) {s['p_gt_05']:.3f}")
        L.append("")
    main_key = "t|CAL FIRE California 1950-2024|uniform phi"
    res["main"] = np.array(main_key)
    L.append(f"main posterior: {main_key}; node weights " +
             ", ".join(f"{p:g}: {w:.3f}" for p, w in zip(NODES, res[main_key + '|nodes'])))
    np.savez_compressed(OUT, **res)
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


def mix(K=4000, seed=1401):
    rng = np.random.default_rng(seed)
    z = np.load(OUT)
    L = open(SUMMARY, encoding="utf-8").read().rstrip("\n").split("\n")
    for cop in ("t", "g"):
        key = f"{cop}|CAL FIRE California 1950-2024|uniform phi|nodes"
        w = z[key]
        tags = [f"{cop}_phi0" if p == 0 else f"{cop}_phi{p:g}_ann" for p in NODES]
        keep = [(t, wi) for t, wi in zip(tags, w) if wi > 1e-4]
        try:
            Ts = {t: np.load(f"out/wu/engine_{t}.npz")["T"] for t, _ in keep}
        except FileNotFoundError as e:
            L.append(f"posterior-predictive {cop}: node engine missing ({e.filename}); skipped")
            continue
        ww = np.array([wi for _, wi in keep]); ww /= ww.sum()
        counts = rng.multinomial(K, ww)
        rows = [Ts[t][rng.choice(Ts[t].shape[0], n, replace=False)] for (t, _), n in zip(keep, counts) if n > 0]
        T = np.vstack(rows)[rng.permutation(K)]
        np.savez_compressed(f"out/wu/engine_{cop}_post.npz", T=T, engine="posterior mixture", nodes=np.array(NODES),
                            weights=w, counts=counts)
        L.append(f"posterior-predictive {cop}: {K} scenarios from " + ", ".join(f"{t} {n}" for (t, _), n in zip(keep, counts)))
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[-3:]))


if __name__ == "__main__":
    {"like": like, "mix": mix}[sys.argv[1] if len(sys.argv) > 1 else "like"]()
