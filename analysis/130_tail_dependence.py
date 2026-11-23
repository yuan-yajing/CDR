"""130 - Tail dependence of annual natural disturbance on the pilot cells: pairwise composite likelihood
for a t copula with a two-scale correlation function, profiled over the degrees of freedom nu.

Data
  Annual stand-replacing natural disturbance (wildfire + other natural, GFC x driver map), 2001-2022, on the
  1,803 pilot cells (1/6 deg) of California, Oregon and Washington (out/wu/pacific_fire_other_16km.npz).
  Each cell-year is an ordinal category by the share of canopy lost: <0.1 %, 0.1-1 %, 1-5 %, >=5 %.
Model
  Latent annual variable X_it with a t_nu copula across cells (Gaussian when nu = inf); category k is reached
  when X_it exceeds the cell's threshold for k. Margins: empirical category frequencies shrunk towards the
  state mean with 5 pseudo-years. Correlation rho(d) = a1 exp(-d/l1) + a2 exp(-d/l2).
  Bivariate t CDF: E_V[Phi2(x sqrt(V), y sqrt(V); rho)], V ~ Gamma(nu/2, rate nu/2), by generalised
  Gauss-Laguerre quadrature; Phi2 by Owen's T function.
  Composite log-likelihood: sum over sampled pairs and years of log P(cat_i(t), cat_j(t)).
Outputs
  out/summary_130.txt, out/wu/tail_dependence_pilot.npz (profile, fitted parameters, bootstrap)
"""
import os
import sys
import time
import importlib.util as ilu
import numpy as np
from multiprocessing import Pool
from scipy.special import owens_t, roots_genlaguerre, gammaln, expit
from scipy.stats import norm, t as tdist, gamma as gamma_dist
from scipy.optimize import minimize


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_130.txt"
OUT = "out/wu/tail_dependence_pilot.npz"
TH = (0.001, 0.01, 0.05)
NUS = (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0, 40.0, np.inf)
NQ = 96
EDGES = np.geomspace(15, 1500, 25)
PER_BIN = 500
NBOOT = 60


def phi2(h, k, r):
    """Bivariate standard normal CDF, vectorised (Owen's T representation); finite h, k."""
    h, k, r = (np.asarray(a, float) for a in np.broadcast_arrays(h, k, r))
    s = np.sqrt(np.clip(1 - r * r, 1e-15, None))
    eps = 1e-10
    hz, kz = np.abs(h) < eps, np.abs(k) < eps
    with np.errstate(divide="ignore", invalid="ignore"):
        ah = np.where(hz, np.sign(k - r * h) * 1e15, (k - r * h) / (np.where(hz, 1.0, h) * s))
        ak = np.where(kz, np.sign(h - r * k) * 1e15, (h - r * k) / (np.where(kz, 1.0, k) * s))
    delta = np.where((h * k < 0) | ((h * k == 0) & (h + k < 0)), 0.5, 0.0)
    out = 0.5 * norm.cdf(h) + 0.5 * norm.cdf(k) - owens_t(h, ah) - owens_t(k, ak) - delta
    both = hz & kz
    return np.where(both, 0.25 + np.arcsin(r) / (2 * np.pi), out)


_NODES = {}


def _mix_nodes(nu):
    """Gauss-Legendre nodes on the quantile scale of V ~ Gamma(nu/2, rate nu/2): smooth in u even for nu = 2,
    where Gauss-Laguerre in V converges poorly (checked against 4e7-draw Monte Carlo: joint upper-tail
    probabilities within 0.6 % for nu = 2-20 at 96 nodes)."""
    if nu not in _NODES:
        u, w = np.polynomial.legendre.leggauss(NQ)
        _NODES[nu] = (gamma_dist.ppf((u + 1) / 2, nu / 2, scale=2 / nu), w / 2)
    return _NODES[nu]


def biv_cdf(x, y, r, nu):
    """P(X <= x, Y <= y) for a standard bivariate t_nu (normal if nu = inf) with correlation r."""
    if not np.isfinite(nu):
        return phi2(x, y, r)
    v, w = _mix_nodes(nu)
    out = 0.0
    for vi, wi in zip(v, w):
        sv = np.sqrt(vi)
        out = out + wi * phi2(x * sv, y * sv, r)
    return out


def cells_and_categories():
    m90 = _load("m90", "90_plan_portfolio_west.py")
    c = m90.m88.cells()
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    x = np.nan_to_num(z["fire"][:, i, j]) + np.nan_to_num(z["other"][:, i, j])      # (T, M)
    cat = np.zeros(x.shape, np.int8)
    for k, th in enumerate(TH, 1):
        cat[x >= th] = k
    return c, cat, m90.m88.gc_dist


def margins(cat, state, years=None):
    """Exceedance probabilities q[k-1, i] = P(cat_i >= k), shrunk towards the state mean (5 pseudo-years)."""
    cc = cat if years is None else cat[years]
    T = cc.shape[0]
    q = np.empty((len(TH), cc.shape[1]))
    for k in range(1, len(TH) + 1):
        r = (cc >= k).mean(0)
        sm = np.array([r[state == s].mean() for s in range(state.max() + 1)])
        q[k - 1] = (T * r + 5 * sm[state]) / (T + 5)
    return np.clip(q, 1e-4, 0.999)


def sample_pairs(D, rng):
    M = D.shape[0]
    iu = np.triu_indices(M, 1)
    d = D[iu]
    I, J, B = [], [], []
    for b in range(len(EDGES) - 1):
        idx = np.flatnonzero((d >= EDGES[b]) & (d < EDGES[b + 1]))
        if len(idx) == 0:
            continue
        pick = rng.choice(idx, min(PER_BIN, len(idx)), replace=False)
        I.append(iu[0][pick]); J.append(iu[1][pick]); B.append(np.full(len(pick), b))
    return np.concatenate(I), np.concatenate(J), np.concatenate(B)


def rho_of(theta, d):
    at, fr, ll1, ldl = theta
    a = expit(at) * 0.995
    f = expit(fr)
    l1 = np.exp(ll1)
    l2 = l1 + np.exp(ldl)
    return a * f * np.exp(-d / l1) + a * (1 - f) * np.exp(-d / l2), (a * f, l1, a * (1 - f), l2)


class CL:
    """Composite log-likelihood for one nu, given pairs, joint category counts and margins."""

    def __init__(self, nu, I, J, d, counts, q):
        self.nu, self.d, self.counts = nu, d, counts                     # counts: (P, 4, 4)
        quant = (lambda u: norm.ppf(u)) if not np.isfinite(nu) else (lambda u: tdist.ppf(u, nu))
        u = 1 - q                                                          # P(cat < k), k = 1..3
        self.zi = quant(u[:, I]).T                                         # (P, 3)
        self.zj = quant(u[:, J]).T
        self.ui, self.uj = u[:, I].T, u[:, J].T

    def joint(self, r):
        P = len(r)
        C = np.zeros((P, 5, 5))                                            # C[a, b] = P(cat_i < a, cat_j < b), a,b = 0..4
        C[:, 4, 1:4] = self.uj
        C[:, 1:4, 4] = self.ui
        C[:, 4, 4] = 1.0
        for a in range(3):
            C[:, a + 1, 1:4] = biv_cdf(self.zi[:, a][:, None], self.zj, r[:, None], self.nu)
        pmf = C[:, 1:, 1:] - C[:, :-1, 1:] - C[:, 1:, :-1] + C[:, :-1, :-1]
        return np.clip(pmf, 1e-12, None)

    def value(self, theta, counts=None):
        r, _ = rho_of(theta, self.d)
        cnt = self.counts if counts is None else counts
        return float((cnt * np.log(self.joint(np.clip(r, 0, 0.995)))).sum())


def pair_counts(cat, I, J, years=None):
    cc = cat if years is None else cat[years]
    ci, cj = cc[:, I].astype(int), cc[:, J].astype(int)
    P = len(I)
    cnt = np.zeros((P, 4, 4))
    for a in range(4):
        for b in range(4):
            cnt[:, a, b] = ((ci == a) & (cj == b)).sum(0)
    return cnt


def fit_one(args):
    nu, I, J, d, counts, q, theta0 = args
    os.environ["OMP_NUM_THREADS"] = "1"
    cl = CL(nu, I, J, d, counts, q)
    best = None
    for start in theta0[:2]:
        res = minimize(lambda th: -cl.value(th), start, method="Nelder-Mead",
                       options=dict(maxiter=700, xatol=2e-3, fatol=5e-2))
        if best is None or res.fun < best.fun:
            best = res
    return nu, -best.fun, best.x


def boot_one(args):
    """Year bootstrap: margins and counts recomputed on resampled years; correlation parameters held at the full-data fit of each nu."""
    b, cat, state, I, J, d, fits = args
    rng = np.random.default_rng(1000 + b)
    yrs = rng.integers(0, cat.shape[0], cat.shape[0])
    q = margins(cat, state, yrs)
    cnt = pair_counts(cat, I, J, yrs)
    return [CL(nu, I, J, d, cnt, q).value(th) for nu, th in fits]


def main():
    t0 = time.time()
    rng = np.random.default_rng(130)
    c, cat, gc_dist = cells_and_categories()
    D = gc_dist(c["lat"], c["lon"])
    I, J, B = sample_pairs(D, rng)
    d = D[I, J]
    q = margins(cat, c["state"])
    counts = pair_counts(cat, I, J)
    starts = [np.array([0.0, 0.8, np.log(15.0), np.log(300.0)]), np.array([1.0, 0.0, np.log(30.0), np.log(800.0)]),
              np.array([-0.5, 1.5, np.log(8.0), np.log(150.0)])]
    with Pool(len(NUS)) as pool:
        fits = pool.map(fit_one, [(nu, I, J, d, counts, q, starts) for nu in NUS])
    fits.sort(key=lambda x: x[0])
    prof = np.array([f[1] for f in fits])
    k = int(np.argmax(prof))
    with Pool(20) as pool:
        boot = np.array(pool.map(boot_one, [(b, cat, c["state"], I, J, d, [(f[0], f[2]) for f in fits]) for b in range(NBOOT)]))
    nu_boot = np.array([fits[int(np.argmax(r))][0] for r in boot])
    lam = lambda r, nu: 0.0 if not np.isfinite(nu) else 2 * tdist.cdf(-np.sqrt((nu + 1) * (1 - r) / (1 + r)), nu + 1)
    L = [f"130 tail dependence, pilot cells (M = {c['M']}), pairs = {len(I)}, years = {cat.shape[0]}, thresholds = {TH}",
         f"category shares: " + ", ".join(f"{np.mean(cat == k):.4f}" for k in range(4)), "",
         "nu      logCL        dlogCL   a1     l1(km)  a2     l2(km)  rho(16km) rho(100) rho(500)  lambda_U(16km)"]
    for nu, ll, th in fits:
        r, (a1, l1, a2, l2) = rho_of(th, np.array([16.0, 100.0, 500.0]))
        L.append(f"{nu:6.1f} {ll:12.1f} {ll - prof.max():9.1f}  {a1:.3f} {l1:7.1f}  {a2:.3f} {l2:7.1f}   "
                 f"{r[0]:.3f}    {r[1]:.3f}   {r[2]:.3f}     {lam(r[0], nu):.3f}")
    vals, cnts = np.unique(nu_boot, return_counts=True)
    L += ["", f"best nu = {fits[k][0]}", "year-bootstrap distribution of the best nu (correlation held at the full-data fit of each nu, "
          f"B = {NBOOT}): " + ", ".join(f"{v:g}: {n}" for v, n in zip(vals, cnts)),
          f"elapsed {time.time() - t0:.0f} s"]
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")
    np.savez(OUT, nus=np.array(NUS), logcl=prof, theta=np.array([f[2] for f in fits]), nu_boot=nu_boot, boot=boot,
             I=I, J=J, d=d, edges=EDGES, thresholds=np.array(TH))
    print("\n".join(L))


if __name__ == "__main__":
    main()
