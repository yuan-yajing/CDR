"""130b - Threshold calibration for the year-by-year engine with persistent annual shocks (reviewer comment 3).

With persistence phi the annual latent field of a mechanism is
    Z_t = phi Z_{t-1} + sqrt(1 - phi^2) L eps_t,   Z_0 = L eps_0   (stationary N(0, R))
    G_t = phi G_{t-1} + sqrt(1 - phi^2) eta_t,     W_t = F^{-1}_{chi2_nu / nu}(Phi(G_t))   (one per region and year)
    X_t = Z_t / sqrt(W_t),  U_t = F_nu(X_t)        (Gaussian copula: U_t = Phi(Z_t))
so every U_it is uniform and the univariate process of a cell is the same for all cells. A cell reverses in the
first year with U_it > 1 - qt_it. With phi > 0 and qt = q (the annual event probability of the hazard model,
q = 1 - exp(-M dH)) events cluster in time, the probability of a first event given survival falls below q and the
reversal-time distribution departs from the hazard model. The threshold is therefore inflated, qt = r(t, q) q,
with r calibrated so that P(U_t > 1 - qt | no event before t) = q: for each phi and a grid of constant q the
calibration follows N univariate paths year by year and sets 1 - qt to the (1 - q)-quantile of U_t over the
paths still alive. Because the hazard changes slowly compared with the memory of the shocks, the ratio for the
current q is applied to time-varying sequences; the margins that result are checked against the hazard model on
the real cell sequences.

Outputs: out/wu/persistence_tables.npz (phis, qgrid, ratio tables "t3_0.9", "t2_0.9", "g_0.9", ... of shape (H, len(qgrid))),
         out/summary_130b.txt (margin check)
"""
import importlib.util as ilu
import sys
import numpy as np
from scipy.special import ndtr, stdtr, chdtri


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


PHIS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)
QGRID = np.geomspace(1e-4, 0.5, 40)
N_CAL = 1_000_000
N_CHECK = 200_000
H = 100
OUT = "out/wu/persistence_tables.npz"
SUMMARY = "out/summary_130b.txt"


def w_of_g(g, nu):
    """Mixing variable W = chi2_nu / nu at the quantile Phi(g)."""
    return chdtri(nu, ndtr(-g)) / nu      # chdtri gives the upper-tail quantile


def univariate_paths(phi, nu, n, H, rng):
    """Yield U_t (t = 0..H-1) for n independent univariate paths of the persistent process."""
    z = rng.standard_normal(n)
    g = rng.standard_normal(n) if np.isfinite(nu) else None
    a = np.sqrt(1 - phi * phi)
    for t in range(H):
        if t > 0:
            z = phi * z + a * rng.standard_normal(n)
            if g is not None:
                g = phi * g + a * rng.standard_normal(n)
        yield stdtr(nu, z / np.sqrt(w_of_g(g, nu))) if g is not None else ndtr(z)


def calibrate(phi, nu, rng, n=N_CAL):
    """ratio[t, j] = qt / q for constant q = QGRID[j]."""
    nq = len(QGRID)
    alive = np.ones((nq, n), bool)
    ratio = np.ones((H, nq))
    for t, u in enumerate(univariate_paths(phi, nu, n, H, rng)):
        for j, q in enumerate(QGRID):
            ua = u[alive[j]]
            k = int(np.floor((1 - q) * ua.size))
            k = min(max(k, 0), ua.size - 1)
            c = np.partition(ua, k)[k]
            ratio[t, j] = (1 - c) / q
            alive[j] &= u <= c
    # smooth the sampling noise of the ratio over time beyond the transient (5-year running mean)
    sm = ratio.copy()
    for t in range(5, H):
        sm[t] = ratio[max(5, t - 2):t + 3].mean(0)
    return sm


def inflate(q, t, ratio):
    """qt = r(t, q) q, with r interpolated in log q (clipped to the grid)."""
    lq = np.log(np.clip(q, QGRID[0], QGRID[-1]))
    r = np.interp(lq, np.log(QGRID), ratio[t])
    return np.minimum(q * r, 0.999)


def check(md, phi, nu, ratio, rng, cells, mults):
    """Reversal probabilities of single cells simulated with the inflated thresholds against the hazard model."""
    rows = []
    for Hc, name in ((md.Hf, "fire"), (md.Ho, "other")):
        dH = np.diff(np.vstack([np.zeros((1, md.M)), Hc]), axis=0)
        for i in cells:
            for m in mults:
                q = 1 - np.exp(-m * dH[:, i])
                alive = np.ones(N_CHECK, bool)
                first = np.full(N_CHECK, H)
                for t, u in enumerate(univariate_paths(phi, nu, N_CHECK, H, rng)):
                    ev = alive & (u > 1 - inflate(q[t], t, ratio))
                    first[ev] = t
                    alive &= ~ev
                target = 1 - np.exp(-m * Hc[[24, 49, 99], i])
                sim = np.array([(first <= 24).mean(), (first <= 49).mean(), (first <= 99).mean()])
                rows.append((name, i, m, *target, *sim))
    return rows


def key(nu, phi):
    return f"{'g' if not np.isfinite(nu) else f't{nu:g}'}_{phi:g}"


def table(z, nu, phi):
    """Ratio table for any phi in [0, max(PHIS)], linear in phi between the calibrated values (phi = 0: ratio 1)."""
    if phi <= 0:
        return np.ones((H, len(QGRID)))
    ph = np.r_[0.0, z["phis"]]
    if phi >= ph[-1]:
        return z[key(nu, ph[-1])]
    j = int(np.searchsorted(ph, phi)) - 1
    lo = np.ones((H, len(QGRID))) if j == 0 else z[key(nu, ph[j])]
    w = (phi - ph[j]) / (ph[j + 1] - ph[j])
    return (1 - w) * lo + w * z[key(nu, ph[j + 1])]


def main(args):
    rng = np.random.default_rng(1302)
    m131 = _load("m131", "131_annual_engine.py")
    nu = m131.fitted()["nu"]
    out = dict(phis=np.array(PHIS), qgrid=QGRID, nu=nu)
    for nu_c in (nu, 2.0, np.inf):
        for phi in PHIS:
            k = key(nu_c, phi)
            out[k] = calibrate(phi, nu_c, rng)
            print(f"calibrated {k}: ratio at q=0.003, t=50: {np.interp(np.log(0.003), np.log(QGRID), out[k][50]):.2f}", flush=True)
    np.savez_compressed(OUT, **out)
    if "--nocheck" in args:
        return
    m90 = _load("m90", "90_plan_portfolio_west.py")
    md = m90.Model("ssp370", 1.0)
    order = np.argsort(md.p)
    cells = order[np.linspace(0, md.M - 1, 6).astype(int)]          # low to high reversal probability
    L = ["130b margin check: single-cell reversal probability by year 25, 50 and 100, hazard model vs persistent engine",
         f"t copula nu = {nu:g}; Gaussian copula; shared-multiplier values m = 0.6, 1, 1.6; {N_CHECK:,} paths per sequence", ""]
    for nu_c in (nu, np.inf):
        for phi in (0.5, 0.9, 0.95):
            rows = check(md, phi, nu_c, out[key(nu_c, phi)], rng, cells, (0.6, 1.0, 1.6))
            err = [abs(r[8] - r[5]) / max(r[5], 1e-3) for r in rows if r[5] > 0.01]
            bias = [(r[8] - r[5]) / max(r[5], 1e-3) for r in rows if r[5] > 0.01]
            L.append(f"{key(nu_c, phi)}: relative error of P(T <= 100) mean |e| {np.mean(err):.3f}, max {max(err):.3f}, "
                     f"mean signed {np.mean(bias):+.3f}")
            for r in rows[:: max(1, len(rows) // 6)]:
                L.append(f"    {r[0]:5s} cell {r[1]:4d} m={r[2]:.1f}: target {r[3]:.3f} {r[4]:.3f} {r[5]:.3f}  sim {r[6]:.3f} {r[7]:.3f} {r[8]:.3f}")
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
