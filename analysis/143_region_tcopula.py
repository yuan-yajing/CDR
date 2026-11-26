"""143 - t copula of annual disturbance for the five continental regions of the multi-region portfolio.

For the 1,000 forest cells per region of script 116 (same sample), the annual wildfire plus other natural loss
(GFC x Sims et al. drivers, script 113, at 1/6 degree, share of the canopy of 2000) is cut into the categories of
script 130 (loss below 0.1%, 0.1-1%, 1-5%, at least 5%). Margins are shrunk towards the biome mean of the region;
the two-scale t-copula correlation and the degrees of freedom are estimated by the pairwise composite likelihood
of script 130 (500 pairs per distance bin, nu on the grid of script 130). No bootstrap.
Outputs: out/wu/region_tcopula.npz, out/summary_143.txt
"""
import importlib.util as ilu
import time
from multiprocessing import Pool
import numpy as np
import xarray as xr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


OUT = "out/wu/region_tcopula.npz"
_M130 = {}


def _fit(args):
    """Worker: the composite-likelihood fit of script 130 (loaded once per process)."""
    if "m" not in _M130:
        _M130["m"] = _load("m130", "130_tail_dependence.py")
    return _M130["m"].fit_one(args)
SUMMARY = "out/summary_143.txt"


def series(m116, c):
    """(T, M) annual natural loss share of the canopy for the sampled cells, as in m116.cells()."""
    m59 = m116.m59
    rate, lat, lon, bio, forest, area = m59.load(2)
    del rate
    g = xr.open_dataset(m59.SRC)
    d = xr.open_dataset("out/wu/gfc_fire_other_global.nc")
    tc = m116.blk2(g.tc2000_mean.values.astype("float64") / 100.0)
    den = np.where(forest, tc, 1.0)
    ii = np.array([int(np.argmin(np.abs(lat - v))) for v in c["lat"]])
    jj = np.array([int(np.argmin(np.abs(lon - v))) for v in c["lon"]])
    assert np.allclose(lat[ii], c["lat"]) and np.allclose(lon[jj], c["lon"])
    T = d.sizes["year"]
    X = np.zeros((T, c["M"]))
    for key in ("fire", "other"):
        for t in range(T):
            a = m116.blk2(d[f"loss_{key}"].isel(year=t).values.astype("float64")) / den
            X[t] += a[ii, jj]
    return X


def main():
    t0 = time.time()
    m116 = _load("m116", "116_multi_region.py")
    m130 = _load("m130", "130_tail_dependence.py")
    c = m116.cells()
    X = series(m116, c)
    rng = np.random.default_rng(143)
    starts = [np.array([0.0, 0.8, np.log(15.0), np.log(300.0)]), np.array([1.0, 0.0, np.log(30.0), np.log(800.0)])]
    out, L = {"regions": np.array(m116.REG), "nus": np.array(m130.NUS)}, [
        "143 t copula of annual natural disturbance by region (pairwise composite likelihood, script 130 categories)", ""]
    jobs, meta = [], []
    for k, r in enumerate(m116.REG):
        idx = np.flatnonzero(c["reg"] == k)
        cat = np.zeros((X.shape[0], len(idx)), np.int8)
        for j, th in enumerate(m130.TH, 1):
            cat[X[:, idx] >= th] = j
        _, state = np.unique(c["bio"][idx], return_inverse=True)
        D = m116.m88.gc_dist(c["lat"][idx], c["lon"][idx])
        I, J, B = m130.sample_pairs(D, rng)
        q = m130.margins(cat, state)
        counts = m130.pair_counts(cat, I, J)
        jobs += [(nu, I, J, D[I, J], counts, q, starts) for nu in m130.NUS]
        meta.append((r, cat, len(I)))
    with Pool(min(28, len(jobs))) as pool:
        fits = pool.map(_fit, jobs, chunksize=1)
    nn = len(m130.NUS)
    for k, (r, cat, npairs) in enumerate(meta):
        f = sorted(fits[k * nn:(k + 1) * nn], key=lambda x: x[0])
        prof = np.array([x[1] for x in f])
        th = np.array([x[2] for x in f])
        b = int(np.argmax(prof))
        out[f"{r}|logcl"], out[f"{r}|theta"], out[f"{r}|nu"] = prof, th, f[b][0]
        rr, par = m130.rho_of(th[b], np.array([16.0, 100.0, 500.0]))
        gi = int(np.flatnonzero(np.isinf(np.array(m130.NUS)))[0])
        L.append(f"  {r}: pairs {npairs}, category shares " + ", ".join(f"{np.mean(cat == j):.4f}" for j in range(4)) +
                 f"; best nu {f[b][0]:g}, logCL above the Gaussian limit {prof[b] - prof[gi]:+.1f}; a1 {par[0]:.3f}, "
                 f"l1 {par[1]:.1f} km, a2 {par[2]:.3f}, l2 {par[3]:.0f} km; rho at 16/100/500 km {rr[0]:.3f}/{rr[1]:.3f}/{rr[2]:.3f}")
    L.append(f"\nelapsed {time.time() - t0:.0f} s")
    np.savez(OUT, **out)
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
