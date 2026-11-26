"""137 - Uncertainty ensemble for the headline pilot numbers (reviewer comments 7 and 12).

Each member draws, independently,
  dependence      t-copula nu from the year-bootstrap distribution of script 130 (Gaussian when the bootstrap
                  picks nu = inf), the correlation parameters fitted for that nu;
  persistence     phi from the posterior of script 140 (year-by-year engine with persistent shocks, script 130b);
  climate response sigma_fire ~ U(0.19, 0.53) and sigma_other ~ U(0.25, 0.49) (the across-model ranges over
                  the five continental regions under SSP3-7.0, script 115a), and the SSP3-7.0 multipliers of the pilot;
  costs           unit costs ~ U(IPCC AR6 range) for afforestation (lower end 5), soil carbon (negative costs
                  of the range set to 1, i.e. deployed to capacity), biochar, BECCS, DACCS;
                  wood products ~ U(30, 90) (no assessed range; base paper 60);
  capacities      the four durable measures x a common factor ~ log-uniform(0.5, 2);
  convexity       gamma ~ U(1.2, 2.0).
Per member: year-by-year reversal scenarios (K = 2000, script 131's engine), uniform-afforestation metrics
(SD ratio, expected loss, buffer at c = 0.05 and 0.10 in cooling and carbon units, alpha at beta = 0.95) and the
six-measure optimum (share of afforestation; cost) with and without reversal risk.
Outputs: out/summary_137.txt, out/wu/ensemble.npz
Usage: python 137_ensemble.py [n_members]
"""
import os
import sys
import time
import importlib.util as ilu
import numpy as np
from multiprocessing import Pool


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_137.txt"
OUT = "out/wu/ensemble.npz"
KM = 2000
RANGES = dict(forest=(5.0, 240.0), soil=(1.0, 100.0), biochar=(10.0, 345.0), wood=(30.0, 90.0),
              beccs=(15.0, 400.0), daccs=(100.0, 300.0))
_G = {}


def init():
    os.environ["OMP_NUM_THREADS"] = "1"
    m90 = _load("m90", "90_plan_portfolio_west.py")
    m112 = _load("m112", "112_six_measures.py")
    m131 = _load("m131", "131_annual_engine.py")
    m130 = _load("m130", "130_tail_dependence.py")
    md = m90.Model("ssp370", 1.0)
    D = m90.m88.gc_dist(md.c["lat"], md.c["lon"])
    from scipy.cluster.vq import kmeans2
    xy = np.c_[md.c["lat"], md.c["lon"] * np.cos(np.deg2rad(md.c["lat"]))]
    _, lab = kmeans2(xy, 12, minit="++", seed=96)
    z = np.load("out/wu/tail_dependence_pilot.npz")
    m130b = _load("m130b", "130b_persistence_tables.py")
    zt = np.load(m130b.OUT)
    zp = np.load("out/wu/phi_posterior.npz")
    post = zp[str(zp["main"]) + "|post"]
    _G.update(m90=m90, m112=m112, m131=m131, m130=m130, m130b=m130b, md=md, D=D, lab=lab, z=z, zt=zt,
              phis=zp["phis"], post=post)


def member(k):
    g = _G
    m90, m112, m131, md = g["m90"], g["m112"], g["m131"], g["md"]
    rng = np.random.default_rng(10_000 + k)
    z = g["z"]
    nu = float(rng.choice(z["nu_boot"]))
    kk = int(np.flatnonzero((z["nus"] == nu) | (np.isinf(z["nus"]) & np.isinf(nu)))[0])
    par = dict(zip(("a1", "l1", "a2", "l2"), g["m130"].rho_of(z["theta"][kk], np.array([1.0]))[1]))
    sf, so = rng.uniform(0.19, 0.53), rng.uniform(0.25, 0.49)
    cost = {key: rng.uniform(*r) for key, r in RANGES.items()}
    capmul = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    gam = rng.uniform(1.2, 2.0)
    # persistence from the posterior of script 140 (grid value plus a uniform jitter within its cell)
    phi = float(np.clip(rng.choice(g["phis"], p=g["post"]) + rng.uniform(-0.025, 0.025), 0.0, 0.95))
    md.sig_f, md.sig_o = sf, so
    if phi < 0.025:
        phi = 0.0
        T = m131.year_by_year(md, g["D"], nu, par, True, K=KM, seed=20_000 + k)
    else:
        T = m131.year_by_year_persistent(md, g["D"], nu, par, True, phi, g["m130b"].table(g["zt"], nu, phi),
                                         K=KM, seed=20_000 + k)
    H = m90.H
    hit = T < H
    Lc = np.where(hit, md.dl[np.minimum(T, H - 1)], 0.0)
    Lk = np.where(hit, 1 - np.exp(-(np.minimum(T, H - 1) + 0.5) / 28.0), 0.0)
    Ti = np.full((KM, md.M), H, np.int16)
    for Hc in (md.Hf, md.Ho):
        E = -np.log(rng.random((KM, md.M)))
        for i in range(md.M):
            Ti[:, i] = np.minimum(Ti[:, i], np.searchsorted(Hc[:, i], E[:, i]))
    Li = np.where(Ti < H, md.dl[np.minimum(Ti, H - 1)], 0.0).sum(1)
    tot, totk = Lc.sum(1), Lk.sum(1)
    full, fullk = md.M * md.binf, md.M * (1 - np.exp(-100 / 28.0))
    Dv = full - tot
    out = dict(nu=nu, phi=phi, sf=sf, so=so, gamma=gam, capmul=capmul, **{f"c_{key}": v for key, v in cost.items()},
               sd_ratio=tot.std() / Li.std(), EL=tot.mean() / full, ELk=totk.mean() / fullk,
               buf05=np.quantile(tot, 0.95) / full, buf10=np.quantile(tot, 0.90) / full,
               bufk05=np.quantile(totk, 0.95) / fullk, bufk10=np.quantile(totk, 0.90) / fullk,
               alpha95=Dv.mean() / np.quantile(Dv, 0.05))
    m90.GAMMA = gam
    m112.m96.m90.GAMMA = gam                                                 # the module used by the decomposition
    for risk in (True, False):
        r = m112.solve(md, Lc, cost, capmul=capmul, labels=g["lab"], risk=risk)
        tag = "risk" if risk else "norisk"
        if r is None:
            out[f"share_forest_{tag}"], out[f"cost_{tag}"] = np.nan, np.nan
        else:
            out[f"share_forest_{tag}"], out[f"cost_{tag}"] = r["share"]["forest"], r["cost"]
            for key in ("soil",) + m112.EXTRA:
                out[f"share_{key}_{tag}"] = r["share"].get(key, 0.0)
    return out


def main(n):
    t0 = time.time()
    with Pool(14, initializer=init) as pool:
        rows = pool.map(member, range(n), chunksize=1)
    keys = sorted({k for r in rows for k in r})
    arr = {k: np.array([r.get(k, np.nan) for r in rows], float) for k in keys}
    np.savez(OUT, **arr)
    q = lambda v: f"{np.nanmedian(v):.3f} [{np.nanquantile(v, 0.05):.3f}, {np.nanquantile(v, 0.95):.3f}]"
    L = [f"137 ensemble, {n} members, {time.time() - t0:.0f} s; median [5th, 95th percentile]", ""]
    for k in ("sd_ratio", "EL", "ELk", "buf05", "buf10", "bufk05", "bufk10", "alpha95", "share_forest_risk", "share_forest_norisk"):
        L.append(f"  {k:22s} {q(arr[k])}")
    d = arr["share_forest_norisk"] - arr["share_forest_risk"]
    L.append(f"  afforestation share falls with reversal risk in {np.mean(d > 0):.0%} of members; median fall {np.nanmedian(d):.3f}")
    for k in ("nu", "phi", "sf", "so", "gamma", "capmul", "c_forest", "c_beccs", "c_daccs", "c_biochar"):
        ok = np.isfinite(arr[k]) & np.isfinite(arr["share_forest_risk"])
        x = np.where(np.isinf(arr[k]), 100.0, arr[k])[ok]
        from scipy.stats import spearmanr
        L.append(f"  rank correlation of afforestation share with {k:10s}: {spearmanr(x, arr['share_forest_risk'][ok])[0]:+.2f}")
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 96)
