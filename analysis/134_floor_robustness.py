"""134 - Robustness of the latent-scale footprint floor 1/rho_bar(D) (reviewer comment 5).

For each continental region, the latent two-scale correlation is re-estimated as in script 67 (tetrachoric
inversion of annual event co-occurrence on 1/6-degree forest cells, simulation-based small-sample bias
correction, two-scale exponential fit) under:
  (a) event thresholds 0.1 %, 1 % (main) and 5 % of the canopy lost in a year, on the cells used by each;
  (b) record periods 2001-2014 and 2015-2022 (the tree-cover-loss detection changed in 2015), 1 % threshold;
and the floor 1/rho_bar(D) is evaluated as in script 70 (median over 40 random centres of the mean pairwise
fitted correlation among forest cells within radius D) for D = 100, 250, 500, 1000, 2000 km, with the same
centres and cells for every variant.
Outputs: out/summary_134.txt, out/wu/floor_robustness.csv
"""
import importlib.util as ilu
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m59 = _load("m59", "59_global_correlation.py")
m67 = _load("m67", "67_latent_two_scale.py")
SUMMARY = "out/summary_134.txt"
TABLE = "out/wu/floor_robustness.csv"
RADII = (100, 250, 500, 1000, 2000)
REGIONS = ("北美", "欧洲", "北亚", "南美", "大洋洲")
REG_EN = dict(zip(REGIONS, ("North America", "Europe", "Northern Asia", "South America", "Oceania")))
R_EARTH = 6371.0
VARIANTS = (("thr 0.1%", 0.001, slice(None)), ("thr 1% (main)", 0.01, slice(None)), ("thr 5%", 0.05, slice(None)),
            ("2001-2014", 0.01, slice(0, 14)), ("2015-2022", 0.01, slice(14, 22)))


def fit_variant(rate, lat, lon, forest, cn, thr, ysl, rng):
    E, la, lo = m67.region_data(cn, rate[ysl], lat, lon, forest, thr)
    p = E.mean(0)
    lg, rl, se, n, ri = m67.binned_latent(E, la, lo)
    f0, _ = m67.fit_ts(lg, rl, se)
    blg, bias = m67.sim_bias(f0, la, lo, p, E.shape[0], rng)
    rlc = rl - np.interp(np.log(lg), np.log(blg), bias)
    f1, daic = m67.fit_ts(lg, rlc, se)
    return f1, E.shape[1], float(np.median(p)), daic


def floors(P, tree, cen, f, rng_seed):
    rng = np.random.default_rng(rng_seed)
    out = {}
    for D in RADII:
        v = []
        for nb in tree.query_ball_point(P[cen], 2 * np.sin(D / R_EARTH / 2)):
            if len(nb) < 50:
                continue
            nb = np.asarray(nb)
            s = nb if nb.size <= 1500 else rng.choice(nb, 1500, replace=False)
            Q = P[s]
            d = 2 * R_EARTH * np.arcsin(np.clip(np.sqrt(np.maximum(2 - 2 * Q @ Q.T, 0)) / 2, 0, 1))
            off = ~np.eye(len(s), dtype=bool)
            v.append(m67.two_scale(d[off], f).mean())
        out[D] = 1 / np.median(v) if len(v) >= 10 else np.nan
    return out


def main():
    rng = np.random.default_rng(134)
    rate, lat, lon, bio, forest, area = m59.load(2)
    la2 = np.repeat(lat[:, None], len(lon), 1)
    lo2 = np.repeat(lon[None, :], len(lat), 0)
    rows = []
    L = ["134 latent footprint floor 1/rho_bar(D): robustness to the event threshold and the record period", "",
         f"{'region':14s} {'variant':14s} {'cells':>6s} {'p_med':>6s} {'a1':>6s} {'l1':>6s} {'a2':>6s} {'l2':>6s}"
         + "".join(f" {str(D) + 'km':>7s}" for D in RADII)]
    for cn in REGIONS:
        mk = m59.CONTINENTS[cn](lo2, la2) & forest
        r = rate[:, mk]
        ok = np.isfinite(r).all(0) & (np.nanmax(r, 0) > 0)
        la, lo = la2[mk][ok], lo2[mk][ok]
        P = m59.xyz(la, lo)
        tree = cKDTree(P)
        cen = np.random.default_rng(70).choice(len(la), 40, replace=False)
        for name, thr, ysl in VARIANTS:
            f, ncell, pm, daic = fit_variant(rate, lat, lon, forest, cn, thr, ysl, rng)
            fl = floors(P, tree, cen, f, 7)
            rows.append(dict(region=REG_EN[cn], variant=name, cells=ncell, p_med=pm, **f, dAIC=daic,
                             **{f"floor_{D}": fl[D] for D in RADII}))
            L.append(f"{REG_EN[cn]:14s} {name:14s} {ncell:6d} {pm:6.3f} {f['a1']:6.3f} {f['l1']:6.1f} {f['a2']:6.3f} {f['l2']:6.0f}"
                     + "".join(f" {fl[D]:7.1f}" for D in RADII))
            print(L[-1], flush=True)
    pd.DataFrame(rows).to_csv(TABLE, index=False)
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
