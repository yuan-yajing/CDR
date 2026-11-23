"""135 - Hypothesis H2 at finite M (reviewer comment 6).

Fixed total credited removal: one unit of afforestation is split equally among M projects (cells) placed at
random within a footprint of radius D around a random centre (D = 50, 100, 250, 500 km and the whole pilot).
The quantity is the loss per unit of credited removal, L_M = (1/M) sum_{i in S} Delta(T_i) / b_inf, whose CVaR
at beta = 0.95 and SD are computed over the reversal scenarios of script 131 (t copula, phi = 0, shared
multiplier: main) and, for comparison, the Gaussian lower bound and independent cells (same margins).
For each (D, M): 30 random centres x 4 random project sets; medians and interquartile ranges.
Outputs: out/summary_135.txt, out/wu/finite_M.npz
"""
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


RADII = (50, 100, 250, 500, 5000)
MS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
TAGS = ("t_phi0", "g_phi0", "indep")
SUMMARY = "out/summary_135.txt"
OUT = "out/wu/finite_M.npz"


def cvar(x, b=0.95):
    q = np.quantile(x, b)
    return q + np.mean(np.maximum(x - q, 0)) / (1 - b)


def main():
    m90 = _load("m90", "90_plan_portfolio_west.py")
    md = m90.Model("ssp370", 1.0)
    H = m90.H
    D = m90.m88.gc_dist(md.c["lat"], md.c["lon"])
    rng = np.random.default_rng(135)
    res = {}
    L = ["135 H2 at finite M: CVaR_0.95 and SD of the loss per unit of credited removal (median over footprints)", ""]
    for tag in TAGS:
        T = np.load(f"out/wu/engine_{tag}.npz")["T"]
        X = np.where(T < H, md.dl[np.minimum(T, H - 1)], 0.0) / md.binf          # (K, M) loss share per cell
        for R in RADII:
            cv, sd = np.full((len(MS), 120), np.nan), np.full((len(MS), 120), np.nan)
            cen = rng.choice(md.M, 30, replace=False)
            for a, c0 in enumerate(cen):
                pool = np.flatnonzero(D[c0] <= R)
                for b in range(4):
                    for k, m in enumerate(MS):
                        if m > len(pool):
                            continue
                        S = rng.choice(pool, m, replace=False)
                        x = X[:, S].mean(1)
                        cv[k, 4 * a + b], sd[k, 4 * a + b] = cvar(x), x.std()
            res[(tag, R)] = (cv, sd)
            med = np.nanmedian(cv, 1)
            L.append(f"{tag:8s} D={R:5d} km  CVaR95 by M: " + " ".join(f"{m}:{v:.3f}" for m, v in zip(MS, med) if np.isfinite(v)))
            print(L[-1], flush=True)
    np.savez(OUT, radii=np.array(RADII), ms=np.array(MS),
             **{f"{t}_{R}_cvar": v[0] for (t, R), v in res.items()}, **{f"{t}_{R}_sd": v[1] for (t, R), v in res.items()})
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
