"""149 - Risk premium alpha_risk/alpha of uniform afforestation under SSP1-2.6 against SSP3-7.0 in the main dependence
configuration t(0, sigma) (year-by-year engine of script 131, the same random numbers for both scenarios).
Output: out/summary_149.txt
"""
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def main():
    m131 = _load("m131", "131_annual_engine.py")
    m90 = _load("m90", "90_plan_portfolio_west.py")
    f = m131.fitted()
    L = ["149 alpha_risk/alpha of uniform afforestation, t(0, sigma), 4,000 scenarios, common random numbers", ""]
    for scen in ("ssp370", "ssp126"):
        md = m90.Model(scen, 1.0)
        D = m90.m88.gc_dist(md.c["lat"], md.c["lon"])
        T = m131.year_by_year(md, D, f["nu"], f["t"], True, K=4000, seed=1490)
        Lc = np.where(T < m90.H, md.dl[np.minimum(T, m90.H - 1)], 0.0).sum(1)
        Dv = md.M * md.binf - Lc
        r = {b: Dv.mean() / np.quantile(Dv, 1 - b) for b in (0.95, 0.99)}
        L.append(f"  {scen}: median reversal probability {np.median(md.p):.2f}; expected loss {Lc.mean() / (md.M * md.binf):.3f}; "
                 f"alpha ratio at 0.95 {r[0.95]:.3f}, at 0.99 {r[0.99]:.3f}")
        print(L[-1], flush=True)
    open("out/summary_149.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
