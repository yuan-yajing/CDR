"""154 - Retrospective buffer test for Mediterranean forests with a short record (EFFIS, 2016-2025).

Annual forest burned area (km^2) of the EFFIS Rapid Damage Assessment perimeters of at least 30 ha (the gridded
record of script 77: forest land-cover share of each perimeter, 1/6 degree cells with canopy cover above 10%), for
the five countries together (Portugal, Spain, France, Italy, Greece) and for each country. Before each test year
the loss is forecast from all earlier years, with a minimum of FIVE training years (the article's tests use ten),
so the test years are 2021-2025. Methods and scores are those of script 136, part A: lognormal (the framework's
95% buffer), lognormal with a log-linear trend, empirical, and 1.18 x the historical mean; coverage with a
Clopper-Pearson interval, quantile score at 0.95, CRPS. Because a plug-in quantile from five years under-covers
even for a stationary series (about 0.90 for the lognormal), the lognormal buffer is also given with the predictive
quantile mu + sd sqrt(1 + 1/n) t_{n-1}(0.95). The per-country results are pooled over 25 country-years; the years
are shared by the countries, so the pooled coverage is given with an interval from resampling whole years.
Output: out/summary_154.txt, out/wu/effis_retro.npz
"""
import importlib.util as ilu
import numpy as np
from scipy.stats import norm, t as tdist


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_154.txt"
OUT = "out/wu/effis_retro.npz"
N_MIN = 5
START = 2021
BETA = 0.95
NAMES = {"PT": "Portugal", "ES": "Spain", "FR": "France", "IT": "Italy", "EL": "Greece"}


def series():
    m77 = _load("m77", "77_effis_med.py")
    G = m77.grid()
    z = np.load(m77.CACHE)
    burn, cc, years = z["burn"], z["cc"], z["years"]
    fm = G["forest"] & (cc > 0)
    km2 = burn * G["area"][None]
    out = {"Five countries": (km2[:, fm]).sum(1)}
    for k, c in enumerate(m77.MED, 1):
        out[NAMES[c]] = km2[:, fm & (cc == k)].sum(1)
    return years, out


def predictive_q(lh):
    n = len(lh)
    return float(np.exp(lh.mean() + lh.std(ddof=1) * np.sqrt(1 + 1 / n) * tdist.ppf(BETA, n - 1)))


def main():
    m136 = _load("m136", "136_validation_scores.py")
    m136.N_MIN = N_MIN
    years, S = series()
    L = ["154 Mediterranean forests, EFFIS burnt area perimeters >= 30 ha, 2016-2025: rolling buffer test with at least "
         f"{N_MIN} training years (test {START}-{years[-1]})", "",
         "annual forest burned area (km2): " + "; ".join(f"{k}: " + " ".join(f"{v:.0f}" for v in s) for k, s in S.items()), "",
         f"  {'series':15s} {'method':16s} {'cover':>7s} {'95% CI':>15s} {'QS':>9s} {'CRPS':>9s} {'CRPS/prop':>9s} {'reserve/loss':>12s}"]
    save, pooled = {"years": years}, {}
    for name, loss in S.items():
        if np.any(loss <= 0):
            L.append(f"  {name}: years without forest burned area; skipped")
            continue
        out, ty, yt = m136.rolling(list(years), loss, START)
        k_idx = [list(years).index(y) for y in ty]
        qp = np.array([predictive_q(np.log(loss[:k])) for k in k_idx])
        cov_p = int((yt <= qp).sum())
        out["lognormal, predictive"] = dict(q=qp, crps=out["lognormal"]["crps"], cover=cov_p, n=len(yt),
                                            ci=m136.clopper_pearson(cov_p, len(yt)),
                                            qs=float(np.mean(((yt < qp) - BETA) * (qp - yt))), size=float(qp.mean() / yt.mean()))
        c0 = out["proportional"]["crps"].mean()
        for m, r in out.items():
            L.append(f"  {name:15s} {m:22s} {r['cover']:2d}/{r['n']:<2d} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] {r['qs']:9.1f} "
                     f"{r['crps'].mean():9.1f} {r['crps'].mean() / c0:9.2f} {r['size']:12.2f}")
            save[f"{name}|{m}|q"] = r["q"]
            if name != "Five countries":
                pooled.setdefault(m, []).append(np.asarray(yt <= np.asarray(r["q"]), float))
        save[f"{name}|y"] = yt
        L.append("")
    rng = np.random.default_rng(154)
    L.append("  pooled over countries (country-years; interval from resampling the five test years)")
    for m, rows in pooled.items():
        X = np.array(rows)                                         # (countries, test years)
        boot = [X[:, rng.integers(0, X.shape[1], X.shape[1])].mean() for _ in range(4000)]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        L.append(f"    {m:22s} covered {int(X.sum())}/{X.size}  share {X.mean():.2f}  year-resampled 95% interval [{lo:.2f}, {hi:.2f}]")
    L += ["", "  Short-record caveat: a plug-in 95% lognormal quantile from five years covers about 0.90 of years even for a",
          "  stationary series; five test years give a coverage interval of [0.48, 1.00] when all are covered."]
    text = "\n".join(L)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    np.savez(OUT, **save)
    print(text)


if __name__ == "__main__":
    main()
