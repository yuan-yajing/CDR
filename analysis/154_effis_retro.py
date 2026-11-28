"""154 - Retrospective buffer test for Mediterranean forests (EFFIS, 2000-2025).

Annual burned area (km^2) in the forest cells (1/6 degree, canopy cover above 10%) of Portugal, Spain, France, Italy
and Greece, from the EFFIS Rapid Damage Assessment perimeters of at least 30 ha: the extract of 2000-2015 obtained on
request and the public layer of 2016-2025, gridded alike by scripts 155 and 77. The main series counts all burned area
inside the forest cells, the definition of the Australian test (script 80), because the forest share that EFFIS
attaches to each perimeter (CORINE land cover) differs between the two extracts (11.5% of the burned area in
2000-2015, 20.5% in 2016-2025); the forest-share series is reported as a sensitivity. Before each test year the loss
is forecast from all earlier years, with at least ten training years as in California and Australia (script 136),
so the test years are 2010-2025. Methods and scores are those of script 136, part A: lognormal (the framework's 95%
buffer), lognormal with a log-linear trend, empirical, and 1.18 x the historical mean; coverage with a
Clopper-Pearson interval, quantile score at 0.95, CRPS. The test is run for the five countries together and for each
country; the country-years are pooled with an interval from resampling whole years, which the countries share.
Output: out/summary_154.txt, out/wu/effis_retro.npz (keys as validation_scores.npz: Mediterranean_<method>_cover etc.;
        each country: Med_<country>_<method>_q, _cover, Med_<country>_years, _y)
"""
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_154.txt"
OUT = "out/wu/effis_retro.npz"
SRC = "out/wu/effis_med_16km_2000_2025.npz"
N_MIN = 10
START = 2010
NAMES = {"PT": "Portugal", "ES": "Spain", "FR": "France", "IT": "Italy", "EL": "Greece"}


def series(key):
    m77 = _load("m77", "77_effis_med.py")
    G = m77.grid()
    z = np.load(SRC)
    burn, cc, years = z[key], z["cc"], z["years"]
    fm = G["forest"] & (cc > 0)
    km2 = burn * G["area"][None]
    out = {"Five countries": km2[:, fm].sum(1)}
    for k, c in enumerate(m77.MED, 1):
        out[NAMES[c]] = km2[:, fm & (cc == k)].sum(1)
    return years, out


def run(m136, years, S, L, save, tag):
    pooled = {}
    for name, loss in S.items():
        if np.any(loss <= 0):
            L.append(f"  {name}: years without burned area; skipped")
            continue
        out, ty, yt = m136.rolling(list(years), loss, START)
        c0 = out["proportional"]["crps"].mean()
        for m, r in out.items():
            L.append(f"  {name:15s} {m:16s} {r['cover']:2d}/{r['n']:<2d} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}] {r['qs']:9.1f} "
                     f"{r['crps'].mean():9.1f} {r['crps'].mean() / c0:9.2f} {r['size']:12.2f}")
            if name == "Five countries" and tag == "main":
                for key in ("q", "crps", "pit"):
                    save[f"Mediterranean_{m}_{key}"] = r[key]
                save[f"Mediterranean_{m}_cover"] = np.array([r["cover"], r["n"], *r["ci"]])
            elif name != "Five countries":
                pooled.setdefault(m, []).append((np.asarray(yt <= np.asarray(r["q"]), float), r["crps"], out["proportional"]["crps"]))
                if tag == "main":
                    save[f"Med_{name}_{m}_q"] = r["q"]
                    save[f"Med_{name}_{m}_cover"] = np.array([r["cover"], r["n"], *r["ci"]])
        if name == "Five countries" and tag == "main":
            save["Mediterranean_years"], save["Mediterranean_y"] = ty, yt
        elif tag == "main":
            save[f"Med_{name}_years"], save[f"Med_{name}_y"] = ty, yt
        L.append("")
    rng = np.random.default_rng(154)
    L.append("  pooled over the five countries (country-years; interval from resampling whole test years)")
    for m, rows in pooled.items():
        X = np.array([r[0] for r in rows])
        ratio = [r[1].mean() / r[2].mean() for r in rows]
        boot = [X[:, rng.integers(0, X.shape[1], X.shape[1])].mean() for _ in range(4000)]
        lo, hi = np.quantile(boot, [0.025, 0.975])
        L.append(f"    {m:16s} covered {int(X.sum())}/{X.size}  share {X.mean():.2f}  [{lo:.2f}, {hi:.2f}]  "
                 f"CRPS / proportional by country {min(ratio):.2f}-{max(ratio):.2f}")
        if tag == "main":
            save[f"Mediterranean_pooled_{m}_cover"] = np.array([X.sum(), X.size, lo, hi])
    L.append("")


def main():
    m136 = _load("m136", "136_validation_scores.py")
    m136.N_MIN = N_MIN
    save = {}
    L = [f"154 Mediterranean forests, EFFIS perimeters >= 30 ha, 2000-2025: rolling buffer test with at least {N_MIN} "
         f"training years (test {START}-2025)", ""]
    for key, tag, title in (("burn_all", "main", "A. all burned area in the forest cells (main)"),
                            ("burn", "sens", "B. forest share of the perimeters (CORINE; sensitivity)")):
        years, S = series(key)
        L += [title, "  annual burned area (km2): " + "; ".join(f"{k}: " + " ".join(f"{v:.0f}" for v in s) for k, s in S.items()), "",
              f"  {'series':15s} {'method':16s} {'cover':>7s} {'95% CI':>15s} {'QS':>9s} {'CRPS':>9s} {'CRPS/prop':>9s} {'reserve/loss':>12s}"]
        run(m136, years, S, L, save, tag)
    text = "\n".join(L)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    np.savez(OUT, **save)
    print(text)


if __name__ == "__main__":
    main()
