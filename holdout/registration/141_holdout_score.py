"""141 - Locked holdout test, step 3: scoring (registered together with the forecasts of 141_holdout_register.py).

Checks the SHA-256 of the registered forecast files, reads the holdout observations, and scores
  A, B  regional forecasts: whether the 95% reserve covered the loss, the quantile (pinball) score at 0.95, and the
        CRPS (closed form for the lognormal, energy form for the empirical sample, absolute error for a point
        reserve), with the CRPS of each method relative to the proportional reserve;
  C     cell-level event probabilities on 2023-2025: Brier score, Brier skill against climatology with a 95%
        interval from 2,000 bootstrap resamples of cells (whole cells, all three years), the Murphy decomposition
        over ten equal-count bins, and the reliability table;
  D     pilot regional loss: coverage of the 95% quantile in each year and the mean quantile score.
It also compares the 2001-2022 events of the new GFC version with those used in the article.
Observations (written by the data steps 141a-141c):
  out/holdout/obs/calfire_2025.json        {"year": 2025, "annual": burned area in 10^3 acres}
  out/holdout/obs/australia_fy2024.json    {"fire_year": 2024, "annual": forest burned area in km^2}
  out/holdout/obs/pacific_fire_other_16km_holdout.npz   fire, other (years x rows x cols), lat, lon, years
Output: out/holdout/summary_141.txt
"""
import hashlib
import importlib.util as ilu
import json
import os
import numpy as np
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


REG = "out/holdout/registration"
OBS = "out/holdout/obs"
SUMMARY = "out/holdout/summary_141.txt"
BETA = 0.95
NBOOT = 2000


def verify():
    bad = []
    for line in open(os.path.join(REG, "REGISTRATION_SHA256.txt"), encoding="utf-8"):
        h, p = line.split()
        p = p.lstrip("*")
        if hashlib.sha256(open(os.path.join(REG, p), "rb").read()).hexdigest() != h:
            bad.append(p)
    sha = lambda q: hashlib.sha256(open(q, "rb").read()).hexdigest()
    if sha(os.path.abspath(__file__)) != sha(os.path.join(REG, "141_holdout_score.py")):
        bad.append("the running scoring script differs from the registered copy")
    if bad:
        raise SystemExit(f"registered files changed: {bad}")


def crps_lognormal(y, mu, sd):
    z = (np.log(y) - mu) / sd
    return y * (2 * norm.cdf(z) - 1) - 2 * np.exp(mu + sd ** 2 / 2) * (norm.cdf(z - sd) + norm.cdf(sd / np.sqrt(2)) - 1)


def crps_ensemble(y, x):
    x = np.asarray(x, float)
    return np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :]))


def qs(y, q):
    return ((y < q) - BETA) * (q - y)


def score_regional(f, y, L, name):
    rows = {"lognormal": (f["lognormal"]["q95"], crps_lognormal(y, f["lognormal"]["mu"], f["lognormal"]["sd"])),
            "lognormal+trend": (f["lognormal_trend"]["q95"], crps_lognormal(y, f["lognormal_trend"]["mu"], f["lognormal_trend"]["sd"])),
            "empirical": (f["empirical"]["q95"], crps_ensemble(y, f["empirical"]["sample"])),
            "proportional": (f["proportional"]["q"], abs(y - f["proportional"]["q"]))}
    L.append(f"{name}: observed {y:.1f} ({f['unit']}), year {f['target']}")
    c0 = rows["proportional"][1]
    for m, (q, cr) in rows.items():
        L.append(f"    {m:16s} reserve {q:10.1f}  covered {'yes' if y <= q else 'no ':3s}  QS {qs(y, q):10.2f}  CRPS {cr:10.2f}"
                 f"  CRPS / proportional {cr / c0:5.2f}")
    return rows


def murphy(p, y, nb=10):
    p, y = p.ravel(), y.ravel().astype(float)
    edges = np.quantile(p, np.linspace(0, 1, nb + 1))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, nb - 1)
    yb = y.mean()
    rel = res = 0.0
    rows = []
    for k in range(nb):
        m = b == k
        if m.sum() == 0:
            continue
        pk, ok = p[m].mean(), y[m].mean()
        rel += m.sum() * (pk - ok) ** 2
        res += m.sum() * (ok - yb) ** 2
        rows.append((pk, ok, int(m.sum())))
    n = y.size
    return dict(bs=float(np.mean((p - y) ** 2)), rel=rel / n, res=res / n, unc=yb * (1 - yb), rows=rows)


def main():
    verify()
    f = json.load(open(os.path.join(REG, "forecasts_regional.json"), encoding="utf-8"))
    L = ["141 locked holdout test: scores of the registered forecasts", ""]
    for key, fn, nm in (("A_california", "calfire_2025.json", "A California"), ("B_australia", "australia_fy2024.json", "B Australia")):
        p = os.path.join(OBS, fn)
        if os.path.exists(p):
            score_regional(f[key], float(json.load(open(p, encoding="utf-8"))["annual"]), L, nm)
        else:
            L.append(f"{nm}: observation not available ({fn})")
        L.append("")
    p = os.path.join(OBS, "pacific_fire_other_16km_holdout.npz")
    if not os.path.exists(p):
        L.append("C, D: holdout loss record not available")
    else:
        z = np.load(p)
        cf = np.genfromtxt(os.path.join(REG, "forecasts_cells.csv"), delimiter=",", names=True)
        r, c = cf["row16"].astype(int), cf["col16"].astype(int)
        yrs = z["years"]
        X = np.nan_to_num(z["fire"][:, r, c]) + np.nan_to_num(z["other"][:, r, c])
        test = np.isin(yrs, (2023, 2024, 2025))
        ev = X[test] >= 0.01
        L.append(f"C cell-level events, test years {list(yrs[test])}, {ev.shape[1]} cells; base rate {ev.mean():.4f} "
                 f"(training {f['C_cells']['base_rate_training']:.4f}); by year " + ", ".join(f"{int(y)}: {e:.4f}" for y, e in zip(yrs[test], ev.mean(1))))
        preds = {k: cf[k] for k in ("p_climatology", "p_shrunk", "p_cox", "p_acr_calibrated")}
        P = {k: np.repeat(v[None], ev.shape[0], 0) for k, v in preds.items()}
        bs = {k: float(np.mean((P[k] - ev) ** 2)) for k in P}
        rng = np.random.default_rng(1411)
        idx = rng.integers(0, ev.shape[1], (NBOOT, ev.shape[1]))
        boot = {k: np.array([1 - np.mean((P[k][:, b] - ev[:, b]) ** 2) / np.mean((P["p_climatology"][:, b] - ev[:, b]) ** 2) for b in idx]) for k in P}
        L.append(f"    {'forecast':18s} {'Brier':>9s} {'skill':>7s} {'95% interval':>17s} {'reliab.':>8s} {'resol.':>8s} {'mean p':>7s}")
        for k in P:
            d = murphy(P[k], ev) if preds[k].std() > 0 else dict(bs=bs[k], rel=(preds[k].mean() - ev.mean()) ** 2, res=0.0, rows=[])
            lo, hi = np.quantile(boot[k], [0.025, 0.975])
            L.append(f"    {k:18s} {bs[k]:9.5f} {1 - bs[k] / bs['p_climatology']:+7.3f} [{lo:+.3f}, {hi:+.3f}] {d['rel']:8.5f} {d['res']:8.5f} {preds[k].mean():7.4f}")
            if k == "p_cox":
                L.append("      reliability (mean forecast, observed frequency, n): " + "; ".join(f"{a:.3f} {b:.3f} {n_}" for a, b, n_ in d["rows"]))
        L.append(f"    P(skill of Cox > skill of calibrated ACR) over bootstrap resamples: {np.mean(boot['p_cox'] > boot['p_acr_calibrated']):.3f}")
        old = np.load("out/wu/pacific_fire_other_16km.npz")
        Xo = np.nan_to_num(old["fire"][:, r, c]) + np.nan_to_num(old["other"][:, r, c])
        same = np.isin(yrs, old["years"])
        agree = np.mean((X[same] >= 0.01) == (Xo >= 0.01))
        L.append(f"    consistency of the new loss version with the article's for 2001-2022: event agreement {agree:.4f}, "
                 f"correlation of the regional series {np.corrcoef(X[same].mean(1), Xo.mean(1))[0, 1]:.3f}")
        L.append("")
        d = f["D_pilot_regional"]
        loss = X[test].mean(1) * 100
        L.append("D pilot regional loss (% of canopy): observed " + ", ".join(f"{int(y)}: {v:.2f}" for y, v in zip(yrs[test], loss)))
        for m in ("spatial_cox_floor", "spatial_cox_only", "lognormal", "proportional"):
            q = np.asarray(d[m] if isinstance(d[m], list) else [d[m]] * 3, float)
            L.append(f"    {m:18s} reserves " + ", ".join(f"{v:.2f}" for v in q) + f"  covered {int((loss <= q).sum())}/3  mean QS {np.mean(qs(loss, q)):.3f}")
    text = "\n".join(L)
    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
