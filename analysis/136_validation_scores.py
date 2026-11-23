"""136 - Proper scores, calibration and coverage uncertainty for the validation tiers (reviewer comment 8).

A. Regional rolling forecasts (tier 6): California (CAL FIRE, all land, test 2010-2024) and Australian forests
   (Geoscience Australia bushfire extents outside the Northern Territory, fire years, test 2000-2023). Before each
   test year t the annual loss y_t is forecast from all earlier years by
     lognormal       LN(mu_t, sd_t) of the log losses (the framework's buffer is its 95 % quantile)
     lognormal+trend the same with a log-linear trend in year
     empirical       the empirical distribution of earlier years
     proportional    a point reserve equal to 1.18 x the mean of earlier years (protocol proxy)
   Scores: CRPS (closed form for the lognormal; energy form for the empirical; absolute error for a point),
   quantile (pinball) score at 0.95, coverage of the 95 % reserve with a Clopper-Pearson 95 % interval,
   probability integral transform (PIT) of the lognormal forecasts.
B. Cell-level reversal forecasts (tier 7): annual events (natural disturbance >= 1 % of canopy) on the 1,803
   pilot cells, fit 2001-2015, test 2016-2022. Forecasts: climatology, shrunk cell frequency, Cox model (script
   105), ACR v2.0 rate calibrated by logistic regression on the training years (script 101). Brier score with
   the Murphy decomposition (reliability, resolution, uncertainty) over ten equal-count bins, Brier skill
   against climatology, and the reliability diagram (observed frequency with Wilson 95 % intervals).
Outputs: out/summary_136.txt, out/wu/validation_scores.npz
"""
import importlib.util as ilu
import numpy as np
from scipy.stats import norm, beta as beta_dist


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_136.txt"
OUT = "out/wu/validation_scores.npz"
BETA = 0.95
N_MIN = 10


def crps_lognormal(y, mu, sd):
    z = (np.log(y) - mu) / sd
    return y * (2 * norm.cdf(z) - 1) - 2 * np.exp(mu + sd ** 2 / 2) * (norm.cdf(z - sd) + norm.cdf(sd / np.sqrt(2)) - 1)


def crps_ensemble(y, x):
    x = np.asarray(x, float)
    return np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x[:, None] - x[None, :]))


def clopper_pearson(k, n, a=0.05):
    lo = beta_dist.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta_dist.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return lo, hi


def rolling(years, loss, start):
    years, loss = np.asarray(years), np.asarray(loss, float)
    test = [k for k, y in enumerate(years) if y >= start and k >= N_MIN]
    z = norm.ppf(BETA)
    rec = {m: dict(q=[], crps=[], pit=[]) for m in ("lognormal", "lognormal+trend", "empirical", "proportional")}
    for k in test:
        h, lh, y = loss[:k], np.log(loss[:k]), loss[k]
        mu, sd = lh.mean(), lh.std(ddof=1)
        rec["lognormal"]["q"].append(np.exp(mu + sd * z))
        rec["lognormal"]["crps"].append(crps_lognormal(y, mu, sd))
        rec["lognormal"]["pit"].append(norm.cdf((np.log(y) - mu) / sd))
        A = np.c_[np.ones(k), years[:k] - years[k]]
        coef, *_ = np.linalg.lstsq(A, lh, rcond=None)
        e = lh - A @ coef
        sdt = np.sqrt(e @ e / (k - 2))
        rec["lognormal+trend"]["q"].append(np.exp(coef[0] + sdt * z))
        rec["lognormal+trend"]["crps"].append(crps_lognormal(y, coef[0], sdt))
        rec["lognormal+trend"]["pit"].append(norm.cdf((np.log(y) - coef[0]) / sdt))
        rec["empirical"]["q"].append(np.quantile(h, BETA))
        rec["empirical"]["crps"].append(crps_ensemble(y, h))
        rec["empirical"]["pit"].append(np.mean(h <= y))
        q = 1.18 * h.mean()
        rec["proportional"]["q"].append(q)
        rec["proportional"]["crps"].append(abs(y - q))
        rec["proportional"]["pit"].append(np.nan)
    yt = loss[test]
    out = {}
    for m, r in rec.items():
        q = np.array(r["q"])
        cov = int((yt <= q).sum())
        out[m] = dict(q=q, crps=np.array(r["crps"]), pit=np.array(r["pit"]), cover=cov, n=len(yt),
                      ci=clopper_pearson(cov, len(yt)), qs=float(np.mean(((yt < q).astype(float) - BETA) * (q - yt))),
                      size=float(q.mean() / yt.mean()))
    return out, years[test], yt


def murphy(p, y, nb=10):
    p, y = p.ravel(), y.ravel().astype(float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, nb + 1)))
    b = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    ob = y.mean()
    rel = res = 0.0
    rows = []
    for k in range(len(edges) - 1):
        mk = b == k
        if not mk.any():
            continue
        n, pk, ok = mk.sum(), p[mk].mean(), y[mk].mean()
        rel += n * (pk - ok) ** 2
        res += n * (ok - ob) ** 2
        zc = 1.96
        den = 1 + zc ** 2 / n
        cen = (ok + zc ** 2 / (2 * n)) / den
        half = zc * np.sqrt(ok * (1 - ok) / n + zc ** 2 / (4 * n * n)) / den
        rows.append((pk, ok, cen - half, cen + half, n))
    N = len(p)
    return dict(bs=float(np.mean((p - y) ** 2)), rel=rel / N, res=res / N, unc=ob * (1 - ob), rows=np.array(rows))


def main():
    m80 = _load("m80", "80_au_validation.py")
    g = np.load("out/g10_retro.npz")
    frac, years, lat, lon, forest, land = m80.au_forest_cells()
    keep = years <= 2023
    au_loss = (frac[keep][:, forest] * 256.0).sum(1)
    regions = {"California": rolling(list(g["years"]), g["annual"], 2010), "Australia": rolling(list(years[keep]), au_loss, 2000)}
    L = ["136 validation scores", "", "A. regional rolling forecasts (test years; CRPS and QS in the loss unit, km2; lower is better)",
         f"  {'region':11s} {'method':16s} {'cover':>7s} {'95% CI of coverage':>19s} {'QS':>9s} {'CRPS':>9s} {'reserve/loss':>12s} {'mean PIT':>8s}"]
    save = {}
    for reg, (out, ty, yt) in regions.items():
        for m, r in out.items():
            L.append(f"  {reg:11s} {m:16s} {r['cover']:3d}/{r['n']:<3d} [{r['ci'][0]:.2f}, {r['ci'][1]:.2f}]{'':>6s} {r['qs']:9.2f} "
                     f"{r['crps'].mean():9.2f} {r['size']:12.2f} {np.nanmean(r['pit']) if m != 'proportional' else np.nan:8.2f}")
            for key in ("q", "crps", "pit"):
                save[f"{reg}_{m}_{key}"] = r[key]
            save[f"{reg}_{m}_cover"] = np.array([r["cover"], r["n"], *r["ci"]])
        save[f"{reg}_years"], save[f"{reg}_y"] = ty, yt
        L.append("")

    # B. cell level
    m90 = _load("m90", "90_plan_portfolio_west.py")
    c = m90.m88.cells()
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    ev = (np.nan_to_num(z["fire"][:, i, j]) + np.nan_to_num(z["other"][:, i, j])) >= 0.01
    yrs = z["years"]
    tr, te = yrs <= 2015, yrs > 2015
    st = c["state"]
    ntr = tr.sum()
    f_cell = ev[tr].mean(0)
    f_state = np.array([f_cell[st == k].mean() for k in range(3)])
    p_frame = (ntr * f_cell + 5 * f_state[st]) / (ntr + 5)
    m105 = _load("m105", "105_cox_pilot.py")
    p_cox = m105.freq_prob("ev_any1", 2015, "clim")
    m101 = _load("m101", "101_cell_brier.py")
    acr = np.load("out/wu/fig_results.npz")["acr_lo"] / 100
    cal = m101.logistic_fit(np.repeat(acr[None], ntr, 0).ravel(), ev[tr].ravel().astype(float))
    preds = {"climatology": np.full(c["M"], ev[tr].mean()), "shrunk frequency": p_frame, "Cox model": p_cox, "ACR rating (calibrated)": cal(acr)}
    yt = ev[te]
    L += ["B. cell-level annual events, fit 2001-2015, test 2016-2022 (Murphy decomposition over ten equal-count bins)",
          f"  {'forecast':26s} {'Brier':>9s} {'skill':>7s} {'reliability':>11s} {'resolution':>10s} {'uncertainty':>11s} {'mean p':>7s}"]
    b0 = None
    for nm, p in preds.items():
        P = np.repeat(p[None], te.sum(), 0)
        d = murphy(P, yt) if p.std() > 0 else dict(bs=float(np.mean((P - yt) ** 2)), rel=float((p.mean() - yt.mean()) ** 2), res=0.0,
                                                    unc=yt.mean() * (1 - yt.mean()), rows=np.array([(p.mean(), yt.mean(), np.nan, np.nan, yt.size)]))
        b0 = d["bs"] if b0 is None else b0
        L.append(f"  {nm:26s} {d['bs']:9.5f} {1 - d['bs'] / b0:+7.3f} {d['rel']:11.5f} {d['res']:10.5f} {d['unc']:11.5f} {p.mean():7.4f}")
        save[f"cell_{nm}_rows"] = d["rows"]
        save[f"cell_{nm}_scores"] = np.array([d["bs"], 1 - d["bs"] / b0, d["rel"], d["res"], d["unc"]])
    L += [f"  base rate: training {ev[tr].mean():.4f}, test {ev[te].mean():.4f} (ratio {ev[te].mean() / ev[tr].mean():.2f})"]
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")
    np.savez(OUT, **save)
    print("\n".join(L))


if __name__ == "__main__":
    main()
