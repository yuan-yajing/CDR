"""141 - Locked holdout test, step 1: registration of the forecasts (reviewer comment 8: pre-register the validation).

The forecasts below are computed only from records that end before the holdout years, by the unchanged methods of
scripts 111 and 136, and are frozen before any holdout data are downloaded. The scoring script 141_holdout_score.py
is written and registered at the same time.

  A  California, annual burned area of the CAL FIRE perimeters (all land, 10^3 acres): forecast for 2025 from
     2000-2024 (out/g10_retro.npz, script 34); lognormal (the framework's buffer is its 95% quantile), lognormal
     with a log-linear trend, empirical, and the protocol proxy 1.18 x mean (script 136, part A).
  B  Australian forests, burned area of the Geoscience Australia bushfire boundaries (km^2, forest cells outside the
     Northern Territory): forecast for fire year 2024 (July 2024 - June 2025) from fire years 1990-2023 (script 80);
     same four methods.
  C  Pilot cells, annual event = wildfire plus other natural loss >= 1% of the canopy (GFC x Sims et al. drivers,
     1/6 degree, script 89): event probabilities for 2023, 2024 and 2025 from 2001-2022: climatology, shrunk cell
     frequency (k = 5 pseudo-years towards the state mean), Cox model (script 105, fit through 2022, covariates
     clim), ACR v2.0 rate calibrated by logistic regression on 2001-2022 (script 136, part B).
  D  Pilot cells, uniform afforestation, annual loss (% of canopy): 95% quantile for 2023, 2024 and 2025 from the
     spatial model of script 111 (Cox through 2022 with the LANDFIRE floor and the near-term fire multiplier of the
     forecast year, Gaussian annual correlation, 20,000 draws), the lognormal of the regional series 2001-2022 and
     1.18 x its mean. Unlike script 111, which refits each year, all three years use the fit through 2022.

Outputs: out/holdout/registration/{forecasts_regional.json, forecasts_cells.csv, inputs_sha256.txt}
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


OUTDIR = "out/holdout/registration"
BETA = 0.95
K_SPATIAL = 20000
SEED = 141
INPUTS = ["out/g10_retro.npz", "out/wu/pacific_fire_other_16km.npz", "out/wu/landfire_hazard.npy", "out/wu/fig_results.npz",
          "out/wu/cox_pacific.csv"] + [f"out/wu/cox_{r}_2022_60_clim_{p}.csv" for r in ("ev_any1", "ev_fire", "ev_other")
                                       for p in ("fixed", "u", "year")] + \
         [f"out/wu/cox_{r}_2022_60_clim_{p}.csv" for r in ("sev_fire", "sev_other") for p in ("fixed", "u")]


def regional(years, loss, target):
    """Forecasts of the loss in year `target` from all earlier years (methods of script 136, part A)."""
    years, h = np.asarray(years, float), np.asarray(loss, float)
    lh, k, z = np.log(h), len(h), norm.ppf(BETA)
    mu, sd = lh.mean(), lh.std(ddof=1)
    A = np.c_[np.ones(k), years - target]
    coef, *_ = np.linalg.lstsq(A, lh, rcond=None)
    e = lh - A @ coef
    sdt = float(np.sqrt(e @ e / (k - 2)))
    return {"target": int(target), "training_years": [int(years[0]), int(years[-1])], "n_training": k,
            "lognormal": {"mu": float(mu), "sd": float(sd), "q95": float(np.exp(mu + sd * z))},
            "lognormal_trend": {"mu": float(coef[0]), "sd": sdt, "q95": float(np.exp(coef[0] + sdt * z))},
            "empirical": {"sample": [float(v) for v in h], "q95": float(np.quantile(h, BETA))},
            "proportional": {"q": float(1.18 * h.mean())}}


def main():
    os.environ["PILOT_HAZARD"] = "shrunk"                       # as script 111
    os.makedirs(OUTDIR, exist_ok=True)
    out = {"beta": BETA}
    # A California
    g = np.load("out/g10_retro.npz")
    assert int(g["years"][-1]) == 2024
    out["A_california"] = dict(regional(g["years"], g["annual"], 2025), unit="10^3 acres, CAL FIRE perimeters, all land")
    # B Australia
    m80 = _load("m80", "80_au_validation.py")
    frac, years, lat, lon, forest, land = m80.au_forest_cells()
    keep = years <= 2023
    au = (frac[keep][:, forest] * 256.0).sum(1)
    out["B_australia"] = dict(regional(years[keep], au, 2024), unit="km^2 burned in forest cells (fire year July-June)",
                              n_forest_cells=int(forest.sum()))
    # C cells
    m90 = _load("m90", "90_plan_portfolio_west.py")
    m88 = m90.m88
    c = m88.cells()
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    assert int(z["years"][-1]) == 2022
    i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    X = np.nan_to_num(z["fire"][:, i, j]) + np.nan_to_num(z["other"][:, i, j])
    ev = X >= 0.01
    st, n = c["state"], ev.shape[0]
    f_cell = ev.mean(0)
    f_state = np.array([f_cell[st == k].mean() for k in range(3)])
    m105 = _load("m105", "105_cox_pilot.py")
    m101 = _load("m101", "101_cell_brier.py")
    acr = np.load("out/wu/fig_results.npz")["acr_lo"] / 100
    cal = m101.logistic_fit(np.repeat(acr[None], n, 0).ravel(), ev.ravel().astype(float))
    cells = {"cell": np.arange(c["M"]), "lat": c["lat"], "lon": c["lon"], "state": st, "row16": i, "col16": j,
             "p_climatology": np.full(c["M"], ev.mean()), "p_shrunk": (n * f_cell + 5 * f_state[st]) / (n + 5),
             "p_cox": m105.freq_prob("ev_any1", 2022, "clim"), "p_acr_calibrated": cal(acr), "acr_rate": acr}
    hdr = list(cells)
    with open(os.path.join(OUTDIR, "forecasts_cells.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(hdr) + "\n")
        for r in range(c["M"]):
            fh.write(",".join(f"{cells[k][r]:.8g}" if isinstance(cells[k][r], (float, np.floating)) else str(cells[k][r]) for k in hdr) + "\n")
    out["C_cells"] = {"event": "wildfire + other natural loss >= 0.01 of canopy, 1/6 degree", "training_years": [2001, 2022],
                      "test_years": [2023, 2024, 2025], "n_cells": int(c["M"]), "base_rate_training": float(ev.mean())}
    # D spatial regional
    loss = X.mean(1) * 100
    lf = np.load("out/wu/landfire_hazard.npy")
    lf = np.where(np.isfinite(lf), lf, np.nanmedian(lf))
    m111 = _load("m111", "111_spatial_retro.py")
    A = m111.ANNUAL
    D = m88.gc_dist(c["lat"], c["lon"])
    C = A["a1"] * np.exp(-D / A["l1"]) + A["a2"] * np.exp(-D / A["l2"])
    np.fill_diagonal(C, 1.0)
    w, V = np.linalg.eigh(C)
    Lc = V * np.sqrt(np.clip(w, 1e-10, None))
    rng = np.random.default_rng(SEED)
    fn, _ = m88.multipliers(c, "fire", "ssp370")
    rf, ro = m105.rate("fire", 2022, "clim"), m105.rate("other", 2022, "clim")
    lh = np.log(loss)
    d = {"unit": "% of canopy, mean over the pilot cells", "training_years": [2001, 2022], "years": [2023, 2024, 2025],
         "spatial_cox_floor": [], "spatial_cox_only": [],
         "lognormal": float(np.exp(lh.mean() + lh.std(ddof=1) * norm.ppf(BETA))), "proportional": float(1.18 * loss.mean())}
    for Y in (2023, 2024, 2025):
        mf = 1 + (fn - 1) * max(Y + 0.5 - 2011, 0) / (2035 - 2011)
        U = norm.cdf((Lc @ rng.standard_normal((c["M"], K_SPATIAL))).T)
        for key, r in (("spatial_cox_floor", np.maximum(rf, lf) * mf + ro), ("spatial_cox_only", rf * mf + ro)):
            d[key].append(float(np.quantile((U < np.clip(r, 0, 1)[None]).mean(1) * 100, BETA)))
    out["D_pilot_regional"] = d
    with open(os.path.join(OUTDIR, "forecasts_regional.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(OUTDIR, "inputs_sha256.txt"), "w", encoding="utf-8", newline="\n") as fh:
        for p in INPUTS:
            fh.write(f"{hashlib.sha256(open(p, 'rb').read()).hexdigest()}  {p}\n")
    print(json.dumps({k: v for k, v in out.items() if k != "B_australia" and k != "A_california"}, indent=1)[:1500])
    for k in ("A_california", "B_australia"):
        r = out[k]
        print(k, r["target"], "lognormal q95", round(r["lognormal"]["q95"], 1), "trend q95", round(r["lognormal_trend"]["q95"], 1),
              "empirical q95", round(r["empirical"]["q95"], 1), "proportional", round(r["proportional"]["q"], 1))


if __name__ == "__main__":
    main()
