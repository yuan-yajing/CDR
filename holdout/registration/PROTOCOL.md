# Locked holdout test of the reversal-risk framework: registration

Registered before any holdout data were downloaded or processed. The forecasts in this folder were computed by
`analysis/141_holdout_register.py` from records that end before the holdout years. They are scored by
`analysis/141_holdout_score.py`, which is registered at the same time and checks the SHA-256 checksums in
`REGISTRATION_SHA256.txt` before it scores anything.

## Holdout data

| Test | Holdout observation | Source to be used | Training record used for the forecast |
|---|---|---|---|
| A | Burned area in California in 2025 (sum of GIS acres of the perimeters with year 2025, all land, 10^3 acres) | CAL FIRE FRAP historical fire perimeters, current release (ArcGIS feature service of CAL FIRE) | CAL FIRE perimeters 2000–2024, release used in the article |
| B | Burned area of the forest cells of Australia outside the Northern Territory in fire year 2024 (July 2024–June 2025), km^2 | Geoscience Australia, Historical Bushfire Boundaries, Version 2.0 (data.gov.au, January 2026) | Bushfire Boundaries Historical 2024 V3, fire years 1990–2023 |
| C | Annual events on the 1,803 pilot cells in 2023, 2024 and 2025: wildfire plus other natural loss of at least 1% of the canopy at 1/6° | Hansen et al. Global Forest Change 2025 v1.13 lossyear tiles 50N_130W, 50N_120W, 40N_130W, 40N_120W, classified by the Sims et al. driver map v1.3 (classes 5 and 7), aggregated as in script 89 | GFC 2022 v1.10, 2001–2022 |
| D | Mean annual loss over the pilot cells (% of canopy) in 2023, 2024 and 2025 | as C | as C |

The gridding, forest masks, event threshold and cell definitions are those of the article (scripts 34, 47, 80, 89).
Only the holdout years are taken from the new releases. The 2001–2022 part of the new GFC release is used only for the
consistency check reported by the scoring script.

## Forecasts (frozen)

- `forecasts_regional.json` holds tests A and B and test D.
  - **A and B:** lognormal (the framework's buffer is its 95% quantile), lognormal with a log-linear trend, the empirical distribution, and the proportional reserve of 1.18 times the historical mean. These are the methods of script 136, part A, applied to all training years.
  - **D:** the 95% quantile of the pilot loss from the spatial model of script 111, with the Cox model fitted through 2022 (with and without the LANDFIRE floor) and the near-term fire multiplier of each year. Also the lognormal of the regional series and the proportional reserve. One fit through 2022 is used for all three years (forecasts one to three years ahead).
- `forecasts_cells.csv` holds test C: event probabilities per cell from climatology, the shrunk cell frequency, the Cox model (script 105, fit through 2022) and the ACR v2.0 rate calibrated on 2001–2022.
- `inputs_sha256.txt` lists the checksums of the input files that the forecasts were computed from.

## Scores and expectations stated in advance

Tests A, B and D are scored as follows.
- Coverage: whether the observed loss is at most the 95% reserve.
- The quantile score at 0.95.
- The CRPS: closed form for the lognormal, energy form for the empirical sample, absolute error for a point reserve. The CRPS of each method is also reported relative to the proportional reserve.

Test C is scored as follows.
- The Brier score.
- The Brier skill against climatology, with a 95% interval from 2,000 bootstrap resamples of whole cells.
- The Murphy decomposition over ten equal-count bins, and the reliability table.

Expectations, written before the data are seen:
1. **C1.** The Cox model has a positive Brier skill against climatology in 2023–2025.
2. **C2.** The Cox model has a higher Brier skill than the calibrated ACR rating.
3. **C3.** The shrunk cell frequency has a positive Brier skill.
4. **A/B.** The lognormal forecast has a lower CRPS than the proportional reserve. With one test year per region, coverage is reported but is not a test of the nominal level.
5. **D.** The spatial model (Cox with floor) covers at least as many of the three years as the proportional reserve.

All scores are reported whatever their outcome. Any departure from this protocol, such as a data field that
differs from the one named above, will be reported as a departure, with its effect.

## Disclosure

The analyst knew of widely reported fire events in 2023–2025 from news coverage before registering, for example
the January 2025 Los Angeles fires. No holdout data had been downloaded or processed. The forecasts are produced
mechanically by the article's methods without any change of method, tuning or choice of years after the article's
analyses.

The timestamp of this registration is the commit of this folder in the code repository. Unless the commit or its
checksum is deposited with an external service before the holdout data are downloaded, the timestamp is not
independently verifiable.
