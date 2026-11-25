# Locked holdout test: results

The registration is in `../registration`. It was committed on 2026-11-26 at 00:54 (UTC+8), and its checksum
file was stamped with OpenTimestamps at 01:04, before any holdout data were downloaded. The scores below come
from `analysis/141_holdout_score.py`. The script checked the registered checksums before it ran
(`summary_141.txt`).

## Registered expectations and outcomes

| Expectation | Outcome | Met |
|---|---|---|
| C1: Cox model has positive Brier skill against climatology, 2023–2025 | −0.007 (95% interval −0.032 to +0.015) | no |
| C2: Cox model has higher skill than the calibrated ACR rating | ACR +0.013 (+0.006 to +0.020); Cox exceeds ACR in 4.1% of bootstrap resamples | no |
| C3: shrunk cell frequency has positive skill | −0.009 (−0.034 to +0.014) | no |
| A: lognormal has lower CRPS than the proportional reserve (California 2025) | CRPS ratio 0.27; observed 508 × 10³ acres; all four reserves covered the year | yes |
| B: as A, Australian forests, fire year 2024 | not scored (see departures) | — |
| D: spatial model covers at least as many years as the proportional reserve (pilot loss 2023–2025) | 3 of 3 against 2 of 3; mean quantile score 0.091 against 0.421 (lognormal 0.069) | yes |

The 2001–2022 events of GFC 2025 v1.13 agree with those of v1.10 used in the article in every cell-year. The
CAL FIRE totals of 2015–2024 in the current release equal those used in the article.

## Departures from the protocol

- **Test B was not scored.** Historical Bushfire Boundaries Version 2.0 (January 2026) has ignition dates only up to
  2023, so fire year 2024 is not covered. Its fire-year-2023 total in the forest cells is also much smaller than
  that of the 2024 V3 release used in the article (4,740 km² against 24,312 km²), so it is not a continuation of
  the article's record. Only record counts by ignition year were inspected to reach this conclusion
  (`australia_note.json`). Test B will be scored when a release covering fire year 2024 is published.

## Exploratory analysis (not registered)

`exploratory_141.txt` splits test C by each cell's cumulative natural loss over 2001–2022.
- **Cells with little past loss (983 cells, cumulative loss below 5% of the canopy):** the Cox model under-predicts (mean 0.025 against an observed 0.044) but has positive skill (+0.070).
- **Cells with heavy past loss (441 cells, above 30%):** it over-predicts (0.210 against 0.135), with skill −0.089.

The reliability table of `summary_141.txt` shows the same pattern: the top two deciles were forecast at 0.20 and 0.30 and observed at 0.16 and 0.15. A plausible reading, not tested here, is depletion. Cells that have already lost much of their canopy of 2000 have less of it left to lose, and the hazard model does not represent this.
