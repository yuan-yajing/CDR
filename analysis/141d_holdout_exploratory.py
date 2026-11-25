"""141d - Locked holdout test: exploratory analysis after scoring (not registered).

Splits the cell-level forecasts of test C by the cumulative natural loss of each cell over 2001-2022 (share of the
canopy of 2000) to see where the Cox model gains or loses skill against climatology in 2023-2025, and compares
the event frequency by state with the training period. Post hoc; reported separately from the registered scores.
Output: out/holdout/exploratory_141.txt
"""
import numpy as np

REG = "out/holdout/registration"
OBS = "out/holdout/obs/pacific_fire_other_16km_holdout.npz"
OUT = "out/holdout/exploratory_141.txt"
BINS = ((0, 0.05), (0.05, 0.15), (0.15, 0.30), (0.30, 10.0))


def main():
    z = np.load(OBS)
    cf = np.genfromtxt(f"{REG}/forecasts_cells.csv", delimiter=",", names=True)
    r, c = cf["row16"].astype(int), cf["col16"].astype(int)
    X = np.nan_to_num(z["fire"][:, r, c]) + np.nan_to_num(z["other"][:, r, c])
    yrs = z["years"]
    tr, te = X[yrs <= 2022], X[yrs >= 2023]
    cum, ev = tr.sum(0), te >= 0.01
    L = ["141d exploratory (post hoc, not registered): test C by cumulative natural loss 2001-2022", "",
         f"  cumulative loss (share of the canopy of 2000): median {np.median(cum):.3f}, 75% {np.quantile(cum, .75):.3f}, "
         f"90% {np.quantile(cum, .9):.3f}", "",
         f"  {'cumulative loss':16s} {'cells':>6s} {'Cox mean p':>10s} {'observed':>9s} {'skill Cox':>9s} {'skill ACR':>9s}"]
    for lo, hi in BINS:
        m = (cum >= lo) & (cum < hi)
        e = ev[:, m]
        bs = lambda q: np.mean((np.repeat(q[m][None], e.shape[0], 0) - e) ** 2)
        b0 = bs(cf["p_climatology"])
        L.append(f"  {lo:.2f}-{hi:.2f}        {m.sum():6d} {cf['p_cox'][m].mean():10.3f} {e.mean():9.3f} "
                 f"{1 - bs(cf['p_cox']) / b0:+9.3f} {1 - bs(cf['p_acr_calibrated']) / b0:+9.3f}")
    L += ["", "  event frequency by state, 2023-2025 against 2001-2022: " +
          ", ".join(f"{s}: {ev[:, cf['state'] == k].mean():.3f} vs {(tr >= 0.01)[:, cf['state'] == k].mean():.3f}"
                    for k, s in enumerate(("CA", "OR", "WA")))]
    open(OUT, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
