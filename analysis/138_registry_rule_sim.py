"""138 - The registry buffer rules simulated over the 100-year horizon on the pilot portfolio (reviewer comments 8, 9).

Each cell with afforestation is treated as a project whose credited stock is A(t) = 1 - exp(-t/28) per unit,
issued annually as the stock grows (credits g_t = A(t+1) - A(t)). Reversal times T_m come from the scenarios of
script 131. A reversal at T releases the whole stock A(T) (stand-replacing; no salvage). Rules (sources and
section numbers in paper/notes/registry_rules.md):
  CARB (U.S. Forest Projects 2015, Forest Buffer Account): contribution rho g_t at every issuance, rho = the
      median rating of the 29 Pacific projects (sensitivity: 8.71 % and 17.60 %, the range of the 2015 table);
      no release; an unintentional reversal retires A(T) from the pool and terminates the project; coverage
      100 years after the last issuance (the whole horizon).
  ACR (Standard v8.0, Risk Tool v2.0): rho_m from the Tool on each cell (WHP 2023, NIDRM 2012, NFHL; script 93,
      121); no release; reversal cancelled from the pool, plus a 10 % deductible paid into the pool when the
      reversal exceeds the project's own contributions; termination below baseline. Minimum term 40 years: at
      year 40 the project's remaining contributions are cancelled and later losses are uncovered (one term), or
      the term is renewed through the horizon (renewed).
  Verra (VCS v4.7, NPR tool v5.0, registration and issuance rules v4.6): rho = 12 % (the floor, which the tool
      returns on almost all cells); contributions at five-yearly verifications; 15 % of the project's buffer
      released at each verification from year 10 when the rating has not risen; a loss is cancelled from the
      pool and the project must replenish the excess over its own contributions from later credits after the
      loss is recovered (stock back to its pre-loss level, regrowth A(t - T)); the project's remaining buffer is
      cancelled at the end of its longevity, 40 years (one term) or 100 years (renewed).
Reported per rule and portfolio (closed pool of the portfolio, untruncated ledger):
  P(pool exhausted within 100 years) and within the registry's own coverage window; median exhaustion year;
  shortfall max(0, -min_t P_t) as a share of credits issued; share of reversed projects whose pool draw exceeds
  their own net contributions ("project buffer depleted"), kept separate from the share of projects reversed;
  losses after coverage ended (uncovered); and the framework's reserve, the (1 - c_b/c_u) quantile of the
  carbon loss, for comparison.
Outputs: out/summary_138.txt, out/wu/registry_rule_sim.npz
"""
import importlib.util as ilu
import numpy as np
import pandas as pd


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


H = 100
TAU = 28.0
SUMMARY = "out/summary_138.txt"
OUT = "out/wu/registry_rule_sim.npz"
TAGS = ("t_phi0", "g_phi0", "g_phi09")
A = lambda t: 1 - np.exp(-np.asarray(t, float) / TAU)


def simulate(T, rho, rule, term):
    """T: (K, M) reversal years (H = none); rho: (M,) rating. Returns per-scenario ledger summaries."""
    K, M = T.shape
    yrs = np.arange(H)
    g = A(yrs + 1) - A(yrs)                                     # credits issued in year t per unit (no reversal)
    P = np.zeros(K)
    Pmin = np.zeros(K)
    first_neg = np.full(K, H, np.int16)
    traj = np.zeros((H, 5))                                     # quantiles of pool balance / credits issued, by year
    C = np.zeros((K, M))                                        # own contributions (net of releases)
    Kp = np.zeros((K, M))                                       # pool draws caused by the project
    Rep = np.zeros((K, M))
    issued = np.zeros(K)
    uncovered = np.zeros(K)
    end = H if term == "renewed" else 40
    buf = np.zeros((K, M))                                      # Verra project buffer balance
    acc = np.zeros((K, M))                                      # Verra credits accumulated since last verification
    ob = np.zeros((K, M))                                       # Verra replenishment owed
    cum_iss = np.zeros((K, M))                                  # Verra credits issued to the project (at verifications)
    for t in yrs:
        alive = T > t
        covered = t < end
        # issuance and contributions
        if rule in ("CARB", "ACR"):
            q = np.where(alive & covered, g[t], 0.0) if rule == "ACR" else np.where(alive, g[t], 0.0)
            c = rho[None, :] * q
            P += c.sum(1); C += c; issued += q.sum(1)
        else:                                                   # Verra: verification every 5 years
            acc += np.where(alive & covered, g[t], 0.0)
            # regrowth after a loss: stock A(t - T); credits only beyond the pre-loss stock; replenishment first
            rec = (~alive) & covered & (t - T >= T) & (t >= T)
            gain = np.where(rec, A(t - T + 1) - A(np.maximum(t - T, 0)), 0.0)
            pay = np.minimum(gain, ob); ob -= pay; P += pay.sum(1); Rep += pay
            acc += gain - pay
            if (t + 1) % 5 == 0:
                c = rho[None, :] * acc
                P += c.sum(1); C += c; buf += c; issued += acc.sum(1); cum_iss += acc; acc[:] = 0.0
                if t + 1 >= 10:
                    rel = 0.15 * buf * alive
                    P -= rel.sum(1); buf -= rel; C -= rel
        # reversal at t
        hit = T == t
        if hit.any():
            # the pool compensates credits that have been issued: the whole stock A(t) for annual issuance (CARB,
            # ACR), the stock verified so far for Verra (unverified growth since the last verification is not credited)
            loss = np.where(hit, A(t) if rule != "Verra" else np.minimum(A(t), cum_iss), 0.0)
            if covered or rule == "CARB":
                P -= loss.sum(1); Kp += loss
                if rule == "ACR":
                    ded = np.where(hit & (loss > C + Rep), 0.10 * loss, 0.0)
                    P += ded.sum(1); Rep += ded
                if rule == "Verra":
                    taken = np.minimum(buf, loss)
                    buf -= taken
                    ob += np.where(hit, np.maximum(loss - C, 0.0), 0.0)
            else:
                uncovered += loss.sum(1)
        # end of coverage: remaining project contributions cancelled (ACR, Verra)
        if t == end - 1 and rule != "CARB" and end < H:
            if rule == "ACR":
                x = np.maximum(C + Rep - Kp, 0.0) * (T > t)
                P -= x.sum(1)
            else:
                P -= buf.sum(1); buf[:] = 0.0
        Pmin = np.minimum(Pmin, P)
        traj[t] = np.quantile(P / np.maximum(issued, 1e-12), [0.05, 0.25, 0.5, 0.75, 0.95])
        neg = (P < 0) & (first_neg == H)
        first_neg[neg] = t
    if rule != "CARB" and end < H:                              # losses after the end of coverage
        late = (T >= end) & (T < H)
        uncovered += np.where(late, A(np.minimum(T, H - 1)), 0.0).sum(1)
    rev = T < H
    depleted = (Kp > C + Rep + 1e-12) & rev
    return dict(exhaust=float(np.mean(first_neg < H)), exhaust_cov=float(np.mean(first_neg < end)),
                year=float(np.median(first_neg[first_neg < H])) if np.any(first_neg < H) else np.nan,
                shortfall=float(np.median(np.maximum(-Pmin, 0) / np.maximum(issued, 1e-12))),
                shortfall95=float(np.quantile(np.maximum(-Pmin, 0) / np.maximum(issued, 1e-12), 0.95)),
                reversed_=float(rev.mean()), depleted=float(depleted.sum() / max(rev.sum(), 1)),
                uncovered=float(np.mean(uncovered / np.maximum(issued, 1e-12))), first_neg=first_neg, traj=traj)


def main():
    m90 = _load("m90", "90_plan_portfolio_west.py")
    m93 = _load("m93", "93_protocol_vs_framework.py")
    c = m90.m88.cells()
    M = c["M"]
    nf = np.load("out/wu/pacific_nfhl_hydro.npz")
    acr = nf["acr_mid"] / 100.0
    carb29 = pd.read_csv("out/wu/carb_29_projects_issuance.csv")
    rho_carb = float(np.median(carb29["buffer_share"]))
    cc, npj = m93.carb_cells(c)
    ports = {"all cells": np.ones(M, bool), "California": c["state"] == 0, f"registry-project cells ({npj})": np.isin(np.arange(M), cc)}
    rules = [("CARB", "renewed", lambda: np.full(M, rho_carb)), ("CARB 8.71%", "renewed", lambda: np.full(M, 0.0871)),
             ("CARB 17.60%", "renewed", lambda: np.full(M, 0.1760)),
             ("ACR", "one term", lambda: acr), ("ACR", "renewed", lambda: acr),
             ("Verra", "one term", lambda: np.full(M, 0.12)), ("Verra", "renewed", lambda: np.full(M, 0.12))]
    L = [f"138 registry rules over 100 years (closed pool; CARB rating = median of the 29 Pacific projects {rho_carb:.3f}; "
         f"ACR median {np.median(acr):.3f}; Verra 0.12)", "",
         f"  {'scenarios':9s} {'portfolio':28s} {'rule':12s} {'term':9s} {'P(exh,100y)':>11s} {'P(exh,cov)':>10s} {'yr':>5s} "
         f"{'shortfall':>9s} {'sf95':>6s} {'reversed':>8s} {'depleted':>8s} {'uncovered':>9s} {'frame c=.05':>11s} {'c=.10':>6s}"]
    save = {}
    for tag in TAGS:
        T = np.load(f"out/wu/engine_{tag}.npz")["T"]
        for pn, mk in ports.items():
            Tp = T[:, mk]
            Lk = np.where(Tp < H, A(np.minimum(Tp, H - 1) + 0.5), 0.0).sum(1)
            full = mk.sum() * A(H)
            fr05, fr10 = np.quantile(Lk, 0.95) / full, np.quantile(Lk, 0.90) / full
            for rn, term, rf in rules:
                rho = rf()[mk]
                base = rn.split()[0]
                r = simulate(Tp, rho, base, term)
                L.append(f"  {tag:9s} {pn:28s} {rn:12s} {term:9s} {r['exhaust']:11.3f} {r['exhaust_cov']:10.3f} {r['year']:5.0f} "
                         f"{r['shortfall']:9.3f} {r['shortfall95']:6.3f} {r['reversed_']:8.3f} {r['depleted']:8.3f} {r['uncovered']:9.3f} "
                         f"{fr05:11.3f} {fr10:6.3f}")
                key = f"{tag}|{pn}|{rn}|{term}"
                save[key + "|first_neg"] = r["first_neg"]
                save[key + "|traj"] = r["traj"]
                save[key + "|scal"] = np.array([r[k] for k in ("exhaust", "exhaust_cov", "year", "shortfall", "shortfall95",
                                                               "reversed_", "depleted", "uncovered")] + [fr05, fr10])
                print(L[-1], flush=True)
    open(SUMMARY, "w", encoding="utf-8").write("\n".join(L) + "\n")
    np.savez(OUT, **save)


if __name__ == "__main__":
    main()
