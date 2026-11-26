"""131 - Reversal scenarios on the pilot cells under the revised dependence model (reviewer comments 2 and 3).

Main engine (persistence phi = 0): year-by-year simulation. For mechanism m (wildfire, other natural
disturbance) and scenario k,
    shared climate-response multiplier   M_k = exp(sigma_m xi_k - sigma_m^2 / 2),  xi_k ~ N(0, 1), all cells
    annual latent field                  Z_t ~ N(0, R),  R_ij = a1 exp(-d_ij / l1) + a2 exp(-d_ij / l2),  i.i.d. in t
    t copula                             X_t = Z_t / sqrt(W_t),  W_t ~ chi2_nu / nu, one per year for the region
    event                                F_nu(X_it) > 1 - q_itk,   q_itk = 1 - exp(-M_k dH_it)
dH_it is the annual increment of cell i's cumulative hazard (Cox model with the LANDFIRE floor and the decadal
multipliers of script 90). With independent years each cell's reversal-time distribution given M_k is exactly
that of the hazard model, whatever the copula across cells. Reversal time = first event of either mechanism
(cross-mechanism correlation 0). (R, nu) are the pairwise-composite-likelihood estimates of script 130.

Persistent shocks (phi > 0): year by year with AR(1) persistence of Z_t and of the Gaussian driver of W_t, and the
annual thresholds inflated by the ratio calibrated in script 130b so that the reversal-time margins stay those of
the hazard model (configurations *_ann; the nodes of the posterior of phi, script 140).
The limit phi = 1 uses the single-draw construction of the plan: one latent draw per scenario with the
horizon-scale correlation rho_H = rho_sigma + (1 - rho_sigma) g(rho_a; phi) (scripts 83, 88), Gaussian, or t with
nu of script 130. The single-draw construction is also run at phi = 0 and 0.9 as a check against the year-by-year
engine.

Outputs: out/wu/engine_<tag>.npz with T (K x M, int16; H = no reversal) and the configuration.
Usage: python 131_annual_engine.py [tag ...]
"""
import sys
import time
import importlib.util as ilu
import numpy as np
from scipy.special import stdtr, ndtr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


K = 4000
SEED = 131


def fitted():
    z = np.load("out/wu/tail_dependence_pilot.npz")
    m130 = _load("m130", "130_tail_dependence.py")
    nus = z["nus"]
    kb = int(np.argmax(z["logcl"]))
    kg = int(np.flatnonzero(np.isinf(nus))[0])
    par = lambda k: dict(zip(("a1", "l1", "a2", "l2"), m130.rho_of(z["theta"][k], np.array([1.0]))[1]))
    return dict(nu=float(nus[kb]), t=par(kb), g=par(kg))


def corr_matrix(D, p):
    R = p["a1"] * np.exp(-D / p["l1"]) + p["a2"] * np.exp(-D / p["l2"])
    np.fill_diagonal(R, 1.0)
    return R


def year_by_year(md, D, nu, par, use_sigma, K=K, seed=SEED):
    H, M = md.Hf.shape[0], md.M
    rng = np.random.default_rng(seed)
    T = np.full((K, M), H, np.int16)
    Lc = np.linalg.cholesky(corr_matrix(D, par) + 1e-9 * np.eye(M))
    for Hc, sig in ((md.Hf, md.sig_f), (md.Ho, md.sig_o)):
        dH = np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0)
        mult = np.exp(sig * rng.standard_normal(K) - sig * sig / 2) if use_sigma else np.ones(K)
        alive = np.ones((K, M), bool)
        for t in range(H):
            Z = (Lc @ rng.standard_normal((M, K))).T
            U = stdtr(nu, Z / np.sqrt(rng.chisquare(nu, K) / nu)[:, None]) if np.isfinite(nu) else ndtr(Z)
            ev = alive & (U > np.exp(-mult[:, None] * dH[t][None, :]))
            T[ev & (T > t)] = t
            alive &= ~ev
    return T


def year_by_year_persistent(md, D, nu, par, use_sigma, phi, ratio, K=K, seed=SEED):
    """Year-by-year engine with AR(1) persistence phi of the annual latent field Z_t and of the Gaussian driver G_t
    of the mixing variable W_t (script 130b); thresholds inflated by the calibrated ratio so that the reversal-time
    distribution of every cell stays that of the hazard model given the shared multiplier."""
    m130b = _load("m130b", "130b_persistence_tables.py")
    H, M = md.Hf.shape[0], md.M
    rng = np.random.default_rng(seed)
    T = np.full((K, M), H, np.int16)
    Lc = np.linalg.cholesky(corr_matrix(D, par) + 1e-9 * np.eye(M))
    a = np.sqrt(1 - phi * phi)
    for Hc, sig in ((md.Hf, md.sig_f), (md.Ho, md.sig_o)):
        dH = np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0)
        mult = np.exp(sig * rng.standard_normal(K) - sig * sig / 2) if use_sigma else np.ones(K)
        alive = np.ones((K, M), bool)
        Z = (Lc @ rng.standard_normal((M, K))).T
        G = rng.standard_normal(K)
        for t in range(H):
            if t > 0:
                Z = phi * Z + a * (Lc @ rng.standard_normal((M, K))).T
                G = phi * G + a * rng.standard_normal(K)
            if np.isfinite(nu):
                U = stdtr(nu, Z / np.sqrt(m130b.w_of_g(G, nu))[:, None])
            else:
                U = ndtr(Z)
            q = 1 - np.exp(-mult[:, None] * dH[t][None, :])
            qt = m130b.inflate(q, t, ratio)
            ev = alive & (U > 1 - qt)
            T[ev & (T > t)] = t
            alive &= ~ev
    return T


def single_draw(md, D, phi, use_sigma, nu, par, tables, K=K, seed=SEED):
    """Plan's construction: one latent draw per scenario with the horizon correlation; t copula if nu finite."""
    m90 = md._m90
    H, M = md.Hf.shape[0], md.M
    rng = np.random.default_rng(seed)
    m88 = m90.m88
    saved = dict(m88.ANNUAL)
    m88.ANNUAL.update(par)
    try:
        Cf = m88.horizon_corr(D, md.pf, phi, md.sig_f if use_sigma else 0.0, tables)
        Co = m88.horizon_corr(D, np.clip(md.po, 0.03, None), phi, md.sig_o if use_sigma else 0.0, tables)
    finally:
        m88.ANNUAL.clear(); m88.ANNUAL.update(saved)
    T = np.full((K, M), H, np.int16)
    for C, Hc in ((Cf, md.Hf), (Co, md.Ho)):
        w, V = np.linalg.eigh(C)
        Lc = V * np.sqrt(np.clip(w, 1e-10, None))
        Z = (Lc @ rng.standard_normal((M, K))).T
        if np.isfinite(nu):
            Z = Z / np.sqrt(rng.chisquare(nu, K) / nu)[:, None]
            V_ = stdtr(nu, -Z)
        else:
            V_ = ndtr(-Z)
        LW = -np.log(V_)
        Tm = np.empty((K, M), np.int16)
        for i in range(M):
            Tm[:, i] = np.searchsorted(Hc[:, i], LW[:, i])
        T = np.minimum(T, np.minimum(Tm, H))
    return T


def independent(md, K=K, seed=SEED):
    H, M = md.Hf.shape[0], md.M
    rng = np.random.default_rng(seed)
    T = np.full((K, M), H, np.int16)
    for Hc in (md.Hf, md.Ho):
        E = -np.log(rng.random((K, M)))
        for i in range(M):
            T[:, i] = np.minimum(T[:, i], np.searchsorted(Hc[:, i], E[:, i]))
    return T


CONFIGS = {   # tag: (engine, copula, phi, shared multiplier)
    "indep": ("indep", None, None, False),
    "t_phi0": ("annual", "t", 0.0, True),            # main
    "g_phi0": ("annual", "g", 0.0, True),            # Gaussian lower bound
    "t_phi0_nosig": ("annual", "t", 0.0, False),
    "g_phi0_nosig": ("annual", "g", 0.0, False),
    "g_phi0_single": ("single", "g", 0.0, True),     # check of the single-draw approximation
    "g_phi09": ("single", "g", 0.9, True),
    "g_phi1": ("single", "g", 1.0, True),
    "t_phi1": ("single", "t", 1.0, True),
    # larger sets of the main case and of the independent reference (marginal contributions, term structure,
    # attainable confidence; script 142)
    "t_phi0_k12": ("annual", "t", 0.0, True, 12000),
    "indep_k12": ("indep", None, None, False, 12000),
    # year by year with persistent shocks (script 130b); the nodes of the posterior of phi (script 140)
    **{f"t_phi{p:g}_ann": ("persist", "t", p, True) for p in (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)},
    "g_phi0.9_ann": ("persist", "g", 0.9, True),
}


def main(tags):
    m90 = _load("m90", "90_plan_portfolio_west.py")
    md = m90.Model("ssp370", 1.0)
    md._m90 = m90
    D = m90.m88.gc_dist(md.c["lat"], md.c["lon"])
    f = fitted()
    tables = None
    for tag in tags:
        eng, cop, phi, sig = CONFIGS[tag][:4]
        kk = CONFIGS[tag][4] if len(CONFIGS[tag]) > 4 else K
        sd = SEED if kk == K else SEED + 12
        t0 = time.time()
        nu = f["nu"] if cop == "t" else np.inf
        par = f["t"] if cop == "t" else f["g"]
        if eng == "indep":
            T = independent(md, K=kk, seed=sd)
        elif eng == "annual":
            T = year_by_year(md, D, nu, par, sig, K=kk, seed=sd)
        elif eng == "persist":
            m130b = _load("m130b", "130b_persistence_tables.py")
            T = year_by_year_persistent(md, D, nu, par, sig, phi, m130b.table(np.load(m130b.OUT), nu, phi))
        else:
            if tables is None:
                tables = {p: m90.m88.transfer_table(p) for p in (0.0, 0.9, 1.0)}
            T = single_draw(md, D, phi, sig, nu, par, tables)
        np.savez_compressed(f"out/wu/engine_{tag}.npz", T=T, phi=np.nan if phi is None else phi, nu=nu, sigma=sig,
                            par=np.array([par[k] for k in ("a1", "l1", "a2", "l2")]) if cop else np.zeros(4), engine=eng)
        H = md.Hf.shape[0]
        print(f"{tag:14s} engine={eng} nu={nu} phi={phi} sigma={sig}: mean P(reversal) sim {(T < H).mean():.3f} "
              f"(hazard model {md.p.mean():.3f}); {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(CONFIGS))
