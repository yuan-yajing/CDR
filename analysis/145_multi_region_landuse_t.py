"""145 - Multi-region portfolio with land-use conversion (script 117) in the main dependence configuration
(year-by-year t copula for wildfire and other natural disturbance as in script 144; land-use conversion simulated
year by year with a Gaussian copula of the deforestation two-scale fits of script 117 and independent years).

Cells, hazards, land-use scenarios, calibration and problems are those of script 117. losses3_t() replaces
m117.losses3: the three mechanisms are simulated jointly, and with rho_l > 0 the land-use field of each year is
correlated with the Gaussian part of the wildfire field of the same year. lu_sig adds a shared multiplier of the
land-use hazard within each region (kappa = 1), as in script 117.
Used by 146_multi_region_albedo_t.py.
Outputs: out/summary_145.txt (format of summary_117), out/wu/multi_region_lu_t.npz
"""
import importlib.util as ilu
import numpy as np
from scipy.special import ndtr, stdtr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m117 = _load("m117", "117_multi_region_landuse.py")
m144 = _load("m144", "144_multi_region_t.py")
m116, m90, m88 = m117.m116, m117.m90, m117.m88
m130b = m144.m130b
REG, NR = m116.REG, m116.NR
SUMMARY, OUT = "out/summary_145.txt", "out/wu/multi_region_lu_t.npz"
K, SEED = m144.K, m144.SEED
m116.uniform = m144.uniform_loss_scale


def _mult(md, mech, kappa, sig_on, rng):
    sig = m116.SIG[f"{mech}_sigma"] if sig_on else np.zeros(NR)
    Kp = m116.SIG[f"{mech}_kappa"] if kappa == "est" else np.where(np.eye(NR, dtype=bool), 1.0, float(kappa))
    xi = rng.standard_normal((K, NR)) @ m144.unit_corr(Kp).T
    reg = md.c["reg"]
    return np.exp(sig[reg][None, :] * xi[:, reg] - sig[reg][None, :] ** 2 / 2)


def _chols(md, par_of, cross_annual=False):
    blocks = []
    for a, ia in enumerate(md.idx):
        R = m116.two_scale(m88.gc_dist(md.c["lat"][ia], md.c["lon"][ia]), par_of(REG[a]))
        np.fill_diagonal(R, 1.0)
        blocks.append(R)
    if cross_annual:
        C = np.zeros((md.M, md.M))
        for a, ia in enumerate(md.idx):
            for b, ib in enumerate(md.idx):
                C[np.ix_(ia, ib)] = blocks[a] if a == b else max(m116.CROSS[a, b], 0.0)
        return [(np.arange(md.M), m144.psd_factor(C))]
    return [(ia, np.linalg.cholesky(blocks[a] + 1e-9 * np.eye(len(ia)))) for a, ia in enumerate(md.idx)]


def losses3_t(md, phi=0.0, rho_l=0.0, lu_sig=None, kappa="est", sig_on=True, cross_annual=False, seed=SEED):
    """Cooling loss per unit (K x M), first event of wildfire, other natural disturbance and land-use conversion."""
    M, H = md.M, md.Hf.shape[0]
    rng = np.random.default_rng(seed)
    mechs = [("fire", md.Hf), ("other", md.Ho)] + ([("lu", md.Hl)] if md.lu is not None else [])
    dH = {k: np.diff(np.vstack([np.zeros((1, M)), Hc]), axis=0) for k, Hc in mechs}
    mult = {k: _mult(md, k, kappa, sig_on, rng) for k in ("fire", "other")}
    if "lu" in dH:
        if lu_sig is None:
            mult["lu"] = np.ones((K, M))
        else:
            xi = rng.standard_normal((K, NR))
            reg = md.c["reg"]
            mult["lu"] = np.exp(lu_sig[reg][None, :] * xi[:, reg] - lu_sig[reg][None, :] ** 2 / 2)
    chol = {k: _chols(md, lambda r: m144.PAR[r], cross_annual) for k in ("fire", "other")}
    if "lu" in dH:
        chol["lu"] = _chols(md, lambda r: m117.FITS[r][0])
    nu = {k: [m144.NU[r] for r in REG] for k in ("fire", "other")}
    nu["lu"] = [np.inf] * NR
    a_ = np.sqrt(1 - phi * phi)
    tabs = {k: [m144.ratio_table(v, phi) if phi > 0 else None for v in nu[k]] for k in dH}
    Z = {k: np.empty((K, M)) for k in dH}
    G = {k: rng.standard_normal((K, NR)) for k in dH}
    T = np.full((K, M), H, np.int16)
    alive = np.ones((K, M), bool)
    for t in range(H):
        ev = np.zeros((K, M), bool)
        for k in dH:
            for idx, Lc in chol[k]:
                e = (Lc @ rng.standard_normal((len(idx), K))).T
                Z[k][:, idx] = e if (t == 0 or phi == 0) else phi * Z[k][:, idx] + a_ * e
            if t > 0:
                G[k] = phi * G[k] + a_ * rng.standard_normal((K, NR)) if phi > 0 else rng.standard_normal((K, NR))
        if rho_l and "lu" in dH:
            Zl = rho_l * Z["fire"] + np.sqrt(1 - rho_l ** 2) * Z["lu"]
        else:
            Zl = Z.get("lu")
        for k in dH:
            Zk = Zl if k == "lu" else Z[k]
            U = np.empty((K, M))
            for a, ia in enumerate(md.idx):
                v = nu[k][a]
                U[:, ia] = stdtr(v, Zk[:, ia] / np.sqrt(m130b.w_of_g(G[k][:, a], v))[:, None]) if np.isfinite(v) else ndtr(Zk[:, ia])
            q = 1 - np.exp(-mult[k] * dH[k][t][None, :])
            if phi > 0:
                for a, ia in enumerate(md.idx):
                    q[:, ia] = m130b.inflate(q[:, ia], t, tabs[k][a])
            ev |= U > 1 - q
        ev &= alive
        T[ev & (T > t)] = t
        alive &= ~ev
    L = np.zeros(T.shape)
    hit = T < H
    L[hit] = md.dl[T[hit]]
    return L, None


def main():
    log = m116.log
    c = m116.cells()
    md0 = m117.LUModel(c)
    c["lu_obs"] = m117.obs_level(c)
    md = m117.LUModel(c, lu=dict(scen=m117.SCEN_MAIN))
    sig = m117.lu_sigma(c)
    L = ["=" * 78, f"145 — 多区域组合加入土地利用转换（五区 × {m116.N_PER} 格点，同 117；气候 SSP3-7.0，土地利用 {m117.SCEN_MAIN}，"
                   f"自然扰动 t copula 逐年 φ = 0 + σ，土地利用 Gaussian 逐年）", "=" * 78, ""]
    Lm, Cf = losses3_t(md)
    log("main scenarios")
    U, d_tot, d_ul = m116.diversification(md, Lm, Cf)
    L += ["", "一、各大区内均匀造林与五区合并（加入土地利用）", m116.UHDR] + [m116.urow(nm, mt) for nm, mt in U.items()]
    L += [f"  五区合并的押金 / 各大区押金之和 = {d_tot:.3f}；只算非预期部分 = {d_ul:.3f}"]
    L += ["", f"二、最优组合（CVaR ≤ {m116.CAPF:.0%} × 中性目标）", m116.OHDR]
    opt = {}
    for ex, tag in ((False, "两措施"), (True, "六措施")):
        for k, r in enumerate(REG):
            opt[(tag, r)] = m116.optimum(md, Lm, md.idx[k], ex, 12)
            L.append(m116.orow(f"{tag}，只在{r}", opt[(tag, r)]))
        opt[(tag, "五区")] = m116.optimum(md, Lm, np.arange(md.M), ex, 4)
        L.append(m116.orow(f"{tag}，五区合并", opt[(tag, "五区")]))
        ok = [opt[(tag, r)] for r in REG]
        if all(o is not None for o in ok) and opt[(tag, "五区")] is not None:
            sc, sq = sum(o["cost"] for o in ok), sum(o["q90"] for o in ok)
            pool = np.quantile(sum(Lm[:, md.idx[k]] @ o["uf"] for k, o in enumerate(ok)), 0.90)
            L.append(f"  {tag}：合并成本 / 各区单独之和 = {opt[(tag, '五区')]['cost'] / sc:.3f}；押金 / 各区押金之和 = "
                     f"{opt[(tag, '五区')]['q90'] / sq:.3f}；各区单独最优只共用押金池 = {pool / sq:.3f}")
        log(f"optima {tag}")
    L += ["", "三、与 144 的比较与敏感性（五区合并）", m117.VHDR]
    rows = {}
    for nm, mdx in (("无土地利用（144 主口径）", md0), (f"主口径：{m117.SCEN_MAIN} 标定", md)):
        Lx, Cx = (Lm, Cf) if mdx is md else losses3_t(mdx)
        s, *rows[nm] = m117.vrow3(nm, mdx, Lx, Cx)
        L.append(s)
    del Lm
    var = [("κ = 0（共同倍增因子跨区独立）", None, dict(kappa=0)), ("κ = 1（跨区完全共享）", None, dict(kappa=1)),
           ("σ = 0（没有气候响应不确定性）", None, dict(sig_on=False)), ("φ = 0.9（逐年，阈值标定）", None, dict(phi=0.9)),
           ("未标定（原始 LUH2）", dict(lu=dict(scen=m117.SCEN_MAIN, cal=False)), {}),
           ("水平取格点观测", dict(lu=dict(scen=m117.SCEN_MAIN, level="obs")), {})]
    var += [(f"土地利用情景 {s}", dict(lu=dict(scen=s)), {}) for s in m117.SCENS if s != m117.SCEN_MAIN]
    var += [("与野火相关 ρ_x = 0.5", None, dict(rho_l=0.5)), ("情景间离散作共同倍增因子", None, dict(lu_sig=sig))]
    for nm, mkw, lkw in var:
        mdx = md if mkw is None else m117.LUModel(c, **mkw)
        Lx, Cx = losses3_t(mdx, **lkw)
        s, *rows[nm] = m117.vrow3(nm, mdx, Lx, Cx)
        L.append(s)
        log(nm)
    L += ["", "读法", "  · 同脚本 117；自然扰动的相关改为各区 t copula 逐年模拟（脚本 144），土地利用为 Gaussian 逐年（φ = 0）"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    U0 = rows["无土地利用（144 主口径）"][0]
    o2, o6 = opt[("两措施", "五区")], opt[("六措施", "五区")]
    keys = REG + ("五区",)
    np.savez(OUT, regions=np.array(REG), lat=c["lat"], lon=c["lon"], reg=c["reg"], p=md.p, pl=md.pl, p0=md0.p,
             uni_q90=np.array([U[r]["q90"] for r in keys]), uni_el=np.array([U[r]["EL_abs"] for r in keys]),
             uni_full=np.array([U[r]["EL_abs"] / U[r]["EL"] for r in keys]),
             uni0_q90=np.array([U0[r]["q90"] for r in keys]), uni0_el=np.array([U0[r]["EL_abs"] for r in keys]),
             reg2=o2["reg_units"] if o2 else np.nan, reg6=o6["reg_units"] if o6 else np.nan,
             reg2_0=rows["无土地利用（144 主口径）"][1]["reg_units"], div=np.array([d_tot, d_ul]), sig=sig, scen=m117.SCEN_MAIN)
    log("done")


if __name__ == "__main__":
    main()
