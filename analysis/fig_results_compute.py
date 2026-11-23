"""结果图所需的试点计算（脚本 90 的模型：太平洋三州，1/6°，SSP3-7.0，φ = 0.9 + σ 为主），存 out/wu/fig_results.npz。

1 最优部署：与脚本 90 第二节同设定、同抽样（换算表按 90 的顺序生成，Model 的情景与 90 相同），两措施 / 只造林
2 边际押金贡献（推论 spatial-buffer，式 marginal-buffer，高斯近似）：∂Φ*/∂u_m = μ_m + z_{1−c}·Cov(L_m, L)/σ_L，c = 0.10
  均匀造林与最优部署；冷却单位（/ b∞）与碳单位（/ A(T)，与协议同口径）；对照：分位附近情景的 Euler 分配（不用高斯近似）
  另抽 K2 = 12000 个情景，与优化用的情景独立
3 风险溢价期限结构：均匀造林，核算期 T = 20 / 30 / 50 / 75 / 100 年；每个 T 的逆转概率、T 年的换算表（AR(1) 的 T 年最大值）、
  Ψ(T − t) 与 Δ(t) 都按 T 重算；β 网格 0.50–0.995；另给 T = 100 时各相关设定的曲线
4 损失分布：均匀造林，各相关设定的总损失（碳单位、冷却单位），供分布图与协议押金对照
5 H3 逐格点比值（脚本 97 的 h3），与常数危险率下的连续曲线
6 协议押金（脚本 93 的 ACR、Verra 逐格点）与 CARB 项目格点
"""
import time
import importlib.util as ilu
import numpy as np
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88, m83 = m90.m88, m90.m83
H = m90.H
OUT = "out/wu/fig_results.npz"
C_BUF = 0.10
K2 = 12000
BETAS = np.r_[np.arange(0.50, 0.95, 0.025), np.arange(0.95, 0.996, 0.005)]
T_LIST = (20, 30, 50, 75, 100)
A = lambda t: 1 - np.exp(-t / m90.TAU_G)
t0 = time.time()


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


def sample(md, chf, cho, Hf, Ho, dl, Gf, Go, T):
    """返回冷却损失、碳损失（每单位，float32）与逆转标记。chf、cho：相关矩阵的平方根（None = 独立）。"""
    Zf = Gf.T if chf is None else (chf @ Gf).T
    Zo = Go.T if cho is None else (cho @ Go).T
    Tm = np.minimum(m90.rev_time(Zf, Hf[:T]), m90.rev_time(Zo, Ho[:T]))
    hit = Tm < T
    Tc = np.minimum(Tm, T - 1)
    Lc = np.where(hit, dl[Tc], 0.0).astype(np.float32)
    Lk = np.where(hit, A(Tc + 0.5), 0.0).astype(np.float32)
    return Lc, Lk


def marginal(L, u, c=C_BUF):
    """式 marginal-buffer（高斯近似）与分位附近的 Euler 分配；每单位部署的贡献。"""
    La = L.astype(np.float64) @ u
    mu = L.mean(0, dtype=np.float64)
    d = La - La.mean()
    cov = (L.T.astype(np.float64) @ d) / len(La)
    sd = La.std()
    gauss = mu + norm.ppf(1 - c) * cov / sd
    q = np.quantile(La, [1 - c - 0.02, 1 - c + 0.02])
    s = (La >= q[0]) & (La <= q[1])
    eul = L[s].mean(0, dtype=np.float64)
    return gauss, eul, mu, dict(phi_gauss=La.mean() + norm.ppf(1 - c) * sd, phi_emp=np.quantile(La, 1 - c),
                                sum_gauss=float(gauss @ u), sum_euler=float(eul @ u))


def ratio_curve(D):
    return np.array([D.mean() / np.quantile(D, 1 - b) for b in BETAS])


def main():
    R = {}
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}   # 与脚本 90 同顺序（同一随机流）
    log("换算表完成")
    md = m90.Model("ssp370", 1.0)
    M, c = md.M, md.c
    R.update(lat=c["lat"], lon=c["lon"], state=c["state"], r_fire=c["r_fire"], r_other=c["r_other"],
             pf=md.pf, po=md.po, p=md.p, bs=md.bs, binf=md.binf, dl=md.dl)

    # 1 最优部署（与 90 第二节相同的情景）
    Cf, Co = md.corr(0.9, True, tables)
    Ls = md.loss(Cf, Co)
    for tag, both in (("both", True), ("aff", False)):
        r, cap = m90.optimise(md, Ls, m90.COST_IPCC, both)
        assert r["ok"], r["status"]
        R[f"uf_{tag}"], R[f"us_{tag}"] = r["uf"], r["us"]
        log(f"最优部署 {tag}：成本 {r['cost']:.0f}（90 的两措施 30529、只造林 41347）")

    # 2、4 大样本：各相关设定的损失
    rng = np.random.default_rng(2026)
    Gf, Go = rng.standard_normal((M, K2)), rng.standard_normal((M, K2))
    uni = np.ones(M)
    sets = {"ind": (None, False), "phi0s": (0.0, True), "phi09s": (0.9, True), "phi1": (1.0, False), "phi1s": (1.0, True)}
    for k, (phi, us_) in sets.items():
        if phi is None:
            chf = cho = None
        else:
            Cf_, Co_ = md.corr(phi, us_, tables)
            chf, cho = m88.m66_chol(Cf_), m88.m66_chol(Co_)
            if k == "phi09s":
                R["meanrho_fire"] = Cf_[~np.eye(M, dtype=bool)].mean()
        Lc, Lk = sample(md, chf, cho, md.Hf, md.Ho, md.dl, Gf, Go, H)
        R[f"Lc_{k}"] = (Lc.astype(np.float64) @ uni).astype(np.float32)
        R[f"Lk_{k}"] = (Lk.astype(np.float64) @ uni).astype(np.float32)
        R[f"ratio100_{k}"] = ratio_curve(M * md.binf - R[f"Lc_{k}"].astype(np.float64))
        if k in ("phi09s", "ind"):
            for unit, L, full in (("c", Lc, md.binf), ("k", Lk, A(H))):
                g, e, mu, chk = marginal(L, uni)
                R[f"mb_{k}_{unit}"], R[f"eul_{k}_{unit}"], R[f"mu_{k}_{unit}"] = g / full, e / full, mu / full
                log(f"边际押金 {k}/{unit}：Σ高斯 {chk['sum_gauss']:.1f} = μ+zσ {chk['phi_gauss']:.1f}；经验分位 {chk['phi_emp']:.1f}；Σ Euler {chk['sum_euler']:.1f}")
            if k == "phi09s":
                g, e, mu, chk = marginal(Lc, R["uf_both"])
                R["mb_opt_c"], R["eul_opt_c"] = g / md.binf, e / md.binf
                log(f"边际押金（最优部署）：Σ高斯 {chk['sum_gauss']:.1f}，经验分位 {chk['phi_emp']:.1f}")
        del Lc, Lk
        log(f"损失分布 {k} 完成")

    # 3 期限结构
    m97 = _load("m97", "97_h3_h3b_h6.py")
    H0 = m83.H
    for T in T_LIST:
        m83.H = T
        tab = {0.9: tables[0.9] if T == H0 else m88.transfer_table(0.9)}
        m83.H = H0
        pfT, poT = 1 - np.exp(-md.Hf[T - 1]), 1 - np.exp(-md.Ho[T - 1])
        binfT, dlT = (md.binf, md.dl) if T == H else m97.horizon_cooling(T)
        Cf_ = m88.horizon_corr(md.D, pfT, 0.9, md.sig_f, tab)
        Co_ = m88.horizon_corr(md.D, np.clip(poT, 0.03, None), 0.9, md.sig_o, tab)
        for k, (chf, cho) in (("ind", (None, None)), ("phi09s", (m88.m66_chol(Cf_), m88.m66_chol(Co_)))):
            Lc, _ = sample(md, chf, cho, md.Hf, md.Ho, dlT, Gf[:, :10000], Go[:, :10000], T)
            R[f"ratioT{T}_{k}"] = ratio_curve(M * binfT - Lc.astype(np.float64) @ uni)
        R[f"pT{T}"] = np.median(1 - (1 - pfT) * (1 - poT))
        log(f"期限结构 T = {T}：中位逆转概率 {R[f'pT{T}']:.3f}；α比 β=0.95 独立 {R[f'ratioT{T}_ind'][BETAS.searchsorted(0.95)]:.3f} / "
            f"相关 {R[f'ratioT{T}_phi09s'][BETAS.searchsorted(0.95)]:.3f}")

    # 5 H3
    h = m97.h3(md)
    R.update(h3_perm=h["perm"], h3_aff=h["aff"], h3_mt=h["mt"], h3_p=h["p"])
    ts = np.arange(H) + 0.5
    perm = np.array([m90.Psi(H - t) for t in ts]) / m90.Psi(H)
    dln = md.dl / md.binf
    taus = np.geomspace(2, 2000, 80)
    cp, ca = [], []
    for tau in taus:
        f = np.exp(-(ts - 0.5) / tau) - np.exp(-(ts + 0.5) / tau)
        cp.append((f * perm).sum() / f.sum())
        ca.append((f * dln).sum() / ((f * A(ts)).sum() / A(H)))
    R.update(h3_tau=taus, h3_const_perm=np.array(cp), h3_const_aff=np.array(ca))
    log("H3 完成")

    # 6 协议押金
    m93 = _load("m93", "93_protocol_vs_framework.py")
    frac = m93.whp_fractions(c)
    nid = np.load("out/wu/pacific_nidrm2012_pct.npy")
    R["acr_lo"] = np.array([m93.acr_cell(frac[i], 0.0, nid[i]) for i in range(M)])
    R["acr_hi"] = np.array([m93.acr_cell(frac[i], 1.0, nid[i]) for i in range(M)])
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    ii = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    jj = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    fire, other = np.nan_to_num(z["fire"][:, ii, jj]), np.nan_to_num(z["other"][:, ii, jj])
    ver = [m93.verra_cell(fire[:, i], other[:, i]) for i in range(M)]
    R["verra"] = np.array([np.nan if v == m93.m64.FAIL else float(v) for v in ver])
    cc, npj = m93.carb_cells(c)
    R["carb_cells"], R["carb_nproj"] = cc, npj
    R["betas"], R["T_list"], R["Afull"] = BETAS, np.array(T_LIST), A(H)
    np.savez_compressed(OUT, **R)
    log(f"saved {OUT}")


if __name__ == "__main__":
    main()
