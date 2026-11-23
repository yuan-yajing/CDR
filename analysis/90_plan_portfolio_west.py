"""90 — 按方案定义的空间组合（美国太平洋三州，1/6°，核算期 2021–2120）。替代 88。

与方案对应
  措施（def:spatial-portfolio，多措施）：造林 A/R 与土壤碳，每个候选格点各可部署 0–1 单位
  逆转机制（def:latent-field，按机制分开）：野火、其他自然扰动（脚本 89 的拆分），各自的潜在场；
       跨机制相关 ρ_x 为结构参数（rem:cross-identifiability）：0（主）、0.49、1
  边际危险率：当前危险率（GFC × GFW 2001–2022，向州均值收缩）× 气候倍增因子，按十年分段（prop:pc-closure）
       火 = ISIMIP3b 倍增因子（脚本 86）；其他 = CMIP6 土壤水干旱频率（脚本 87；SSP3-7.0 取 SSP2-4.5 与 SSP5-8.5 的几何平均）
  相关：百年尺度 ρ_H = ρ_C(σ) + (1 − ρ_C)·g(ρ_a; φ)（rem:horizon-scale）；支撑尺度：数据格点 1/6° ≈ 项目尺度（CARB 中位 12 km），不做变换
  冷却损失（def:cooling-loss，暂存储，不用 88 的永久储存近似）：
       造林：储量 A(t) = 1 − e^{−t/τ_g}，τ_g = 28 年（基础论文）；扰动由显式危险率表示，不再叠加基础论文的 τ_d（待定 #7 的处理之一）
             b∞ = ∫₀^T Ψ(T − s) A′(s) ds；t 年逆转：Δ(t) = ∫_t^T Ψ(T − s) A′(s) ds + A(t) Ψ(T − t)
       土壤碳：一次性移除，指数再释放 τ = 25 年（基础论文），干旱为连续损耗：释放率 k(t) = (1/τ)[1 + θ(m_d(t) − 1)]，
             θ = 1（主）/ 0；b = Ψ(T) − ∫₀^T Ψ(T − s) k(s) A(s) ds，无逆转事件
  中性约束（eq:spatial-neutrality）：期望交付冷却 Σ u (b∞ − E[Δ]) ≥ B_E = 0.25 × 全部造林 b∞
  CVaR 约束：CVaR_0.95(L) ≤ 1.2 × 最小可达值；L = Σ u_f Δ(T)
  成本（Cost data 段）：基础论文的严格凸幂函数 C = c·r·(u/r)^γ/γ，r = 0.5（容量之半），γ = 1.6；
       单位成本取 IPCC AR6 第 12 章表 12.6 区间中点：造林 120、土壤碳 27.5 USD/tCO₂（敏感性：基础论文 30 与 45）
       幂函数由 OSQP 逐次二次近似求解
  押金：Φ* = (1 − c_b/c_u) 分位；c_u = 碳的社会成本 185 USD/t（Rennert et al. 2022），c_b = 碳信用价格 10–30 USD/t → c = 0.054–0.16
  不确定性传播（Uncertainty propagation 段）：φ ~ U(0, 0.9)、共同因子 ξ ~ N(0,1)，各抽 12 组重解
输出：out/summary_90.txt
"""
import importlib.util as ilu
import numpy as np
import osqp
from scipy import sparse
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m88 = _load("m88", "88_real_portfolio_west.py")
m66, m83 = m88.m66, m88.m83
SUMMARY = "out/summary_90.txt"
H, K, BETA = 100, 3000, 0.95
TAU_G, TAU_S, GAMMA, REF = 28.0, 25.0, 1.6, 0.5
COST_IPCC = {"forest": 120.0, "soil": 27.5}
COST_BASE = {"forest": 30.0, "soil": 45.0}
SCC = 185.0
C_LIST = (10 / SCC, 0.10, 30 / SCC)
rng = np.random.default_rng(90)
SIG_FIRE = {"ssp126": 0.16, "ssp370": 0.31}      # 脚本 86，北美林地，远期 log 标准差
SIG_OTHER = {"ssp126": 0.25, "ssp370": 0.44}     # 脚本 87，北美林地（SSP3-7.0 取 SSP2-4.5 与 SSP5-8.5 之间）
YM = 2021 + np.arange(H) + 0.5                   # 各年中点


def Psi(x):
    return float(m66.Psi(float(max(x, 0.0))))


def forest_cooling():
    """造林：b∞ 与 Δ(t)（t = 各年中点相对 2021 的年数）。"""
    Ap = lambda s: np.exp(-s / TAU_G) / TAU_G
    A = lambda s: 1 - np.exp(-s / TAU_G)
    binf = quad(lambda s: Psi(H - s) * Ap(s), 0, H, limit=200)[0]
    ts = np.arange(H) + 0.5
    dl = np.array([quad(lambda s: Psi(H - s) * Ap(s), t, H, limit=200)[0] + A(t) * Psi(H - t) for t in ts])
    return binf, dl


def soil_cooling(md, theta):
    """土壤碳（每格点）：一次性移除、指数再释放，释放率随干旱倍增因子 md(t)（(H, M)）。返回 b (M,)。"""
    k = (1 / TAU_S) * (1 + theta * (md - 1))
    k = np.maximum(k, 0)
    cum = np.cumsum(k, 0) - 0.5 * k                       # 年中点的累积释放率
    A = np.exp(-cum)
    w = np.array([Psi(H - (t + 0.5)) for t in range(H)])
    return Psi(H) - (w[:, None] * k * A).sum(0)


def mult_other(c, scen):
    """其他自然扰动的干旱倍增因子（近期、远期）。SSP3-7.0 取 SSP2-4.5 与 SSP5-8.5 的几何平均。"""
    if scen == "ssp126":
        return m88.multipliers(c, "drought", "ssp126")
    a, b = m88.multipliers(c, "drought", "ssp245"), m88.multipliers(c, "drought", "ssp585")
    return [np.sqrt(x * y) for x, y in zip(a, b)]


def cells_split():
    c = m88.cells()
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    T = z["fire"].shape[0]
    for key in ("fire", "other"):
        r = np.nan_to_num(z[key][:, i, j]).mean(0)
        sm = np.array([r[c["state"] == k].mean() for k in range(3)])
        c[f"r_{key}"] = (T * r + 5 * sm[c["state"]]) / (T + 5)
    # 2026-11-15 起试点危险率改用方案 §4.2 第一阶段的 Cox 模型（脚本 105，协变量 clim，全记录）；PILOT_HAZARD=shrunk 回到收缩频率
    # 2026-11-16：主口径为 Cox 加 LANDFIRE 历史林分替代火下限（脚本 106、105b_cox_floor.py）
    mode = __import__("os").environ.get("PILOT_HAZARD", "cox_floor")
    if mode != "shrunk":
        hz = np.load("out/wu/cox_hazard.npz")
        c["r_fire_shrunk"], c["r_other_shrunk"] = c["r_fire"], c["r_other"]
        c["r_fire"] = hz[{"cox": "Cox_clim_fire", "cox_floor": "Cox_floor_fire", "cox_halffloor": "Cox_halffloor_fire"}[mode]]
        c["r_other"] = hz["Cox_clim_other"]
    return c


def path(r, mn, mf):
    m = np.stack([np.interp(YM, [2011, 2035, 2085], [1.0, a, b]) for a, b in zip(mn, mf)], 1)
    h = np.minimum(r[None] * m, 0.99)
    Hc = np.cumsum(-np.log1p(-h), 0)
    return Hc, 1 - np.exp(-Hc[-1]), m


def rev_time(Z, Hc):
    LW = -np.log(norm.cdf(-Z))
    T = np.empty(Z.shape, int)
    for i in range(Z.shape[1]):
        T[:, i] = np.searchsorted(Hc[:, i], LW[:, i])
    return T


def losses(Cf, Co, rho_x, Hf, Ho, Gf, Go, dl):
    Zf = (m88.m66_chol(Cf) @ Gf).T
    Zo = rho_x * Zf + np.sqrt(max(1 - rho_x ** 2, 0)) * (m88.m66_chol(Co) @ Go).T
    T = np.minimum(rev_time(Zf, Hf), rev_time(Zo, Ho))
    L = np.zeros(T.shape)
    hit = T < H
    L[hit] = dl[T[hit]]
    return L


def solve(loss, bf, bs, cost, B_E, C_bar, both=True, iters=6):
    """min Σ c r (u/r)^γ/γ，中性、CVaR、盒约束；OSQP 逐次二次近似。both = False 时只用造林。"""
    K, M = loss.shape
    nm = 2 * M if both else M
    n = nm + 1 + K
    inv = 1 / ((1 - BETA) * K)
    bvec = np.r_[bf, bs] if both else bf
    cvec = np.r_[np.full(M, cost["forest"]), np.full(M, cost["soil"])] if both else np.full(M, cost["forest"])
    Lfull = sparse.hstack([sparse.csr_matrix(loss), sparse.csr_matrix((K, M))]) if both else sparse.csr_matrix(loss)
    rows = [sparse.hstack([sparse.csr_matrix(bvec[None]), sparse.csr_matrix((1, 1 + K))]),
            sparse.csr_matrix(np.r_[np.zeros(nm), 1.0, np.full(K, inv)][None]),
            sparse.hstack([-Lfull, sparse.csr_matrix(np.ones((K, 1))), sparse.identity(K)]),
            sparse.identity(n)]
    A = sparse.vstack(rows, format="csc")
    lo = np.r_[B_E, -np.inf, np.zeros(K), np.zeros(nm), -np.inf, np.zeros(K)]
    hi = np.r_[np.inf, C_bar, np.full(K, np.inf), np.ones(nm), np.inf, np.full(K, np.inf)]
    u = np.full(nm, 0.3)
    prob, x = None, None
    for it in range(iters):
        ue = np.maximum(u, 0.02)
        g1 = cvec * (ue / REF) ** (GAMMA - 1)
        g2 = cvec * (GAMMA - 1) / REF * (ue / REF) ** (GAMMA - 2)
        P = sparse.diags(np.r_[g2, 1e-9, np.full(K, 1e-9)], format="csc")
        q = np.r_[g1 - g2 * ue, 0.0, np.zeros(K)]
        if prob is None:
            prob = osqp.OSQP()
            prob.setup(P, q, A, lo, hi, eps_abs=1e-6, eps_rel=1e-6, max_iter=100000, polishing=True, verbose=False)
        else:
            prob.update(Px=sparse.triu(P).data, q=q)
            if x is not None:
                prob.warm_start(x=x)
        r = prob.solve()
        if r.x is None or not np.all(np.isfinite(r.x)):
            return dict(ok=False, status=r.info.status)
        x = r.x
        unew = np.clip(x[:nm], 0, 1)
        if np.max(np.abs(unew - u)) < 1e-3:
            u = unew
            break
        u = unew
    uf, us = u[:M], (u[M:] if both else np.zeros(M))
    cost_tot = float((cvec * REF * (np.maximum(u, 0) / REF) ** GAMMA / GAMMA).sum())
    return dict(ok=r.info.status in ("solved", "solved inaccurate"), status=r.info.status, uf=uf, us=us, cost=cost_tot)


def min_cvar(loss, bf, bs, B_E, both):
    K, M = loss.shape
    nm = 2 * M if both else M
    inv = 1 / ((1 - BETA) * K)
    bvec = np.r_[bf, bs] if both else bf
    Lfull = sparse.hstack([sparse.csr_matrix(loss), sparse.csr_matrix((K, M))]) if both else sparse.csr_matrix(loss)
    c = np.r_[np.zeros(nm), 1.0, np.full(K, inv)]
    A_ub = sparse.vstack([sparse.hstack([-sparse.csr_matrix(bvec[None]), sparse.csr_matrix((1, 1 + K))]),
                          sparse.hstack([Lfull, -sparse.csr_matrix(np.ones((K, 1))), -sparse.identity(K)])], format="csr")
    b_ub = np.r_[-B_E, np.zeros(K)]
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, 1)] * nm + [(None, None)] + [(0, None)] * K, method="highs")
    return r.fun if r.success else np.inf


def metrics(L, uf, us, binf, bs, p, C):
    La = L @ uf
    full = uf.sum() * binf + us @ bs
    D = full - La
    w = uf * p
    out = dict(EL=La.mean() / max(full, 1e-12), cv=La.std() / max(La.mean(), 1e-12),
               **{f"r{b}": D.mean() / np.quantile(D, 1 - b) for b in (0.5, 0.9, 0.95, 0.99)},
               **{f"phi{k}": np.quantile(La, 1 - cc) / max(La.mean(), 1e-12) for k, cc in enumerate(C_LIST)},
               meff=w.sum() ** 2 / max(w @ C @ w, 1e-12), fshare=uf.sum() * binf / max(full, 1e-12))
    return out


class Model:
    def __init__(self, scen="ssp370", theta=1.0):
        self.c = c = cells_split()
        self.M = c["M"]
        self.D = m88.gc_dist(c["lat"], c["lon"])
        self.binf, self.dl = forest_cooling()
        fn, ff = m88.multipliers(c, "fire", scen)
        on, of = mult_other(c, scen)
        self.Hf, self.pf, _ = path(c["r_fire"], fn, ff)
        self.Ho, self.po, md = path(c["r_other"], on, of)
        self.p = 1 - (1 - self.pf) * (1 - self.po)
        self.bs = soil_cooling(md, theta)
        self.scen, self.sig_f, self.sig_o = scen, SIG_FIRE[scen], SIG_OTHER[scen]
        self.Gf = rng.standard_normal((self.M, K))
        self.Go = rng.standard_normal((self.M, K))

    def corr(self, phi, use_sigma, tables):
        if phi is None:
            I = np.eye(self.M)
            return I, I
        Cf = m88.horizon_corr(self.D, self.pf, phi, self.sig_f if use_sigma else 0.0, tables)
        Co = m88.horizon_corr(self.D, np.clip(self.po, 0.03, None), phi, self.sig_o if use_sigma else 0.0, tables)
        return Cf, Co

    def loss(self, Cf, Co, rho_x=0.0):
        return losses(Cf, Co, rho_x, self.Hf, self.Ho, self.Gf, self.Go, self.dl)


_M96 = None


def optimise(md, L, cost, both):
    """方案 §4.3 的分解求解（脚本 96 的列生成；与 OSQP 直接解成本差 < 0.01%，快数百倍）。"""
    global _M96
    from scipy.cluster.vq import kmeans2
    if _M96 is None:
        _M96 = _load("m96", "96_decomposition.py")
    bf = md.binf - L.mean(0)
    B_E = 0.25 * md.M * md.binf
    cap = 1.2 * min_cvar(L, bf, md.bs, B_E, both=False)
    xy = np.c_[md.c["lat"], md.c["lon"] * np.cos(np.deg2rad(md.c["lat"]))]
    _, lab = kmeans2(xy, 12, minit="++", seed=96)
    M = md.M
    if both:
        Lmat, b = np.hstack([L, np.zeros_like(L)]), np.r_[bf, md.bs]
        cvec, labs = np.r_[np.full(M, cost["forest"]), np.full(M, cost["soil"])], np.r_[lab, lab]
    else:
        Lmat, b, cvec, labs = L, bf, np.full(M, cost["forest"]), lab
    dec = _M96.decompose(Lmat, b, cvec, B_E, cap, labs)
    if not dec["ok"] or dec["slack"] > 1e-6:
        return dict(ok=False, status=dec.get("msg", f"CVaR 松弛 {dec.get('slack', np.nan):.2e}")), cap
    u = dec["u"]
    return dict(ok=True, status="solved", uf=u[:M], us=(u[M:] if both else np.zeros(M)), cost=dec["cost"]), cap


def row(nm, mt, extra=""):
    return (f"  {nm:30s} {mt['EL']:7.3f} {mt['cv']:6.3f} {mt['meff']:6.1f} │ {mt['r0.5']:5.2f} {mt['r0.9']:5.2f} {mt['r0.95']:5.2f} {mt['r0.99']:5.2f} │ "
            + " ".join(f"{mt[f'phi{k}']:5.2f}" for k in range(len(C_LIST))) + f" │ {mt['fshare']:6.0%} {extra}")


HDR = (f"  {'情形':30s} {'E[L]/全额':>7s} {'CV':>6s} {'M_eff':>6s} │ {'α比.50':>5s} {'.90':>5s} {'.95':>5s} {'.99':>5s} │ "
       + " ".join(f"{'c=' + format(cc, '.3f'):>5s}" for cc in C_LIST) + f" │ {'造林占冷却':>6s}")


def main():
    import sys
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}
    print("换算表完成", flush=True)
    md = Model("ssp370", 1.0)
    M = md.M
    L = ["=" * 78, "90 — 按方案定义的空间组合：美国太平洋三州林地（1/6°，2021–2120，SSP3-7.0 主情景）", "=" * 78,
         f"候选格点 {M}；造林无逆转冷却 b∞ = {md.binf:.2f}（永久储存 Ψ(100) = {Psi(H):.2f}）；"
         f"土壤碳冷却中位 {np.median(md.bs):.2f}（θ = 1）",
         f"当前年危险率中位：火 {np.median(md.c['r_fire']) * 100:.2f}%，其他 {np.median(md.c['r_other']) * 100:.3f}%；"
         f"百年逆转概率中位：火 {np.median(md.pf):.2f}，其他 {np.median(md.po):.3f}，合计 {np.median(md.p):.2f}",
         f"押金 c = c_b/c_u：{', '.join(f'{x:.3f}' for x in C_LIST)}（碳信用 10 / 18.5 / 30 USD 对碳的社会成本 {SCC:.0f} USD）", ""]
    uni = np.ones(M)
    L += ["一　均匀造林（每格点 1 单位，不用土壤碳）：H1、H4、H5", HDR]
    res = {}
    for nm, phi, us_ in (("独立", None, False), ("φ=0", 0.0, False), ("φ=0 + σ", 0.0, True), ("φ=0.9 + σ", 0.9, True),
                         ("φ=1（年度当百年）", 1.0, False), ("φ=1 + σ", 1.0, True)):
        Cf, Co = md.corr(phi, us_, tables)
        Ls = md.loss(Cf, Co)
        mt = metrics(Ls, uni, np.zeros(M), md.binf, md.bs, md.p, Cf)
        res[nm] = (Cf, Co, Ls, mt)
        L.append(row(nm, mt, f"平均ρ_H(火) {Cf[~np.eye(M, dtype=bool)].mean():.3f}"))
        print(L[-1], flush=True)
    cv0 = res["独立"][3]["cv"]
    L += ["  H1：总损失标准差 / 独立假设 = " + "，".join(f"{k} ×{v[3]['cv'] / cv0:.1f}" for k, v in res.items()), ""]

    import time
    L += ["二　最优部署（成本 IPCC 中点、γ = 1.6；CVaR_0.95 ≤ 1.2 × 造林单独的最小可达值）", HDR + " 状态 / 成本 / 造林格点占比（CA/OR/WA）"]
    opt = {}
    for nm, both in (("φ=0 + σ", True), ("φ=0.9 + σ", True), ("φ=0.9 + σ", False), ("φ=1（年度当百年）", False)):
        Cf, Co, Ls, _ = res[nm]
        t0 = time.time()
        r, cap = optimise(md, Ls, COST_IPCC, both)
        if not r["ok"]:
            L.append(f"  {nm + ('，两措施' if both else '，只造林'):30s} 求解失败：{r['status']}")
            continue
        mt = metrics(Ls, r["uf"], r["us"], md.binf, md.bs, md.p, Cf)
        st = [r["uf"][md.c["state"] == k].sum() / max(r["uf"].sum(), 1e-9) for k in range(3)]
        opt[(nm, both)] = r
        L.append(row(nm + ("，两措施" if both else "，只造林"), mt, f"{r['status']} / {r['cost']:.0f} / " + "/".join(f"{x:.0%}" for x in st)))
        print(L[-1], f"（{(time.time() - t0) / 60:.1f} 分钟）", flush=True)
    L.append(f"  （格点数占比 CA/OR/WA = " + "/".join(f"{np.mean(md.c['state'] == k):.0%}" for k in range(3)) + "）")
    L.append("")

    # 三　敏感性
    Cf, Co, Ls9, mt9 = res["φ=0.9 + σ"]
    L += ["三　敏感性（相对 φ=0.9 + σ、均匀造林）", HDR, row("基准", mt9)]
    for rx in (0.49, 1.0):
        Lx = md.loss(Cf, Co, rho_x=rx)
        L.append(row(f"跨机制相关 ρ_x = {rx}", metrics(Lx, uni, np.zeros(M), md.binf, md.bs, md.p, Cf)))
    m1 = Model("ssp126", 1.0)
    C1f, C1o = m1.corr(0.9, True, tables)
    L.append(row("SSP1-2.6", metrics(m1.loss(C1f, C1o), uni, np.zeros(M), m1.binf, m1.bs, m1.p, C1f)))
    for nm, cost, theta in (("土壤碳无干旱损耗 θ = 0，两措施最优", COST_IPCC, 0.0), ("基础论文成本，两措施最优", COST_BASE, 1.0)):
        bs_save = md.bs
        if theta != 1.0:
            fn, ff = mult_other(md.c, "ssp370")
            _, _, mdd = path(md.c["r_other"], fn, ff)
            md.bs = soil_cooling(mdd, theta)
        r, cap = optimise(md, Ls9, cost, True)
        if r["ok"]:
            L.append(row(nm, metrics(Ls9, r["uf"], r["us"], md.binf, md.bs, md.p, Cf), f"{r['status']} / 成本 {r['cost']:.0f}"))
        md.bs = bs_save
        print(L[-1], flush=True)
    L.append("")

    # 四　H2 覆盖范围
    L += ["四　H2：覆盖范围（20 个随机中心，半径 D 内均匀造林，各中心的中位）",
          f"  {'D km':>6s} {'格点':>5s} │ {'φ=0+σ: M_eff':>12s} {'α比.95':>7s} {'Φ*/E[L]':>8s} │ {'φ=0.9+σ: M_eff':>14s} {'α比.95':>7s} {'Φ*/E[L]':>8s}"]
    cen = rng.choice(M, 20, replace=False)
    for Dk in (50, 100, 250, 500, 1000):
        out = []
        for nm in ("φ=0 + σ", "φ=0.9 + σ"):
            Cf_, _, Ls_, _ = res[nm]
            rows_ = []
            for i0 in cen:
                u = (md.D[i0] <= Dk).astype(float)
                if u.sum() < 5:
                    continue
                mt = metrics(Ls_, u, np.zeros(M), md.binf, md.bs, md.p, Cf_)
                rows_.append((u.sum(), mt["meff"], mt["r0.95"], mt["phi1"]))
            out.append(np.median(np.array(rows_), 0))
        L.append(f"  {Dk:6d} {out[0][0]:5.0f} │ {out[0][1]:12.1f} {out[0][2]:7.2f} {out[0][3]:8.2f} │ {out[1][1]:14.1f} {out[1][2]:7.2f} {out[1][3]:8.2f}")
    L.append("")


    # 五　不确定性传播：抽参数、重解
    n_draw = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    base_ann = dict(m88.ANNUAL)
    draws = []
    for d in range(n_draw):
        phi = float(rng.choice([0.0, 0.5, 0.8, 0.9]))
        f1, f2 = np.exp(0.2 * rng.standard_normal(2))
        a1n = min(base_ann["a1"] * f1, 0.95)
        a2n = max(min(base_ann["a2"] * f2, 0.98 - a1n), 0.0)
        m88.ANNUAL = dict(a1=a1n, l1=base_ann["l1"], a2=a2n, l2=base_ann["l2"])
        Cf_, Co_ = md.corr(phi, True, tables)
        Ls_ = md.loss(Cf_, Co_)
        r, cap = optimise(md, Ls_, COST_IPCC, True)
        if r["ok"]:
            mt = metrics(Ls_, r["uf"], r["us"], md.binf, md.bs, md.p, Cf_)
            draws.append((phi, m88.ANNUAL["a1"], m88.ANNUAL["a2"], mt["r0.95"], mt["phi1"], mt["fshare"], r["cost"], mt["meff"]))
            print(f"  抽样 {d + 1}/{n_draw}: φ {phi} a1 {m88.ANNUAL['a1']:.2f} a2 {m88.ANNUAL['a2']:.2f} → α比 {mt['r0.95']:.2f} Φ* {mt['phi1']:.2f} 造林 {mt['fshare']:.0%}", flush=True)
    m88.ANNUAL = base_ann
    a = np.array(draws)
    if len(a):
        q = lambda k: np.percentile(a[:, k], [10, 50, 90])
        L += [f"五　不确定性传播：{len(a)} 组参数（φ ∈ {{0, 0.5, 0.8, 0.9}} 等概率；年度相关的 a1、a2 各乘 exp(0.2·N(0,1))），每组重解两措施最优",
              f"  最优部署的 α比 β=0.95：中位 {q(3)[1]:.2f}，10–90% [{q(3)[0]:.2f}, {q(3)[2]:.2f}]",
              f"  押金 Φ*/E[L]（c = 0.10）：中位 {q(4)[1]:.2f}，10–90% [{q(4)[0]:.2f}, {q(4)[2]:.2f}]",
              f"  造林占交付冷却：中位 {q(5)[1]:.0%}，10–90% [{q(5)[0]:.0%}, {q(5)[2]:.0%}]；成本 中位 {q(6)[1]:.0f}，10–90% [{q(6)[0]:.0f}, {q(6)[2]:.0f}]",
              f"  M_eff：中位 {q(7)[1]:.1f}，10–90% [{q(7)[0]:.1f}, {q(7)[2]:.1f}]", ""]
    L += ["读法",
          "  · α比 = 交付冷却均值 / (1−β) 分位（α^risk/α）；Φ*/E[L] = 报童押金 / 期望损失，c = c_b/c_u",
          "  · 冷却损失按方案定义 6（暂存储、逐步吸收），无逆转冷却 b∞ 小于永久储存的 Ψ(100)，逆转越早损失越大",
          "  · 中性约束用期望交付冷却；土壤碳没有逆转事件，只有干旱造成的连续损耗，所以它不进 CVaR",
          "  · 成本没有空间差异（无分格点成本数据），选址只由风险决定；两措施的比例由单位成本与凸性决定",
          "  · 支撑尺度：危险率与相关都在 1/6° 上估计，约等于项目尺度，故未做 change-of-support 变换"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
