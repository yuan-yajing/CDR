"""107 — 方案 §5.3「Portfolio rebalancing」：已有部署固定、危险率更新后，第二批部署的规则（太平洋三州试点，SSP3-7.0，φ = 0.9 + σ）。

两批部署
  第一批（2021 年设计）：危险率 = 2001–2014 年记录拟合的 Cox + LANDFIRE 下限（当时可得的信息），中性目标 B1 = 全部造林 b∞ 的 12.5%，
                       两措施最优 u0（CVaR 上限 = 1.2 × 该目标下只造林的最小可达值）
  更新：危险率换为 2001–2022 年记录（试点现用），同一组情景（共同随机数）；评估 u0 在更新后的期望交付与 CVaR
  第二批：总目标 B2 = 25%（再部署一半），总组合的 CVaR 上限 = 1.2 × 更新危险率下总目标的最小可达值
    (a) 再平衡规则：u0 固定，最小化增量成本 C(u0 + Δ) − C(u0)，中性与 CVaR 约束作用于 u0 + Δ（已有组合的损失进入每个情景）
        定价步的闭式解：u0 + Δ = r[(π b − Σ_k μ_k ℓ_k)/c]^{1/(γ−1)}，μ_k 集中在已有组合损失大的情景上，所以与已有组合同时损失的格点被加价
    (b) 逐批评估：第二批当作独立组合，CVaR 约束只看 Δ 自己的损失（上限按其目标同样设定），再看总组合的 CVaR
    (c) 推倒重来：不计 u0，按更新危险率与总目标重新优化（成本下限，但第一批已沉没）
输出：out/summary_107.txt
"""
import importlib.util as ilu
import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.cluster.vq import kmeans2


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
SUMMARY = "out/summary_107.txt"
BIGM = 1e6
import sys
CAPF = float(sys.argv[1]) if len(sys.argv) > 1 else 1.2
SUMMARY = f"out/summary_107_cap{CAPF:g}.txt"
F1, F2 = 0.125, 0.25


def f_cost(u, cvec):
    return float((cvec * m90.REF * (np.maximum(u, 0) / m90.REF) ** m90.GAMMA / m90.GAMMA).sum())


def decompose_inc(Lmat, b, cvec, need, C_bar, labels, u0, offset=True, max_iter=500, tol=1e-6):
    """u0 固定，求 Δ ∈ [0, 1 − u0]：min C(u0+Δ) − C(u0)，s.t. b·Δ ≥ need，CVaR(L0 + LΔ) ≤ C̄（offset=False 时 L0 = 0）。"""
    K, n = Lmat.shape
    inv = 1 / ((1 - m90.BETA) * K)
    L0 = Lmat @ u0 if offset else np.zeros(K)
    cap = 1 - u0
    ncl = labels.max() + 1
    base = f_cost(u0, cvec)
    inc = lambda d: f_cost(u0 + d, cvec) - base
    cols = [(c, np.zeros(n)) for c in range(ncl)] + [(c, np.where(labels == c, cap, 0.0)) for c in range(ncl)]
    for it in range(max_iter):
        J = len(cols)
        U = np.stack([u for _, u in cols], 1)
        cost = np.array([inc(u) for _, u in cols])
        nv = J + 1 + K + 1
        cobj = np.r_[cost, 0.0, np.zeros(K), BIGM]
        A_neu = np.r_[-(b @ U), 0.0, np.zeros(K), 0.0][None]
        A_cv = np.r_[np.zeros(J), 1.0, np.full(K, inv), -1.0][None]
        A_sc = sparse.hstack([sparse.csr_matrix(Lmat @ U), -sparse.csr_matrix(np.ones((K, 1))), -sparse.identity(K), sparse.csr_matrix((K, 1))])
        A_ub = sparse.vstack([sparse.csr_matrix(A_neu), sparse.csr_matrix(A_cv), A_sc], format="csr")
        b_ub = np.r_[-need, C_bar, -L0]
        A_eq = np.zeros((ncl, nv))
        for jj, (c, _) in enumerate(cols):
            A_eq[c, jj] = 1.0
        bnds = [(0, None)] * J + [(None, None)] + [(0, None)] * K + [(0, None)]
        r = linprog(cobj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(ncl), bounds=bnds, method="highs")
        if not r.success:
            return dict(ok=False, msg=r.message)
        y = -r.ineqlin.marginals
        pi, mu = y[0], y[2:]
        eta = r.eqlin.marginals
        g = np.maximum(pi * b - Lmat.T @ mu, 0)
        tot = m90.REF * (g / cvec) ** (1 / (m90.GAMMA - 1))
        d_new = np.clip(tot - u0, 0, cap)
        added = 0
        for c in range(ncl):
            dc = np.where(labels == c, d_new, 0.0)
            red = inc(dc) - pi * (b @ dc) + mu @ (Lmat @ dc) - eta[c]
            if red < -tol * max(1.0, abs(r.fun)):
                cols.append((c, dc))
                added += 1
        if added == 0:
            break
    d = U @ r.x[:J]
    return dict(ok=r.x[-1] < 1e-6, d=d, cost=inc(d), slack=r.x[-1], iters=it + 1, mu=mu, pi=pi)


def cvar(x):
    s = np.sort(x)
    return s[int(m90.BETA * len(s)):].mean()


def main():
    m105 = _load("m105", "105_cox_pilot.py")
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}
    md = m90.Model("ssp370", 1.0)                                  # 更新后的危险率（试点现用）
    c, M, st = md.c, md.M, md.c["state"]
    lf = np.load("out/wu/landfire_hazard.npy")
    lf = np.where(np.isfinite(lf), lf, np.nanmedian(lf))
    fn, ff = m88.multipliers(c, "fire", "ssp370")
    on, of = m90.mult_other(c, "ssp370")
    haz = {"design": (np.maximum(m105.rate("fire", 2014, "clim"), lf), m105.rate("other", 2014, "clim")),
           "update": (c["r_fire"].copy(), c["r_other"].copy())}
    xy = np.c_[c["lat"], c["lon"] * np.cos(np.deg2rad(c["lat"]))]
    _, lab = kmeans2(xy, 12, minit="++", seed=96)
    labs = np.r_[lab, lab]
    cvec = np.r_[np.full(M, m90.COST_IPCC["forest"]), np.full(M, m90.COST_IPCC["soil"])]
    S = {}
    for k, (rf, ro) in haz.items():
        c["r_fire"], c["r_other"] = rf, ro
        md.Hf, md.pf, _ = m90.path(rf, fn, ff)
        md.Ho, md.po, _ = m90.path(ro, on, of)
        md.p = 1 - (1 - md.pf) * (1 - md.po)
        Cf, Co = md.corr(0.9, True, tables)
        L = md.loss(Cf, Co)
        S[k] = dict(L=np.hstack([L, np.zeros_like(L)]), b=np.r_[md.binf - L.mean(0), md.bs], p=md.p.copy(), Lf=L)
    full = M * md.binf
    def mincvar(k, frac):
        return m90.min_cvar(S[k]["Lf"], md.binf - S[k]["Lf"].mean(0), md.bs, frac * full, both=False)
    zero = np.zeros(2 * M)
    # 第一批
    cap1 = CAPF * mincvar("design", F1)
    r1 = decompose_inc(S["design"]["L"], S["design"]["b"], cvec, F1 * full, cap1, labs, zero)
    u0 = r1["d"]
    U = S["update"]
    cap2 = CAPF * mincvar("update", F2)
    deliv0 = U["b"] @ u0
    L = ["=" * 78, f"107 — 再平衡：已有部署固定、危险率更新后的第二批部署（太平洋三州，SSP3-7.0，φ = 0.9 + σ；CVaR 上限 = {CAPF:g} × 最小可达值）", "=" * 78,
         f"危险率更新：百年逆转概率中位 {np.median(S['design']['p']):.2f} → {np.median(U['p']):.2f}（加州 {np.median(S['design']['p'][st == 0]):.2f} → {np.median(U['p'][st == 0]):.2f}）",
         f"第一批（按 2001–2014 记录设计，目标 {F1:.1%}）：成本 {r1['cost']:.0f}，造林加州份额 {u0[:M][st == 0].sum() / u0[:M].sum():.0%}，"
         f"造林占冷却（设计危险率下）{(u0[:M] @ S['design']['b'][:M]) / (u0 @ S['design']['b']):.0%}",
         f"  在更新危险率下：期望交付 / 目标 {deliv0 / (F1 * full):.3f}；CVaR {cvar(U['L'] @ u0):.0f}，设计时的 CVaR {cvar(S['design']['L'] @ u0):.0f}（上限 {cap1:.0f}）", ""]
    res = {}
    ra = decompose_inc(U["L"], U["b"], cvec, F2 * full - deliv0, cap2, labs, u0, offset=True)
    res["(a) 再平衡规则：已有组合进入风险约束"] = ra
    capb = CAPF * mincvar("update", F2 - deliv0 / full)
    rb = decompose_inc(U["L"], U["b"], cvec, F2 * full - deliv0, capb, labs, u0, offset=False)
    res["(b) 逐批评估：第二批单独满足风险约束"] = rb
    rc = decompose_inc(U["L"], U["b"], cvec, F2 * full, cap2, labs, zero)
    L += [f"第二批：总目标 {F2:.0%}；总组合 CVaR 上限 {cap2:.0f}（(b) 的第二批单独上限 {capb:.0f}）",
          f"  {'做法':30s} │ {'新增成本':>8s} {'第二批加州份额':>12s} {'土壤碳占新增冷却':>14s} │ {'总 CVaR / 上限':>12s} {'总 E[L]/全额':>10s} │ "
          f"{'新增与已有尾部损失的相关':>18s}"]
    tail = (U["L"][:, :M] @ u0[:M])
    top = tail >= np.quantile(tail, m90.BETA)
    exp_tail = U["L"][top][:, :M].mean(0) - U["L"][:, :M].mean(0)          # 各格点在已有组合最坏 5% 情景中的超额损失
    for nm, rr in res.items():
        if not rr.get("ok", False) and "d" not in rr:
            L.append(f"  {nm:30s} 求解失败 {rr.get('msg', '')}")
            continue
        d = rr["d"]
        tot = u0 + d
        Lt = U["L"] @ tot
        new_cool = d @ U["b"]
        L.append(f"  {nm:30s} │ {rr['cost']:8.0f} {d[:M][st == 0].sum() / max(d[:M].sum(), 1e-9):12.0%} {(d[M:] @ U['b'][M:]) / new_cool:14.0%} │ "
                 f"{cvar(Lt) / cap2:12.2f} {Lt.mean() / (tot @ np.r_[np.full(M, md.binf), md.bs]):10.3f} │ "
                 f"{np.corrcoef(d[:M], exp_tail)[0, 1]:18.2f}")
    d = rc["d"]
    L.append(f"  {'(c) 推倒重来（不计已沉没的第一批）':30s} │ {rc['cost'] - r1['cost']:8.0f} {'—':>12s} {'—':>14s} │ {cvar(U['L'] @ d) / cap2:12.2f} "
             f"{(U['L'] @ d).mean() / (d @ np.r_[np.full(M, md.binf), md.bs]):10.3f} │ {'—':>18s}")
    L.append(f"    （(c) 的「新增成本」= 总成本 {rc['cost']:.0f} 减第一批成本；与第一批部署的相关 {np.corrcoef(d[:M], u0[:M])[0, 1]:.2f}）")
    L += ["", "读法",
          "  · 再平衡规则的定价步给每个格点的边际价值 π b(s) − Σ_k μ_k ℓ_k(s)：μ_k 是 CVaR 约束在情景 k 上的对偶价格，只在总组合损失最大的情景上为正，",
          "    所以已有组合越集中的地区，新增部署被加价越多；(b) 只看第二批自己的尾部，看不到这一点",
          "  · 「新增与已有尾部损失的相关」< 0 表示新增部署避开已有组合最坏情景中损失大的格点",
          "  · 第一批已沉没，(c) 只是成本下限：它要求放弃或迁移已有部署"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
