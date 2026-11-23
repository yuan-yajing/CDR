"""96 — 方案 §4.3 Decomposition：按空间聚类分解求解 CVaR 组合问题（Benders 的对偶形式，Dantzig–Wolfe 列生成）。

问题（与脚本 90 相同）：min Σ c r (u/r)^γ/γ  s.t.  Σ u·b ≥ B_E，CVaR_β(L u) ≤ C̄，0 ≤ u ≤ 1
主问题（线性规划，HiGHS）：每个聚类从已有的部署方案（列）u_c^j 中取凸组合 λ_c^j；
    成本 Σ λ f(u^j)，中性 Σ λ (b·u^j) ≥ B_E，CVaR 用 Rockafellar–Uryasev 形式（t、z_k 共 K + 1 个变量），Σ_j λ_c^j = 1
子问题（定价）：给定主问题对偶价格 π（中性）、μ_k（各情景）、η_c（凸性），在聚类 c 内求
    min f(u) − π b·u + Σ_k μ_k ℓ_k·u − η_c，对格点可分，闭式解 u_i = r [(π b_i − Σ_k μ_k ℓ_ki)/c_i]^{1/(γ−1)}，截到 [0, 1]
    约化成本 < 0 的方案加入主问题，直到没有可加入的列
聚类：潜在相关矩阵前 12 个特征向量上的 k-means（方案原文），k = 12
初期主问题可能不可行：CVaR 约束带惩罚松弛变量，收敛后松弛为 0
检验：与脚本 90 的直接求解（OSQP 逐次二次近似）在同一情景矩阵上比较成本与部署
"""
import time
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
SUMMARY = "out/summary_96.txt"
NCL, BIGM = 12, 1e5


def price(b, Lmat, cvec, pi, mu):
    g = pi * b - mu @ Lmat                                        # (n,)
    u = np.where(g > 0, m90.REF * (np.maximum(g, 0) / cvec) ** (1 / (m90.GAMMA - 1)), 0.0)
    return np.clip(u, 0, 1)


def fcost(u, cvec):
    return float((cvec * m90.REF * (u / m90.REF) ** m90.GAMMA / m90.GAMMA).sum())


def decompose(Lmat, b, cvec, B_E, C_bar, labels, max_iter=400, tol=1e-6):
    """Lmat：(K, n) 每个变量的情景损失（土壤碳列为 0）；labels：每个变量所属聚类。"""
    K, n = Lmat.shape
    inv = 1 / ((1 - m90.BETA) * K)
    ncl = labels.max() + 1
    cols = []                                                     # (聚类, u 向量)
    for c in range(ncl):
        mk = labels == c
        for frac in (0.0, 1.0):
            u = np.zeros(n)
            u[mk] = frac
            cols.append((c, u))
    hist = []
    for it in range(max_iter):
        J = len(cols)
        U = np.stack([u for _, u in cols], 1)                     # (n, J)
        cost = np.array([fcost(u, cvec) for _, u in cols])
        # 变量：λ (J)、t、z (K)、s（CVaR 松弛）
        nv = J + 1 + K + 1
        cobj = np.r_[cost, 0.0, np.zeros(K), BIGM]
        A_neu = np.r_[-(b @ U), 0.0, np.zeros(K), 0.0][None]
        A_cv = np.r_[np.zeros(J), 1.0, np.full(K, inv), -1.0][None]
        A_sc = sparse.hstack([sparse.csr_matrix(Lmat @ U), -sparse.csr_matrix(np.ones((K, 1))), -sparse.identity(K), sparse.csr_matrix((K, 1))])
        A_ub = sparse.vstack([sparse.csr_matrix(A_neu), sparse.csr_matrix(A_cv), A_sc], format="csr")
        b_ub = np.r_[-B_E, C_bar, np.zeros(K)]
        A_eq = np.zeros((ncl, nv))
        for j, (c, _) in enumerate(cols):
            A_eq[c, j] = 1.0
        bnds = [(0, None)] * J + [(None, None)] + [(0, None)] * K + [(0, None)]
        r = linprog(cobj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.ones(ncl), bounds=bnds, method="highs")
        if not r.success:
            return dict(ok=False, msg=r.message)
        y = -r.ineqlin.marginals                                  # 「≤」约束的对偶 ≥ 0
        pi, mu = y[0], y[2:]
        eta = r.eqlin.marginals
        u_new = price(b, Lmat, cvec, pi, mu)
        added = 0
        for c in range(ncl):
            mk = labels == c
            uc = np.where(mk, u_new, 0.0)
            red = fcost(uc, cvec) - pi * (b @ uc) + mu @ (Lmat @ uc) - eta[c]
            if red < -tol * max(1.0, abs(r.fun)):
                cols.append((c, uc))
                added += 1
        lam = r.x[:J]
        hist.append((it, r.fun, r.x[-1], added, J))
        if added == 0:
            break
    u = U @ lam
    return dict(ok=True, u=u, obj=r.fun, cost=fcost(u, cvec), slack=r.x[-1], iters=len(hist), cols=len(cols), hist=hist)


def main():
    tables = {0.9: m88.transfer_table(0.9)}
    md = m90.Model("ssp370", 1.0)
    M = md.M
    Cf, Co = md.corr(0.9, True, tables)
    Ls = md.loss(Cf, Co)
    w, V = np.linalg.eigh(Cf)
    emb = V[:, -12:] * np.sqrt(np.clip(w[-12:], 0, None))
    _, lab = kmeans2(emb, NCL, minit="++", seed=96)
    bf = md.binf - Ls.mean(0)
    B_E = 0.25 * M * md.binf
    C_bar = 1.2 * m90.min_cvar(Ls, bf, md.bs, B_E, both=False)
    L = ["=" * 78, "96 — 按聚类分解求解（Dantzig–Wolfe 列生成）vs 直接求解（太平洋三州，φ = 0.9 + σ，SSP3-7.0）", "=" * 78,
         f"聚类 {NCL} 个（潜在相关矩阵前 12 个特征向量上的 k-means），各聚类格点数 " + "、".join(str(int((lab == c).sum())) for c in range(NCL)), ""]
    for nm, both in (("只造林", False), ("两措施", True)):
        if both:
            Lmat = np.hstack([Ls, np.zeros_like(Ls)])
            b = np.r_[bf, md.bs]
            cvec = np.r_[np.full(M, m90.COST_IPCC["forest"]), np.full(M, m90.COST_IPCC["soil"])]
            labels = np.r_[lab, lab]
        else:
            Lmat, b, cvec, labels = Ls, bf, np.full(M, m90.COST_IPCC["forest"]), lab
        t0 = time.time()
        dec = decompose(Lmat, b, cvec, B_E, C_bar, labels)
        t_dec = (time.time() - t0) / 60
        t0 = time.time()
        dirr = m90.solve(Ls, bf, md.bs, m90.COST_IPCC, B_E, C_bar, both=both)
        t_dir = (time.time() - t0) / 60
        if not dec["ok"]:
            L.append(f"  {nm}：分解求解失败 {dec['msg']}")
            continue
        ud = dec["u"]
        udir = np.r_[dirr["uf"], dirr["us"]] if both else dirr["uf"]
        cv = lambda u: (lambda La: np.sort(La)[int(m90.BETA * len(La)):].mean())(Lmat @ u)
        L += [f"{nm}",
              f"  分解：{dec['iters']} 轮，{dec['cols']} 列，{t_dec:.1f} 分钟；主问题目标 {dec['obj']:.0f}，组合后成本 {dec['cost']:.0f}，"
              f"CVaR 松弛 {dec['slack']:.2e}；中性 {b @ ud / B_E:.3f}，CVaR/上限 {cv(ud) / C_bar:.3f}",
              f"  直接（OSQP 逐次二次近似）：{t_dir:.1f} 分钟，{dirr['status']}，成本 {dirr['cost']:.0f}；中性 {b @ udir / B_E:.3f}，CVaR/上限 {cv(udir) / C_bar:.3f}",
              f"  两种解的部署：相关 {np.corrcoef(ud, udir)[0, 1]:.3f}，总量 {ud.sum():.1f} vs {udir.sum():.1f}；成本差 {(dec['cost'] / dirr['cost'] - 1) * 100:+.2f}%", ""]
        print("\n".join(L[-5:]), flush=True)
    L += ["读法",
          "  · 子问题对格点可分且有闭式解，主问题只有「列数 + 情景数」个变量，规模随格点数线性增长",
          "  · 列的凸组合使主问题目标高估成本（f 凸），收敛时与组合后成本、直接解的成本一致"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
