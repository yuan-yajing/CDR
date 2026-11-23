"""66 — 用两尺度相关重算组合、补偿比与报童缓冲池（脚本 31/32 的合成算例）。

为什么重算
----------
31/32（方案 rem 风险调整补偿比、10 月 23 日汇报「报童解为均值的 1.74 倍」）的相关结构是
    C(d) = ρc + (1 − ρc)·Matérn(d; ℓ = 26 km, ν = 2)，ρc = 0.149，无块金
其中两处后来都被推翻：
  1 ρc = 0.149 是方差加权口径；两两相关口径下捷克为 0.165（脚本 61）
  2 「区域常数 + 光滑短程」的形状不对。全球自然扰动记录（脚本 60）给出的是
        C(d) = a1·exp(−d/ℓ1) + a2·exp(−d/ℓ2)，d > 0；块金 1 − a1 − a2 ≈ 0.5–0.7
    长程分量随距离衰减，所以组合覆盖范围越大，分散越多
    ℓ = 26 km、ν = 2 取自 CarbonPlan 干旱边际概率面的变差函数，那是光滑模型输出的空间结构，
    不是逐年扰动的残差相关；它让 16 km 外的邻格相关高达 0.89

本脚本不改 24/28/31/32，只复用其中的函数（与 32 相同的 exec 方式），换掉相关矩阵：
  旧设定   ρc 0.149 + Matérn(26, 2)，复现 32 的数字作为核对
  北美     两尺度，a1 0.465 ℓ1 17.4 km，a2 0.080 ℓ2 309 km（脚本 60「北美 全部林地」）
  欧洲     两尺度，a1 0.190 ℓ1 23.8 km，a2 0.092 ℓ2 322 km
  大洋洲   两尺度，a1 0.247 ℓ1 73.7 km，a2 0.129 ℓ2 1895 km（长程尺度大，接近区域常数）
组合覆盖范围：12×12、24×24（原算例）、48×48 个 16 km 格点，即边长 192 / 384 / 768 km。
其余设定与 31/32 相同：危险率沿 x 从 0.10 线性增到 0.50（百年逆转概率），成本沿 x 降低，
中性约束 B_E = 0.25·M·Ψ(T_H)，CVaR 上限 = 1.2 × 最小可达 CVaR，β = 0.95，K = 3000 情景。

沿用 31/32 的一个假设：把观测到的逐年扰动相关直接当作潜在高斯场的相关。
潜在相关应大于指示变量相关（脚本 59 的 latent_rho），故此处的相关效应偏保守。
"""
import os
import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog
from scipy.stats import norm

OUT = "out"
SUMMARY = f"{OUT}/summary_66.txt"

exec(open("24_portfolio_core.py", encoding="utf-8").read().split(
    "# ============================================================ 验证")[0], globals())
_s28 = open("28_cooling_loss.py", encoding="utf-8").read()
exec(_s28.split("# ---- 分段常数危险率下的损失矩 ----")[0].split(
    "from scipy.integrate import quad")[1], globals())
_s31 = open("31_solver_osqp.py", encoding="utf-8").read()
exec(_s31.split("def main()")[0].split("from scipy.optimize import linprog")[1], globals())

rng = np.random.default_rng(66)
CELL, K, BETA, T_H = 16.0, 3000, 0.95, 100.0
CONFIGS = {
    "旧设定（ρc 0.149 + Matérn 26 km）": dict(kind="old", rho_c=0.149, ell=26.0, nu=2.0),
    "北美（两尺度）": dict(kind="two", a1=0.465, l1=17.4, a2=0.080, l2=309.0),
    "欧洲（两尺度）": dict(kind="two", a1=0.190, l1=23.8, a2=0.092, l2=322.0),
    "大洋洲（两尺度）": dict(kind="two", a1=0.247, l1=73.7, a2=0.129, l2=1895.0),
}
SIDES = (12, 24, 48)
CB_RATIO = 2409.0 / 3664.0     # 旧设定 24×24：C_bar = 1.2 × 2007 ≈ 2409，B_E = 3664


def corr_of(xy, cfg):
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    if cfg["kind"] == "old":
        C = cfg["rho_c"] + (1 - cfg["rho_c"]) * matern_corr(d, cfg["ell"], cfg["nu"])
    else:
        C = cfg["a1"] * np.exp(-d / cfg["l1"]) + cfg["a2"] * np.exp(-d / cfg["l2"])
    np.fill_diagonal(C, 1.0)
    return C


def sample(C, p_rev, delta, K):
    M = len(C)
    for jit in (0.0, 1e-10, 1e-8, 1e-6):
        try:
            L = np.linalg.cholesky(C + jit * np.eye(M))
            break
        except np.linalg.LinAlgError:
            continue
    Z = (L @ rng.standard_normal((M, K))).T
    thr = norm.ppf(1.0 - p_rev)
    return (Z > thr[None, :]).astype(float) * delta


def run(cfg, side):
    xy = build_grid(side, CELL)
    M = len(xy)
    gx = xy[:, 0] / xy[:, 0].max()
    psiH = float(Psi(T_H))
    b_cool = np.full(M, psiH)
    cap = np.full(M, 1.0)
    B_E = 0.25 * M * psiH
    cost_u = 1.8 - 1.2 * gx
    p_cell = 0.10 + 0.40 * gx
    C = corr_of(xy, cfg)
    off = C[~np.eye(M, dtype=bool)]
    loss = sample(C, p_cell, psiH, K)
    mc = min_cvar_lp(loss, b_cool, cap, B_E, BETA)
    C_bar = 1.20 * mc["cvar"]
    r = solve_osqp(loss, b_cool, cost_u, cap, B_E, BETA, C_bar)
    u = r["u"]
    # 风险上限固定为所需冷却量的同一比例（旧设定 24×24 的 C_bar / B_E），成本才可比
    C_abs = CB_RATIO * B_E
    ra = solve_osqp(loss, b_cool, cost_u, cap, B_E, BETA, C_abs) if mc["cvar"] <= C_abs else None
    cost_abs = ra["cost"] / M if ra is not None and ra["status"] == "solved" else np.nan
    full = float(u @ b_cool)
    delivered = full - loss @ u
    alpha_mean = psiH / (delivered.mean() / u.sum())
    prem = {b: (psiH / (np.quantile(delivered, 1 - b) / u.sum())) / alpha_mean for b in (0.5, 0.9, 0.95, 0.99)}
    Lagg = loss @ u
    phi = {c: float(np.quantile(Lagg, 1 - c)) / Lagg.mean() for c in (0.05, 0.10)}
    # 部署后的有效独立数：Rayleigh 商，权重 = u × 单格期望损失
    w = u * p_cell
    meff = w.sum() ** 2 / (w @ C @ w)
    return dict(M=M, rho_mean=float(off.mean()), rho_nn=float(C[0, 1]), status=r["status"],
                cost=r["cost"] / M, cost_abs=cost_abs, cvar_min=mc["cvar"], meff=meff, u_sum=float(u.sum()),
                frac_lowhaz=float(u[gx < 0.5].sum() / u.sum()), **{f"prem_{b}": v for b, v in prem.items()},
                **{f"phi_{c}": v for c, v in phi.items()},
                cv=float(Lagg.std(ddof=1) / Lagg.mean()))


def main():
    import time
    L = ["=" * 78, "66 — 两尺度相关下的组合、补偿比与报童缓冲池（合成算例，与 31/32 同设定）", "=" * 78, ""]
    rows = []
    for name, cfg in CONFIGS.items():
        for side in SIDES:
            if cfg["kind"] == "old" and side != 24:
                continue
            t = time.time()
            r = run(cfg, side)
            r.update(config=name, side=side, km=side * CELL)
            rows.append(r)
            print(f"{name} {side}×{side}  {time.time()-t:.0f} s  {r['status']}  成本 {r['cost']:.2f}  "
                  f"溢价@0.95 {r['prem_0.95']:.3f}  Φ*/E[L]@0.10 {r['phi_0.1']:.2f}  M_eff {r['meff']:.1f}", flush=True)
    L.append(f"{'相关设定':24s} {'边长km':>6s} {'平均ρ':>6s} {'邻格ρ':>6s} {'M_eff':>6s} {'单格成本':>8s} {'同上限成本':>8s}"
             f" {'低危险侧占比':>10s} {'溢价β=.5':>8s} {'.90':>6s} {'.95':>6s} {'.99':>6s}"
             f" {'Φ*/E[L] c=.10':>13s} {'c=.05':>6s} {'损失CV':>6s}")
    for r in rows:
        L.append(f"{r['config']:24s} {r['km']:6.0f} {r['rho_mean']:6.3f} {r['rho_nn']:6.3f} {r['meff']:6.1f}"
                 f" {r['cost']:8.4f} {r['cost_abs']:8.4f} {r['frac_lowhaz']:10.1%} {r['prem_0.5']:8.3f} {r['prem_0.9']:6.3f}"
                 f" {r['prem_0.95']:6.3f} {r['prem_0.99']:6.3f} {r['phi_0.1']:13.2f} {r['phi_0.05']:6.2f}"
                 f" {r['cv']:6.3f}   {r['status']}")
    L += ["",
          "列说明",
          "  平均ρ / 邻格ρ   格点两两相关的平均 / 相邻格（16 km）相关",
          "  M_eff           部署后的有效独立数（Rayleigh 商，权重 = 部署量 × 逆转概率）",
          "  单格成本        CVaR 上限 = 1.2 × 最小可达 CVaR（31/32 的取法）时的最优成本 / 格点数",
          "  同上限成本      CVaR 上限固定为所需冷却量的 65.7%（旧设定 24×24 的比例）时的成本 / 格点数；",
          "                  只有这一列能跨相关设定比较。下列溢价与缓冲均按前一种上限的最优部署计算",
          "  低危险侧占比    部署落在危险率较低一半（x < 中线）的比例；各行的 CVaR 上限不同（1.2 × 各自最小值），不宜跨行比较",
          "  溢价            α^risk(β) / α(均值)，β 越高越保守（方案 rem 风险调整补偿比）",
          "  Φ*/E[L]         报童最优缓冲（1 − c_b/c_u 分位数）与期望损失之比（定理 optimal-buffer）",
          "  损失CV          聚合损失的变异系数",
          "",
          "对照 32 的原数字（旧设定、24×24）：溢价 0.971 / 1.439 / 1.677 / 2.609，Φ*/E[L](0.10) = 1.74"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    import pandas as pd
    pd.DataFrame(rows).to_csv(f"{OUT}/two_scale_portfolio.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
