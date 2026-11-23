"""24 — G8 的最小可运行版本：空间显式组合问题的核心求解器。

设计决定与理由
--------------
1. 【情景化 CVaR，不用闭式】
   文档 §4.3 原方案是用式 (24) 的解析梯度做 SQP。但 Meff 实测只有 2-8
   （脚本 18），定理 2 的 Berry-Esseen 界按 Meff^(-1/2) 算得 0.35-0.70，
   用闭式高斯近似定 95% 分位数不可靠。故改用 Rockafellar-Uryasev 的
   变分表示（定理 1，式 (10)）：引入辅助变量 t 与每情景松弛变量，
   CVaR 约束化为一组线性约束，对采样情景【精确】，不需要 CLT。

2. 【情景由共同冲击 + 空间场生成】
   r(s,t) = a(t) + e(s,t)，a 为共同年效应（方差份额 rho_c），
   e 为 Matern 相关的空间残差。这正是定义 common-shock 的结构。

3. 【验证优先】
   先过 §4.7 第 3 层的静态极限：令 ell->0、危险率为常数、冷却损失为常数，
   结果须退化为可解析核验的情形。不通过就不往下做。

本脚本只做单措施、单区域、规模可控（几千格点），目的是跑通 G8 的骨架，
为 G6（补偿比）、G7（缓冲池）、G9（可达上限）提供可调用的求解器。
"""
import os, numpy as np
from scipy.optimize import minimize, nnls
from scipy.special import kv, gamma as gammafn
from scipy.stats import norm

OUT = "out"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(2024)


# ============================================================ 场与情景
def matern_corr(d, ell, nu):
    d = np.asarray(d, float)
    out = np.ones_like(d)
    p = d > 0
    if p.any():
        t = d[p] / ell
        out[p] = (2 ** (1 - nu) / gammafn(nu)) * (t ** nu) * kv(nu, t)
    return np.nan_to_num(out, nan=1.0)


def build_grid(n_side, cell_km):
    """正方形网格，返回格点坐标（km）。"""
    c = (np.arange(n_side) + 0.5) * cell_km
    X, Y = np.meshgrid(c, c)
    return np.column_stack([X.ravel(), Y.ravel()])


def corr_matrix(xy, ell, nu, rho_c):
    """总相关 = 共同冲击地板 + (1-地板) x 空间衰减。

    这是 common-shock 定义的矩阵形式：
        Corr = rho_c * J + (1-rho_c) * R_matern
    其中 J 为全一矩阵。对角线仍为 1。
    """
    d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    R = matern_corr(d, ell, nu)
    C = rho_c + (1.0 - rho_c) * R
    np.fill_diagonal(C, 1.0)
    return C


def sample_losses(xy, ell, nu, rho_c, p_rev, delta, K):
    """抽 K 个情景的逐格点冷却损失（每单位部署量）。

    用定义 2 的潜在高斯构造：Z ~ N(0, C)，逆转指示 = 1{Z > Phi^{-1}(1-p)}。
    损失 = delta（冷却损失系数）x 指示变量。
    """
    M = len(xy)
    C = corr_matrix(xy, ell, nu, rho_c)
    # Cholesky；相关矩阵接近奇异时加微小抖动
    for jitter in (0.0, 1e-10, 1e-8, 1e-6):
        try:
            L = np.linalg.cholesky(C + jitter * np.eye(M))
            break
        except np.linalg.LinAlgError:
            continue
    else:
        raise RuntimeError("相关矩阵不可分解")
    Z = (L @ rng.standard_normal((M, K))).T          # (K, M)
    # p_rev 可为标量或逐格点向量（空间异质的边际危险率）
    thr = norm.ppf(1.0 - np.asarray(p_rev, float))
    ind = (Z > thr[None, :] if np.ndim(p_rev) else Z > thr).astype(float)
    return ind * delta, C


def meff_empirical(loss, u):
    """有效独立项目数。

    定义：若各格点贡献独立，则 Var(总) = Σ_i Var_i；相关时 Var(总) 更大。
    故 Meff = Σ_i Var_i / Var(总) x (非零格点数)，等权同方差时退化为
    M / (1 + (M-1) rho_bar)，即推论 2 的形式。

    第一版写成 M x var_cell / Var(总)，漏了一个 M，得出 Meff = 0.01——
    有效独立数不可能小于 1，据此定位到该错误。
    """
    contrib = loss * u[None, :]
    tot = contrib.sum(axis=1)
    var_i = contrib.var(axis=0, ddof=1)
    den = tot.var(ddof=1)
    if den <= 0:
        return np.inf
    nz = int((var_i > 0).sum())
    if nz == 0:
        return np.nan
    # Σvar_i / Var(总) 在独立时为 1，完全相关时为 1/nz；乘 nz 得 Meff
    return nz * var_i.sum() / den


# ============================================================ 组合问题
def solve_portfolio(loss, b_cool, cost_u, gamma, cap, B_E, beta, C_bar,
                    verbose=False):
    """最小成本组合，约束：中性、容量、CVaR。

    min  sum_m c_m(u_m)                          严格凸：c = cost_u * u^gamma / gamma
    s.t. sum_m u_m b_m >= B_E                    中性，式 (20)
         0 <= u_m <= cap_m                       容量，式 (21)
         CVaR_beta(L(u)) <= C_bar                风险，式 (22)

    CVaR 用 Rockafellar-Uryasev：引入 t 与 z_k >= 0，
         CVaR = t + 1/((1-beta) K) * sum_k z_k
         z_k >= L_k(u) - t
    对采样情景精确。把 (u, t) 作为决策变量，z 由解析消去（取正部）。
    """
    K, M = loss.shape
    inv = 1.0 / ((1.0 - beta) * K)

    # 可行性预检：最小可达 CVaR 已超上限则无解，直接返回（见 min_cvar 的说明）
    if np.isfinite(C_bar):
        mc = min_cvar(loss, b_cool, cap, B_E, beta)
        if mc["cvar"] > C_bar * (1 + 1e-9):
            return dict(u=mc["u"], t=np.nan, cost=np.nan, cvar=mc["cvar"],
                        neutral=mc["neutral"], ok=False, nit=0,
                        msg=f"不可行：最小可达 CVaR {mc['cvar']:.2f} > C_bar {C_bar:.2f}",
                        infeasible=True, min_cvar=mc["cvar"])

    def cvar(u, t):
        ex = loss @ u - t
        return t + inv * np.sum(np.maximum(ex, 0.0))

    def obj(v):
        u = v[:M]
        return np.sum(cost_u * np.power(np.maximum(u, 0), gamma)) / gamma

    def obj_grad(v):
        u = v[:M]
        g = np.zeros_like(v)
        g[:M] = cost_u * np.power(np.maximum(u, 1e-300), gamma - 1.0)
        return g

    cons = [
        # 中性
        dict(type="ineq",
             fun=lambda v: float(v[:M] @ b_cool - B_E),
             jac=lambda v: np.concatenate([b_cool, [0.0]])),
        # CVaR
        dict(type="ineq",
             fun=lambda v: float(C_bar - cvar(v[:M], v[M])),
             jac=lambda v: _cvar_jac(v, loss, inv, M)),
    ]
    bounds = [(0.0, c) for c in cap] + [(None, None)]

    # 初值：按冷却效率排序的可行点
    u0 = np.minimum(cap, B_E / max(b_cool.sum(), 1e-12) * np.ones(M))
    scale = B_E / max(u0 @ b_cool, 1e-12)
    u0 = np.minimum(cap, u0 * scale * 1.05)
    t0 = float(np.quantile(loss @ u0, beta))
    v0 = np.concatenate([u0, [t0]])

    r = minimize(obj, v0, jac=obj_grad, bounds=bounds, constraints=cons,
                 method="SLSQP",
                 options=dict(maxiter=400, ftol=1e-12, disp=verbose))
    u = np.clip(r.x[:M], 0, cap)
    t = r.x[M]
    return dict(u=u, t=t, cost=obj(r.x), cvar=cvar(u, t),
                neutral=float(u @ b_cool), ok=r.success, msg=r.message,
                nit=r.nit, infeasible=False)


def min_cvar(loss, b_cool, cap, B_E, beta, verbose=False):
    """最小可达 CVaR 子问题：满足中性与容量，不计成本，只压风险。

        min  CVaR_beta(L(u))   s.t.  sum u_m b_m >= B_E,  0 <= u <= cap

    用途有二：
      (a) 可行性预检——若该值已超过 C_bar，则组合问题不可行，直接返回，
          不必让 SLSQP 跑满 400 次迭代后给出无意义的解（脚本 26 查出
          rho_c=0.30 时返回解的 CVaR 高达 2853.6，比约束值大 36 倍）
      (b) 它本身就是定理 6 可达性上限在组合层面的体现：相关性无法靠选址
          消除，中性约束又强制最低总暴露，故存在不可逾越的风险下界
    """
    K, M = loss.shape
    inv = 1.0 / ((1.0 - beta) * K)

    def cv(v):
        u, t = v[:M], v[M]
        return t + inv * np.sum(np.maximum(loss @ u - t, 0.0))

    def cv_grad(v):
        u, t = v[:M], v[M]
        act = (loss @ u - t > 0).astype(float)
        return np.concatenate([inv * (act @ loss), [1.0 - inv * act.sum()]])

    cons = [dict(type="ineq",
                 fun=lambda v: float(v[:M] @ b_cool - B_E),
                 jac=lambda v: np.concatenate([b_cool, [0.0]]))]
    bounds = [(0.0, c) for c in cap] + [(None, None)]

    # 初值：优先放在边际危险率低处（用各格点损失均值作代理）
    pm = loss.mean(axis=0)
    order = np.argsort(pm)
    u0 = np.zeros(M)
    need = B_E
    for i in order:
        take = min(cap[i], need / max(b_cool[i], 1e-12))
        u0[i] = take
        need -= take * b_cool[i]
        if need <= 1e-12:
            break
    t0 = float(np.quantile(loss @ u0, beta))
    v0 = np.concatenate([u0, [t0]])

    r = minimize(cv, v0, jac=cv_grad, bounds=bounds, constraints=cons,
                 method="SLSQP", options=dict(maxiter=300, ftol=1e-10,
                                              disp=verbose))
    u = np.clip(r.x[:M], 0, cap)
    return dict(u=u, cvar=cv(r.x), neutral=float(u @ b_cool),
                ok=r.success, nit=r.nit, msg=r.message)


def _cvar_jac(v, loss, inv, M):
    u = v[:M]; t = v[M]
    ex = loss @ u - t
    act = (ex > 0).astype(float)
    # d/du of -CVaR  = -inv * sum_k act_k * loss_k
    gu = -inv * (act @ loss)
    gt = -(1.0 - inv * act.sum())
    return np.concatenate([gu, [gt]])


# ============================================================ 验证
def main():
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)

    say("=" * 78)
    say("24 — G8 最小可运行版本：情景化 CVaR 的空间显式组合求解器")
    say("=" * 78)
    say()
    say("为何不用文档 §4.3 的闭式方案：Meff 实测 2-8（脚本 18），定理 2 的")
    say("Berry-Esseen 界按 Meff^(-1/2) 算得 0.35-0.70，闭式高斯近似无法支撑")
    say("95% 分位数。改用定理 1 的变分表示，对采样情景精确。")
    say()

    # ---- 基准设定 ----
    N = 24                      # 24 x 24 = 576 格点
    CELL = 16.0                 # km，与项目尺度一致（脚本 19）
    xy = build_grid(N, CELL)
    M = len(xy)
    K = 3000                    # 情景数

    ELL, NU = 26.0, 2.0         # 脚本 03 的干旱拟合
    RHO_C = 0.149               # 脚本 17 的捷克 16.5 km 值
    DELTA = 1.0                 # 冷却损失系数，归一化
    BETA = 0.95

    # 空间异质性：同质域使问题退化（均匀部署即最优，风险约束不起作用），
    # 故危险率沿 x 方向有梯度，成本沿 y 方向有梯度。于是选址存在真实取舍：
    # 低危险率的一侧风险小但成本高，优化须在两者间权衡。
    gx = xy[:, 0] / xy[:, 0].max()
    gy = xy[:, 1] / xy[:, 1].max()
    P_REV = 0.10 + 0.40 * gx            # 0.10 -> 0.50
    cost_u = 0.6 + 1.2 * gy             # 0.6 -> 1.8
    b_cool = np.full(M, 1.0)
    GAMMA = 2.0                         # 成本曲率（严格凸）
    cap = np.full(M, 1.0)
    B_E = 0.25 * M                      # 需抵偿的累积增温

    say(f"设定：{N}x{N}={M} 格点，{CELL:.0f} km 格距，{K} 情景")
    say(f"      ell={ELL:.0f} km, nu={NU}, rho_c={RHO_C}, beta={BETA}")
    say(f"      危险率沿 x 梯度 {P_REV.min():.2f}-{P_REV.max():.2f}，"
        f"成本沿 y 梯度 {cost_u.min():.1f}-{cost_u.max():.1f}")
    say(f"      中性需求 B_E={B_E:.0f}（总容量 {M}）")
    say()
    say("异质性是必需的：同质域下均匀部署即最优，风险约束恒松弛，")
    say("G8 退化为平凡问题——这是第一版的设计缺陷，已修正。")
    say()

    # ---- 第 3 层验证：静态极限 ----
    say("-" * 78)
    say("验证一：静态极限（§4.7 第 3 层）")
    say("-" * 78)
    say("令 rho_c=0、ell->0，则格点独立，CVaR 应趋近独立情形的解析值。")
    loss_ind, C_ind = sample_losses(xy, ell=0.5, nu=NU, rho_c=0.0,
                                    p_rev=P_REV, delta=DELTA, K=K)
    off = C_ind[np.triu_indices(M, 1)]
    say(f"  相关矩阵非对角元：均值 {off.mean():.5f}  最大 {off.max():.5f}")
    u_all = np.full(M, 1.0)
    tot = loss_ind @ u_all
    mu_ana = np.sum(P_REV) * DELTA
    sd_ana = np.sqrt(np.sum(P_REV * (1 - P_REV))) * DELTA
    meff_ind = meff_empirical(loss_ind, u_all)
    say(f"  全部署总损失：实测均值 {tot.mean():.2f}  解析 {mu_ana:.2f}"
        f"   相对差 {abs(tot.mean()/mu_ana-1)*100:.2f}%")
    say(f"                实测标准差 {tot.std(ddof=1):.2f}  解析 {sd_ana:.2f}"
        f"   相对差 {abs(tot.std(ddof=1)/sd_ana-1)*100:.2f}%")
    say(f"  实测 Meff = {meff_ind:.1f}（独立应为 M = {M}，"
        f"相对差 {abs(meff_ind/M-1)*100:.1f}%）")
    cv_emp = np.mean(tot[tot >= np.quantile(tot, BETA)])
    cv_ana = mu_ana + sd_ana * norm.pdf(norm.ppf(BETA)) / (1 - BETA)
    say(f"  CVaR_0.95：情景法 {cv_emp:.2f}  高斯解析 {cv_ana:.2f}"
        f"   相对差 {abs(cv_emp/cv_ana-1)*100:.2f}%")
    say("  （独立且 M=576 时 CLT 适用，两者应吻合——这是对情景法本身的校验）")
    say()

    # ---- 共同冲击情形 ----
    say("-" * 78)
    say("验证二：加入共同冲击后 Meff 是否落在 1/rho_c")
    say("-" * 78)
    loss, C = sample_losses(xy, ELL, NU, RHO_C, P_REV, DELTA, K)
    tot = loss @ u_all
    meff_emp = meff_empirical(loss, u_all)
    sd_indep = np.sqrt(np.sum(P_REV * (1 - P_REV))) * DELTA
    say(f"  实测 Meff = {meff_emp:.2f}   1/rho_c = {1/RHO_C:.2f}")
    say(f"  独立时应为 M = {M}；实际降至 {meff_emp:.1f}"
        f"（降 {M/meff_emp:.0f} 倍）")
    say(f"  聚合标准差：相关 {tot.std(ddof=1):.2f} 对独立 {sd_indep:.2f}"
        f"  = {tot.std(ddof=1)/sd_indep:.2f} 倍")
    say()

    # ---- 求解组合问题 ----
    say("-" * 78)
    say("求解组合问题（式 19-22）")
    say("-" * 78)
    cvar_all = np.mean(tot[tot >= np.quantile(tot, BETA)])
    mc0 = min_cvar(loss, b_cool, cap, B_E, BETA)
    say(f"  全部署的 CVaR_0.95 = {cvar_all:.1f}")
    say(f"  最小可达 CVaR     = {mc0['cvar']:.1f}（满足中性的风险下界）")
    say(f"  风险上限按该下界的倍数设定，确保可行且逐步咬住")
    say()
    say(f"{'C_bar':>10}{'/下界':>8}{'成功':>6}{'迭代':>6}{'成本':>11}"
        f"{'部署量':>10}{'中性':>9}{'CVaR':>10}")
    say("-" * 72)
    rows = []
    for mult in (3.00, 2.00, 1.50, 1.20, 1.05):
        C_bar = mult * mc0["cvar"]
        r = solve_portfolio(loss, b_cool, cost_u, GAMMA, cap, B_E, BETA, C_bar)
        rows.append((mult, C_bar, r))
        cost_s = f"{r['cost']:.2f}" if r["ok"] else "不可行"
        say(f"{C_bar:>10.1f}{mult:>8.2f}{('是' if r['ok'] else '否'):>6}"
            f"{r['nit']:>6}{cost_s:>11}{r['u'].sum():>10.1f}"
            f"{r['neutral']:>9.1f}{r['cvar']:>10.1f}")
    say()
    say("  中性约束要求 >= " + f"{B_E:.0f}；CVaR 须 <= C_bar。")
    # 只用可行行做统计：不可行行的 cost 是 NaN，参与 max/min 会得出无意义结果
    ok_rows = [(m, cb, r) for m, cb, r in rows if r["ok"]]
    costs = [r["cost"] for _, _, r in ok_rows]
    n_infeas = len(rows) - len(ok_rows)
    if n_infeas:
        say(f"  {n_infeas} 行不可行（最小可达 CVaR 超过该 C_bar），已排除在统计外。")
    if len(costs) >= 2 and max(costs) - min(costs) > 1e-6 * max(abs(min(costs)), 1.0):
        say(f"  可行范围内，成本随风险上限收紧由 {costs[0]:.2f} 升到 {costs[-1]:.2f}"
            f"（{costs[-1]/costs[0]:.2f} 倍），故风险的影子价格为正，")
        say("  符合推论 3 的 KKT 结构（式 23 中 lambda_R >= 0）。")
    else:
        say("  成本在各风险上限下不变，说明 CVaR 约束全程松弛、仅中性约束起作用。")
        say("  此时风险的影子价格为零，须收紧 C_bar 才能让风险约束进入最优性条件。")
    say()

    # ---- 对 rho_c 的敏感性 ----
    say("-" * 78)
    say("对 rho_c 的敏感性（跨措施 rho_ij 不可估，故须扫参数）")
    say("-" * 78)
    say()
    say("用固定 C_bar 扫 rho_c 是错的：脚本 26 查出 rho_c >= 0.149 时")
    say("最小可达 CVaR 已超过固定上限，可行域为空，SLSQP 跑满 400 次迭代后")
    say("返回的解 CVaR 高达 2853.6（约束值 79.8），若填进表格会得出错误结论。")
    say()
    say("改为对每个 rho_c 报告【最小可达 CVaR】（可行性边界，对应定理 6 的")
    say("可达性上限），再在相对该边界的比例处设 C_bar，使各 rho_c 都在自己")
    say("的可行域内比较。")
    say()
    say(f"{'rho_c':>8}{'Meff':>8}{'全部署CVaR':>12}{'最小可达CVaR':>14}"
        f"{'C_bar(1.1x)':>12}{'达标成本':>11}{'倍数':>8}")
    say("-" * 74)
    base_cost = None
    sens = []
    for rc in (0.0, 0.05, 0.149, 0.30, 0.49):
        lo, _ = sample_losses(xy, ELL, NU, rc, P_REV, DELTA, K)
        t_ = lo @ u_all
        me = meff_empirical(lo, u_all)
        cv_all_rc = float(np.mean(t_[t_ >= np.quantile(t_, BETA)]))
        mc = min_cvar(lo, b_cool, cap, B_E, BETA)
        C_rc = 1.10 * mc["cvar"]          # 相对各自边界，确保可行且咬住
        r = solve_portfolio(lo, b_cool, cost_u, GAMMA, cap, B_E, BETA, C_rc)
        if base_cost is None and r["ok"]:
            base_cost = r["cost"]
        mult = (r["cost"] / base_cost) if (base_cost and r["ok"]) else np.nan
        sens.append((rc, me, mc["cvar"], C_rc, r))
        cost_s = f"{r['cost']:.2f}" if r["ok"] else "不可行"
        mult_s = f"{mult:.2f}" if np.isfinite(mult) else "—"
        say(f"{rc:>8.3f}{me:>8.1f}{cv_all_rc:>12.1f}{mc['cvar']:>14.1f}"
            f"{C_rc:>12.1f}{cost_s:>11}{mult_s:>8}")
    say()

    mcs = [s[2] for s in sens]
    say(f"  最小可达 CVaR 随 rho_c 由 {mcs[0]:.1f} 升到 {mcs[-1]:.1f}"
        f"（{mcs[-1]/mcs[0]:.2f} 倍）。")
    say("  这是本节的主要结果：相关性无法靠选址消除，而中性约束强制了最低")
    say("  总暴露，两者冲突使风险存在不可逾越的下界。固定风险上限在高 rho_c")
    say("  下根本无解——这正是定理 6 可达性上限在组合层面的体现。")
    say()
    ok_costs = [(s[0], s[4]["cost"]) for s in sens if s[4]["ok"]]
    if len(ok_costs) >= 2:
        say(f"  各自可行域内（C_bar = 1.1 x 边界）的达标成本："
            f"rho_c={ok_costs[0][0]:.3f} 时 {ok_costs[0][1]:.2f}，"
            f"rho_c={ok_costs[-1][0]:.3f} 时 {ok_costs[-1][1]:.2f}。")
        say("  注意此处 C_bar 随 rho_c 一同放宽，故成本倍数不可直接读作")
        say("  「相关性的代价」——代价体现在边界本身的上移，不在成本列。")

    with open(f"{OUT}/summary_24.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_24.txt")


if __name__ == "__main__":
    main()
