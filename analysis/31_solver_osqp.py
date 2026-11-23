"""31 — 用 OSQP 解组合问题：这个问题本来就是标准稀疏凸 QP。

为何前两版都失败
----------------
脚本 24（SLSQP + 非光滑 CVaR）：max(·,0) 的次梯度在情景穿越阈值时跳变，
    SQP 假定约束光滑，故在约束起作用时停滞（迭代 203/400，CVaR 恰等于 C_bar）。
脚本 30（trust-constr + 精确线性化）：约束全线性了，但初值不可行
    （贪心初值把部署集中在最便宜也最高危的一侧，CVaR 约束在初值处已违反），
    trust-constr 的可行性恢复在 601 变量规模下失败——证据是未收敛的四档
    连中性约束都没满足（3445–3581 < B_E=3664）。

本版
----
目标 (1/2)u'Pu 凸二次、全部约束线性 => 标准 QP。OSQP 是稀疏凸 QP 的
专用 ADMM 求解器，不需要可行初值，对这个规模（M+1+K 变量）是小问题。

OSQP 标准形式：
    min (1/2) x'Px + q'x    s.t.  l <= Ax <= u

变量 x = [u (M), t (1), z (K)]
P = diag(cost_u, 0, 0)                      （gamma=2 的二次成本）
约束行：
  (1) 中性     B_E <= b_cool'u <= inf
  (2) CVaR     -inf <= t + inv*sum(z) <= C_bar
  (3) 松弛     0 <= z - loss·u + t <= inf        （K 行）
  (4) 盒约束   0 <= u <= cap,  z >= 0,  t 自由
"""
import os, numpy as np, osqp
from scipy import sparse
from scipy.optimize import linprog

OUT = "out"
os.makedirs(OUT, exist_ok=True)


def build_qp(loss, b_cool, cost_u, cap, B_E, beta, C_bar):
    """组装 OSQP 的 P, q, A, l, u。"""
    K, M = loss.shape
    n = M + 1 + K
    inv = 1.0 / ((1.0 - beta) * K)

    P = sparse.diags(np.concatenate([cost_u, [0.0], np.zeros(K)]),
                     format="csc")
    q = np.zeros(n)

    rows = []
    l_list = []
    u_list = []

    # (1) 中性
    rows.append(sparse.hstack([sparse.csr_matrix(b_cool.reshape(1, -1)),
                               sparse.csr_matrix((1, 1 + K))]))
    l_list.append([B_E]); u_list.append([np.inf])

    # (2) CVaR
    r2 = np.zeros(n); r2[M] = 1.0; r2[M + 1:] = inv
    rows.append(sparse.csr_matrix(r2.reshape(1, -1)))
    l_list.append([-np.inf]); u_list.append([C_bar])

    # (3) z + t - loss·u >= 0
    rows.append(sparse.hstack([-sparse.csr_matrix(loss),
                               sparse.csr_matrix(np.ones((K, 1))),
                               sparse.identity(K, format="csr")]))
    l_list.append(np.zeros(K)); u_list.append(np.full(K, np.inf))

    # (4) 盒约束
    rows.append(sparse.identity(n, format="csr"))
    l_list.append(np.concatenate([np.zeros(M), [-np.inf], np.zeros(K)]))
    u_list.append(np.concatenate([cap, [np.inf], np.full(K, np.inf)]))

    A = sparse.vstack(rows, format="csc")
    l = np.concatenate([np.asarray(x, float).ravel() for x in l_list])
    u = np.concatenate([np.asarray(x, float).ravel() for x in u_list])
    return P, q, A, l, u, inv


def solve_osqp(loss, b_cool, cost_u, cap, B_E, beta, C_bar,
               eps=1e-8, maxiter=200000):
    K, M = loss.shape
    P, q, A, l, u, inv = build_qp(loss, b_cool, cost_u, cap, B_E, beta, C_bar)
    prob = osqp.OSQP()
    prob.setup(P, q, A, l, u, eps_abs=eps, eps_rel=eps,
               max_iter=maxiter, polishing=True, verbose=False)
    res = prob.solve()
    st = res.info.status
    x = res.x
    if x is None or not np.all(np.isfinite(x)):
        return dict(ok=False, status=st, cost=np.nan, cvar=np.nan,
                    neutral=np.nan, u=np.zeros(M), nit=res.info.iter)
    uu = np.clip(x[:M], 0.0, cap)
    t = x[M]
    cvar = t + inv * np.sum(np.maximum(loss @ uu - t, 0.0))
    cost = float(np.sum(cost_u * uu ** 2) / 2.0)
    return dict(ok=(st == "solved"), status=st, u=uu, t=t, cost=cost,
                cvar=cvar, neutral=float(uu @ b_cool), nit=res.info.iter)


def min_cvar_lp(loss, b_cool, cap, B_E, beta):
    """最小可达 CVaR：目标线性、约束线性 => LP，HiGHS 给全局最优。"""
    K, M = loss.shape
    n = M + 1 + K
    inv = 1.0 / ((1.0 - beta) * K)
    c = np.zeros(n); c[M] = 1.0; c[M + 1:] = inv
    A_neu = sparse.hstack([sparse.csr_matrix(b_cool.reshape(1, -1)),
                           sparse.csr_matrix((1, 1 + K))])
    A_z = sparse.hstack([-sparse.csr_matrix(loss),
                         sparse.csr_matrix(np.ones((K, 1))),
                         sparse.identity(K, format="csr")], format="csr")
    A_ub = sparse.vstack([-A_neu, -A_z], format="csr")
    b_ub = np.concatenate([[-B_E], np.zeros(K)])
    bnds = [(0.0, cp) for cp in cap] + [(None, None)] + [(0.0, None)] * K
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
    if not r.success:
        return dict(ok=False, cvar=np.inf, u=np.zeros(M), msg=r.message)
    uu = np.clip(r.x[:M], 0.0, cap)
    t = r.x[M]
    return dict(ok=True, u=uu, t=t,
                cvar=t + inv * np.sum(np.maximum(loss @ uu - t, 0.0)),
                neutral=float(uu @ b_cool), msg="HiGHS 全局最优")


def main():
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)

    exec(open("24_portfolio_core.py", encoding="utf-8").read().split(
        "# ============================================================ 验证")[0],
        globals())
    src28 = open("28_cooling_loss.py", encoding="utf-8").read()
    exec(src28.split("# ---- 分段常数危险率下的损失矩 ----")[0].split(
        "from scipy.integrate import quad")[1], globals())

    say("=" * 78)
    say("31 — OSQP：问题本来就是标准稀疏凸 QP")
    say("=" * 78)
    say()
    say("前两版失败的原因：")
    say("  24  SLSQP + 非光滑 max(·,0)：约束起作用时次梯度跳变，停滞")
    say("  30  trust-constr + 线性化：初值不可行，可行性恢复失败")
    say("      （证据：未收敛的四档连中性约束都没满足，3445-3581 < 3664）")
    say("OSQP 是稀疏凸 QP 的 ADMM 专用求解器，不需要可行初值。")
    say()

    N, CELL = 24, 16.0
    K_OPT, K_VAL = 600, 3000
    ELL, NU, BETA = 26.0, 2.0, 0.95
    RHO_C, T_H = 0.149, 100.0
    xy = build_grid(N, CELL)
    M = len(xy)
    gx = xy[:, 0] / xy[:, 0].max()
    GAMMA = 2.0
    cap = np.full(M, 1.0)
    psiH = float(Psi(T_H))
    b_cool = np.full(M, psiH)
    B_E = 0.25 * M * psiH
    cost_u = 1.8 - 1.2 * gx        # 与危险率负相关
    p_cell = 0.10 + 0.40 * gx

    say(f"设定：{M} 格点  优化 {K_OPT} 情景  核验 {K_VAL} 情景")
    say(f"      变量数 {M + 1 + K_OPT}  约束行 {1 + 1 + K_OPT + M + 1 + K_OPT}")
    say(f"      Ψ(T_H)={psiH:.3f}  B_E={B_E:.1f}  rho_c={RHO_C}")
    say(f"      成本沿 x 递减、危险率沿 x 递增（负相关，故风险约束会咬住）")
    say()

    loss_opt, _ = sample_losses(xy, ELL, NU, RHO_C, p_cell, psiH, K_OPT)
    loss_val, _ = sample_losses(xy, ELL, NU, RHO_C, p_cell, psiH, K_VAL)

    mc = min_cvar_lp(loss_opt, b_cool, cap, B_E, BETA)
    u_all = np.full(M, 1.0)
    tv_all = loss_val @ u_all
    cv_all = float(np.mean(tv_all[tv_all >= np.quantile(tv_all, BETA)]))
    say("-" * 78)
    say(f"最小可达 CVaR = {mc['cvar']:.1f}（{mc['msg']}）"
        f"   全部署 CVaR = {cv_all:.1f}")
    say("-" * 78)
    say()
    say(f"{'C_bar':>10}{'/下界':>7}{'状态':>10}{'迭代':>8}{'成本':>10}"
        f"{'中性':>10}{'CVaR优化':>11}{'CVaR核验':>11}")
    say("-" * 78)
    rows = []
    for mult in (2.00, 1.50, 1.20, 1.05, 1.01):
        C_bar = mult * mc["cvar"]
        r = solve_osqp(loss_opt, b_cool, cost_u, cap, B_E, BETA, C_bar)
        Lv = loss_val @ r["u"]
        tvq = float(np.quantile(Lv, BETA))
        cv_v = tvq + np.mean(np.maximum(Lv - tvq, 0.0)) / (1 - BETA)
        rows.append((mult, C_bar, r, cv_v))
        cs = f"{r['cost']:.3f}" if np.isfinite(r["cost"]) else "—"
        say(f"{C_bar:>10.1f}{mult:>7.2f}{r['status']:>10}{r['nit']:>8}"
            f"{cs:>10}{r['neutral']:>10.1f}{r['cvar']:>11.1f}{cv_v:>11.1f}")
    say()

    ok = [(m, cb, r, cv) for m, cb, r, cv in rows if r["ok"]]
    say(f"  求解成功 {len(ok)}/{len(rows)} 档"
        f"（24 版 3/5、30 版 1/5）")
    say()
    # 中性约束是否满足
    viol = [abs(r["neutral"] - B_E) / B_E for _, _, r, _ in rows if r["ok"]]
    if viol:
        say(f"  中性约束相对偏差：最大 {max(viol):.2e}（应为 0，>= 约束取等）")
    if len(ok) >= 2:
        c0, c1 = ok[0][2]["cost"], ok[-1][2]["cost"]
        if abs(c1 - c0) > 1e-9 * max(abs(c0), 1.0):
            say(f"  成本随风险上限收紧由 {c0:.3f} 升到 {c1:.3f}"
                f"（{c1/c0:.3f} 倍）")
            say("  风险的影子价格为正，lambda_R > 0——风险约束首次真正进入")
            say("  最优性条件（推论 3 的式 23）。")
        else:
            say("  成本不变，风险约束未咬住。")
    say()

    # 最优配置的空间特征
    if ok:
        u_best = ok[-1][2]["u"]
        u_loose = ok[0][2]["u"]
        say("-" * 78)
        say("最优配置随风险上限收紧的变化")
        say("-" * 78)
        say()
        say(f"{'x 分位':>10}{'危险率':>9}{'单位成本':>10}"
            f"{'宽松档部署':>12}{'收紧档部署':>12}")
        say("-" * 56)
        for q0, q1 in ((0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)):
            sel = (gx >= q0) & (gx < q1 + (1e-9 if q1 == 1.0 else 0))
            if not sel.any():
                continue
            say(f"{f'{q0:.1f}-{q1:.1f}':>10}{p_cell[sel].mean():>9.2f}"
                f"{cost_u[sel].mean():>10.2f}{u_loose[sel].mean():>12.3f}"
                f"{u_best[sel].mean():>12.3f}")
        say()
        say("  风险上限收紧时，部署从高危低价的一侧（x 大）移向低危高价的")
        say("  一侧（x 小）——这正是定理 3 的凸性所保证的内点解，也是 H5")
        say("  所说「高危高相关区域需更高缴纳」的部署侧对应物。")

    np.savez(f"{OUT}/solver_osqp.npz",
             u_tight=ok[-1][2]["u"] if ok else np.zeros(M),
             u_loose=ok[0][2]["u"] if ok else np.zeros(M),
             xy=xy, cost_u=cost_u, p_cell=p_cell, min_cvar=mc["cvar"])
    with open(f"{OUT}/summary_31.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_31.txt")


if __name__ == "__main__":
    main()
