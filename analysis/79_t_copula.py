"""79 — 尾部相依的敏感性：把高斯 copula 换成 t copula，补偿比溢价与报童押金变多少。

一　估 t copula 的自由度 ν
  依据：脚本 67 的阈值扫描。高斯 copula 下，用不同事件阈值反解出的相关应相同；t copula 下，
  用高斯公式反解的「表观相关」会随事件变稀少（p 变小）而上升，上升幅度由 ν 决定。
  对每个 ν：给定真实相关 r 与边际 p，t copula 的联合超越概率 P(U1 > 1−p, U2 > 1−p) 用蒙特卡洛
  （400 万对）算出，再用二元正态反解成表观相关 r_G(p; r, ν)。每个距离段（20 / 100 / 500 km）
  选 r 使三个阈值上的 r_G + 估计偏差 与实测最接近；三段误差平方和最小的 ν 即估计值。
  估计偏差取 67 的高斯模拟（p 越小偏差越大；20 km 处 +0.04 → +0.13），按 log p 插值
  ν = ∞ 即高斯
二　组合算例（与 69 同设定：24×24、16 km、危险率 0.10 → 0.50、β = 0.95、K = 3000）
  相关：欧洲（及大洋洲）潜在尺度两尺度拟合（67）。换成 t copula 时有两种取法：
    匹配   每对格点的 t copula 真实相关取为在主口径阈值（67：欧洲 p = 0.045）下与 67 的
           高斯表观相关给出同样联合超越概率的值——两个模型对「1% 事件的同时发生频率」一致，
           只在更极端处不同。这是可比的取法
    不匹配 直接用 67 的相关当 t copula 的相关（偏高，作上限）
  t copula 抽样：Z = L·G / √(W/ν)，W ~ χ²_ν 每个情景一个（共同尺度因子，即多元 t）
"""
import importlib.util as ilu
import numpy as np
import pandas as pd
from scipy.stats import norm, t as tdist, multivariate_normal as mvn
from scipy.optimize import brentq


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m66 = _load("m66", "66_two_scale_portfolio.py")
m69 = _load("m69", "69_latent_remark_numbers.py")
SUMMARY = "out/summary_79.txt"
NUS = (2.0, 2.5, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 30.0, np.inf)
RGRID = np.linspace(0.0, 0.98, 50)
DISTS = (20, 100, 500)
# 67 阈值扫描（原始反解值，未扣偏差）：{大区: [(p中位, ρL@20, @100, @500), …]}，阈值 0.1% / 1% / 5%
SCAN = {"北美": [(0.273, .652, .249, .131), (0.136, .706, .247, .092), (0.091, .746, .279, .104)],
        "欧洲": [(0.364, .750, .491, .260), (0.091, .877, .544, .363), (0.045, .955, .677, .491)],
        "北亚": [(0.273, .643, .336, .150), (0.136, .721, .405, .188), (0.091, .770, .439, .206)],
        "南美": [(0.409, .680, .387, .268), (0.091, .870, .627, .474), (0.045, .953, .728, .541)],
        "大洋洲": [(0.318, .673, .305, .205), (0.136, .852, .546, .404), (0.045, .918, .620, .472)]}
# 67 的高斯模拟偏差（估计 − 真值），20 / 100 / 500 km
BIAS_P = np.array([0.045, 0.09, 0.30])
BIAS = {20: np.array([0.125, 0.087, 0.037]), 100: np.array([0.055, 0.032, 0.025]), 500: np.array([0.025, 0.022, 0.022])}
MAIN_P = {"欧洲": 0.045, "大洋洲": 0.091}     # 67 主口径（1% 阈值）的 p 中位


def bias(p, d):
    return float(np.interp(np.log(p), np.log(BIAS_P), BIAS[d]))


def gauss_apparent(joint, p):
    """二元正态下给出同一联合超越概率的相关。"""
    q = norm.ppf(1 - p)
    f = lambda r: mvn.cdf([-q, -q], mean=[0, 0], cov=[[1, r], [r, 1]]) - joint
    if f(-0.99) > 0:
        return -0.99
    if f(0.999) < 0:
        return 0.999
    return brentq(f, -0.99, 0.999, xtol=1e-5)


def apparent_tables(ps, rng, n=4_000_000):
    """{ν: {p: r_G 在 RGRID 上的值}}。"""
    Z1, Z2 = rng.standard_normal((2, n))
    out = {}
    for nu in NUS:
        if np.isinf(nu):
            out[nu] = {p: RGRID.copy() for p in ps}
            continue
        s = np.sqrt(rng.chisquare(nu, n) / nu)
        X1 = Z1 / s
        q = {p: tdist.ppf(1 - p, nu) for p in ps}
        tab = {p: np.empty(len(RGRID)) for p in ps}
        for k, r in enumerate(RGRID):
            X2 = (r * Z1 + np.sqrt(1 - r * r) * Z2) / s
            for p in ps:
                tab[p][k] = gauss_apparent(np.mean((X1 > q[p]) & (X2 > q[p])), p)
        out[nu] = tab
        print(f"  ν = {nu:g} 表观相关表完成", flush=True)
    return out


def fit_nu(region, tables):
    """返回 {ν: (SSE, {d: r_true})}。"""
    rows = SCAN[region]
    res = {}
    for nu, tab in tables.items():
        sse, rt = 0.0, {}
        for j, d in enumerate(DISTS):
            obs = np.array([r[1 + j] for r in rows])
            pred = np.stack([tab[r[0]] + bias(r[0], d) for r in rows])     # (3, len(RGRID))
            e = ((pred - obs[:, None]) ** 2).sum(0)
            k = int(np.argmin(e))
            sse += e[k]
            rt[d] = RGRID[k]
        res[nu] = (sse, rt)
    return res


def losses_t(S, C, G, W, nu):
    Z = (m69.chol(C) @ G).T
    if np.isinf(nu):
        return (Z > norm.ppf(1 - S["p"])[None]).astype(float) * S["psiH"]
    Z = Z / np.sqrt(W / nu)[:, None]
    return (Z > tdist.ppf(1 - S["p"], nu)[None]).astype(float) * S["psiH"]


def matched(C, tab_p):
    """把高斯表观相关 C 换成 t copula 的真实相关（在主口径 p 下联合超越概率相同）。"""
    Ct = np.interp(C, np.maximum.accumulate(tab_p), RGRID)       # 蒙特卡洛噪声可能造成微小的非单调
    np.fill_diagonal(Ct, 1.0)
    return Ct


def solve(S, loss):
    mc = m66.min_cvar_lp(loss, S["b"], S["cap"], S["B_E"], m66.BETA)
    return m66.solve_osqp(loss, S["b"], S["cost"], S["cap"], S["B_E"], m66.BETA, 1.20 * mc["cvar"])


def main():
    rng = np.random.default_rng(79)
    ps = sorted({r[0] for v in SCAN.values() for r in v} | set(MAIN_P.values()))
    tables = apparent_tables(ps, rng)
    L = ["=" * 78, "79 — 尾部相依的敏感性：t copula 替换高斯 copula", "=" * 78, "",
         "一　由阈值扫描估 t copula 的自由度 ν（误差平方和越小越好；ν = ∞ 即高斯）",
         f"{'大区':6s} " + " ".join(f"{('∞' if np.isinf(n) else f'{n:g}'):>7s}" for n in NUS) + f" │ {'ν̂':>4s} {'高斯/最优':>8s}  真实相关@20/100/500"]
    nu_hat = {}
    for reg in SCAN:
        res = fit_nu(reg, tables)
        best = min(res, key=lambda n: res[n][0])
        nu_hat[reg] = best
        L.append(f"{reg:6s} " + " ".join(f"{res[n][0]:7.4f}" for n in NUS)
                 + f" │ {('∞' if np.isinf(best) else f'{best:g}'):>4s} {res[np.inf][0] / res[best][0]:8.1f}  "
                 + "/".join(f"{res[best][1][d]:.2f}" for d in DISTS))
        print(L[-1], flush=True)
    L.append("  例：t(ν) 与高斯在 p = 0.045 下的表观相关，真实相关 0.30 时："
             + "，".join(f"ν={n:g} → {np.interp(0.30, RGRID, tables[n][0.045]):.2f}" for n in (3.0, 5.0, 10.0)))
    L.append("")

    S = m69.setup()
    G = rng.standard_normal((S["M"], m66.K))
    W = {nu: rng.chisquare(nu, m66.K) for nu in NUS if not np.isinf(nu)}
    W[np.inf] = None
    hdr = (f"  {'情形':28s} {'状态':>7s} {'平均ρ':>6s}" + "".join(f" {'β=' + format(b, '.2f'):>7s}" for b in m69.BETAS)
           + f" {'Φ*/E[L] .10':>11s} {'.05':>5s}")
    L += ["二　组合算例（24×24，16 km；比值 = 交付降温均值 / 其 (1−β) 分位数 = α^risk/α）"]
    for reg in ("欧洲", "大洋洲"):
        CG = m66.corr_of(S["xy"], m69.latent(reg))
        nh = nu_hat[reg]
        cases = [("高斯", np.inf, CG)]
        if not np.isinf(nh):
            cases.append((f"t(ν̂={nh:g})，匹配", nh, matched(CG, tables[nh][MAIN_P[reg]])))
            cases.append((f"t(ν̂={nh:g})，不匹配（上限）", nh, CG))
        if reg == "欧洲":
            for nu in (10.0, 5.0, 3.0):
                if nu != nh:
                    cases.append((f"t(ν={nu:g})，匹配", nu, matched(CG, tables[nu][MAIN_P[reg]])))
        L += [f"  {reg}（67 潜在两尺度拟合；主口径 p = {MAIN_P[reg]}）", hdr]
        uG = None
        for nm, nu, C in cases:
            loss = losses_t(S, C, G, W[nu], nu)
            r = solve(S, loss)
            if uG is None:
                uG = r["u"]
            s = m69.stats(S, r["u"], loss, C)
            L.append(f"  {nm:28s} {r['status']:>7s} {s['rho_mean']:6.3f}" + "".join(f" {s[f'r{b}']:7.2f}" for b in m69.BETAS)
                     + f" {s['phi10']:11.2f} {s['phi05']:5.2f}")
            print(L[-1], flush=True)
            if nu == nh and "匹配" in nm and "不" not in nm:
                s2 = m69.stats(S, uG, loss, C)
                L.append(f"  {'  部署固定为高斯最优解':26s} {'—':>7s} {s2['rho_mean']:6.3f}" + "".join(f" {s2[f'r{b}']:7.2f}" for b in m69.BETAS)
                         + f" {s2['phi10']:11.2f} {s2['phi05']:5.2f}")
        L.append("")
    L += ["读法",
          "  · 「匹配」的 t copula 与高斯在主口径事件（≥ 1% 树冠）的同时发生频率上一致，差别只来自更极端处的尾部相依",
          "  · ν 的估计只用了三个阈值、三个距离段，且依赖 67 的偏差模拟；作为量级判断，不作精确估计",
          "  · 多元 t 用一个共同尺度因子，远处格点也有尾部相依；实际的尾部相依可能随距离衰减，此时影响介于高斯与本表之间"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
