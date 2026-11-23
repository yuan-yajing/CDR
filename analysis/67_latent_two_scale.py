"""67 — 潜在尺度的两尺度相关：由逐年扰动事件的共现频率反解高斯 copula 相关，再重算组合。

为什么
------
66 把观测到的逐年扰动率相关直接当作潜在高斯场的相关。方案定义 latent-field 的相关对象是
潜在场 Z，逆转指示 = 1{Z > 阈值}；指示变量的相关小于潜在相关，所以 66 偏保守。

做法（方案 §4.2「相关在潜在场上估计，而非指示变量」）
--------------------------------------------------
  事件     E_i(t) = 1{格点 i 第 t 年有自然扰动}，1/6°（约 16 km），2001–2022，GFC × GFW（脚本 58）
  边际     p_i = 22 年中的事件频率；只用 0 < p_i < 1 的格点
  共现     对距离段 b 内的点对，经验协方差 c̄_b = mean(p̂_ij − p̂_i p̂_j) × T/(T−1)
  反解     高斯 copula 下 Cov(E_i, E_j) = φ(h_i)φ(h_j) Σ_{n≥1} ρ^n/n! He_{n−1}(h_i) He_{n−1}(h_j)，
           h = Φ⁻¹(1 − p)（四分相关级数）。段内各点对的级数系数先求平均，再对 ρ 解
           Σ_n ρ^n Ā_n = c̄_b，得该段的潜在相关 ρL(d_b)。这样边际不等的点对也能合并
  拟合     两尺度 ρL(d) = a1 e^(−d/ℓ1) + a2 e^(−d/ℓ2)（与脚本 60 同一拟合函数）
  检验     换事件定义「扰动面积 ≥ 格点 1%」再反解一次；高斯 copula 成立时两条 ρL(d) 应接近
然后用拟合出的潜在两尺度相关重跑 66 的组合算例（同设定、同三种覆盖范围）。
"""
import os
import numpy as np
import pandas as pd
import importlib.util as ilu
from scipy.stats import norm
from scipy.optimize import brentq


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m59 = _load("m59", "59_global_correlation.py")
m60 = _load("m60", "60_two_scale_fit.py")
SUMMARY = "out/summary_67.txt"
TABLE = "out/wu/latent_two_scale.csv"
REGIONS = ("北美", "欧洲", "北亚", "南美", "大洋洲")
NTERM = 60
RHO_MAX = 0.97


def hermite_table(h, n):
    """概率论 Hermite 多项式 He_0..He_{n-1}，逐列，形状 (len(h), n)。"""
    H = np.empty((len(h), n))
    H[:, 0] = 1.0
    if n > 1:
        H[:, 1] = h
    for k in range(2, n):
        H[:, k] = h * H[:, k - 1] - (k - 1) * H[:, k - 2]
    return H


def coef_table(p):
    """每个格点的 φ(h)·He_{n−1}(h)/√n!，使点对系数 = 两者乘积；h = Φ⁻¹(1 − p)。"""
    h = norm.ppf(1 - p)
    H = hermite_table(h, NTERM)
    from scipy.special import gammaln
    sc = np.exp(-0.5 * gammaln(np.arange(1, NTERM + 1) + 1))      # 1/√n!
    return norm.pdf(h)[:, None] * H * sc[None, :]


def binned_latent(E, la, lo):
    """E: (T, M) 0/1。返回 lag、ρL、se、点对数，以及观测尺度的指示变量相关（对照）。"""
    keep = (E.mean(0) > 0) & (E.mean(0) < 1)                    # p̂ = 0 或 1 时阈值无定义
    E, la, lo = E[:, keep], la[keep], lo[keep]
    T, M = E.shape
    p = E.mean(0)
    A = coef_table(p)                                           # (M, NTERM)
    I, J, D = m60.sample_pairs(la, lo)
    cov = ((E[:, I] * E[:, J]).mean(0) - p[I] * p[J]) * T / (T - 1)
    sd = np.sqrt(p * (1 - p) * T / (T - 1))
    idx = np.digitize(D, m60.EDGES) - 1
    rows = []
    for b in range(len(m60.EDGES) - 1):
        s = idx == b
        n = int(s.sum())
        if n < 300:
            continue
        Abar = (A[I[s]] * A[J[s]]).mean(0)                     # Σ_n ρ^n Abar_n = 模型协方差均值
        c = cov[s].mean()
        f = lambda r: float(np.polyval(np.r_[Abar[::-1], 0.0], r)) - c
        lo_, hi_ = -0.5, RHO_MAX
        if f(hi_) < 0:
            rl = RHO_MAX
        elif f(lo_) > 0:
            rl = lo_
        else:
            rl = brentq(f, lo_, hi_, xtol=1e-6)
        dfd = float(np.polyval(np.polyder(np.r_[Abar[::-1], 0.0]), rl))
        se = cov[s].std(ddof=1) / np.sqrt(n) / max(dfd, 1e-12)
        rind = float((cov[s] / (sd[I[s]] * sd[J[s]])).mean())   # 指示变量相关（观测尺度）
        rows.append((np.exp(np.mean(np.log(D[s]))), rl, se, n, rind))
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3].astype(int), a[:, 4]


def selftest():
    """已知潜在相关的模拟场上检验反解：T = 22 年、边际 p 0.02–0.30 不等。"""
    rng = np.random.default_rng(1)
    M, T = 2500, 22
    la = rng.uniform(40, 48, M)
    lo = rng.uniform(-100, -88, M)
    P = m59.xyz(la, lo)
    d = 2 * 6371 * np.arcsin(np.clip(np.linalg.norm(P[:, None] - P[None], axis=-1) / 2, 0, 1))
    C = 0.30 * np.exp(-d / 40) + 0.10 * np.exp(-d / 400)
    np.fill_diagonal(C, 1.0)
    L = np.linalg.cholesky(C + 1e-9 * np.eye(M))
    p = rng.uniform(0.02, 0.30, M)
    Z = (L @ rng.standard_normal((M, T))).T
    E = (Z > norm.ppf(1 - p)[None]).astype(float)
    lag, rl, se, n, rind = binned_latent(E, la, lo)
    true = 0.30 * np.exp(-lag / 40) + 0.10 * np.exp(-lag / 400)
    ok = lag < 900
    return lag[ok], rl[ok], true[ok], rind[ok]


def region_data(cn, rate, lat, lon, forest, thr):
    la2 = np.repeat(lat[:, None], len(lon), 1)
    lo2 = np.repeat(lon[None, :], len(lat), 0)
    mk = m59.CONTINENTS[cn](lo2, la2) & forest
    r = rate[:, mk]
    E = (r > thr).astype(float)
    ok = np.isfinite(r).all(0) & (E.mean(0) > 0) & (E.mean(0) < 1)
    return E[:, ok], la2[mk][ok], lo2[mk][ok]




THR_MAIN = 0.01          # 主口径：当年扰动面积 ≥ 树冠面积的 1%（16 km 项目尺度上有实质损失）
N_SIM = 2500             # 偏差校正用的模拟格点数（Cholesky 的规模）


def two_scale(d, f):
    return f["a1"] * np.exp(-d / f["l1"]) + f["a2"] * np.exp(-d / f["l2"])


def sim_bias(f, la, lo, p, T, rng, reps=2):
    """在真实格点位置（随机抽 N_SIM 个）与真实边际上模拟，返回各距离段 估计 − 真值。

    自检显示：事件越稀少（p 越小），四分相关反解越偏高（p = 0.045 时 20 km 处偏 +0.12），
    原因是 22 年里只有一两次事件、边际 p̂ 本身也是估出来的。用拟合参数模拟同样的估计过程，
    得到这一偏差，再从实测中扣掉（一步间接推断）。"""
    out = []
    for _ in range(reps):
        k = rng.choice(len(la), min(N_SIM, len(la)), replace=False)
        P = m59.xyz(la[k], lo[k])
        d = 2 * 6371 * np.arcsin(np.clip(np.linalg.norm(P[:, None] - P[None], axis=-1) / 2, 0, 1))
        C = two_scale(d, f)
        np.fill_diagonal(C, 1.0)
        w, V = np.linalg.eigh(C)                                   # 拟合出的函数不保证正定，截负特征值
        Lc = V * np.sqrt(np.clip(w, 1e-10, None))
        Z = (Lc @ rng.standard_normal((len(k), T))).T
        E = (Z > norm.ppf(1 - p[k])[None]).astype(float)
        lg, rl, se, n, ri = binned_latent(E, la[k], lo[k])
        out.append((lg, rl - two_scale(lg, f)))
    lg = out[0][0]
    return lg, np.mean([np.interp(np.log(lg), np.log(o[0]), o[1]) for o in out], axis=0)


def fit_ts(lag, rl, se):
    f2 = m60.fit(lag, rl, np.maximum(se, 1e-4), "two")
    f1 = m60.fit(lag, rl, np.maximum(se, 1e-4), "one")
    a1, l1, a2, l2 = f2["th"]
    return dict(a1=a1, l1=l1, a2=a2, l2=l2), f1["aic"] - f2["aic"]


def main():
    rng = np.random.default_rng(67)
    L = ["=" * 78, "67 — 潜在尺度的两尺度相关（四分相关反解 + 偏差校正）与组合重算", "=" * 78, ""]
    rate, lat, lon, bio, forest, area = m59.load(2)
    la2 = np.repeat(lat[:, None], len(lon), 1)
    lo2 = np.repeat(lon[None, :], len(lat), 0)
    at = lambda lg, v, d0: v[np.argmin(np.abs(np.log(lg / d0)))]

    # 一　事件阈值扫描（固定格点集）：高斯 copula 下潜在相关应与阈值无关
    L += ["一　阈值扫描：同一批格点、不同事件阈值反解出的 ρL（高斯 copula 下应与阈值无关）",
          "    格点集：≥ 5% 阈值下至少一年有事件、≥ 0.1% 阈值下并非每年都有事件",
          f"{'大区':6s} {'阈值':>6s} {'格点':>6s} {'p中位':>6s}  {'ρL@20':>6s} {'@100':>6s} {'@500':>6s} {'@2000':>6s}"]
    for cn in REGIONS:
        mk = m59.CONTINENTS[cn](lo2, la2) & forest
        r = rate[:, mk]
        base = np.isfinite(r).all(0) & ((r > 0.05).mean(0) > 0) & ((r > 0.001).mean(0) < 1)
        r, la, lo = r[:, base], la2[mk][base], lo2[mk][base]
        for thr in (0.001, 0.01, 0.05):
            E = (r > thr).astype(float)
            lg, rl, se, n, ri = binned_latent(E, la, lo)
            L.append(f"{cn:6s} {thr:6.3f} {r.shape[1]:6d} {np.median(E.mean(0)):6.3f}  {at(lg, rl, 20):6.3f}"
                     f" {at(lg, rl, 100):6.3f} {at(lg, rl, 500):6.3f} {at(lg, rl, 2000):6.3f}")
        print(L[-1], flush=True)
    L += ["  高斯 copula 下的估计偏差（模拟，真值 0.366 / 0.108 / 0.032）：p = 0.30 → 0.403 / 0.133 / 0.054；"
          "p = 0.09 → 0.453 / 0.140 / 0.054；p = 0.045 → 0.491 / 0.163 / 0.057",
          "  实测随阈值的上升若明显大于这一偏差，就是尾部相依：大扰动比小扰动在空间上更同步", ""]

    # 二　主口径：≥ 1% 阈值，反解 → 两尺度拟合 → 模拟偏差校正 → 重新拟合
    L += [f"二　主口径（事件 = 当年扰动 ≥ 树冠 {THR_MAIN:.0%}），两尺度拟合：原始 → 偏差校正后",
          f"{'大区':6s} {'格点':>6s} {'p中位':>6s}   {'原始 a1':>7s} {'ℓ1':>6s} {'a2':>6s} {'ℓ2':>6s}   "
          f"{'校正 a1':>7s} {'ℓ1':>6s} {'a2':>6s} {'ℓ2':>6s} {'块金':>5s} {'ΔAIC':>6s}   ρL校正@20/100/500"]
    fits, rows = {}, []
    for cn in REGIONS:
        E, la, lo = region_data(cn, rate, lat, lon, forest, THR_MAIN)
        p = E.mean(0)
        lg, rl, se, n, ri = binned_latent(E, la, lo)
        f0, _ = fit_ts(lg, rl, se)
        blg, bias = sim_bias(f0, la, lo, p, E.shape[0], rng)
        rlc = rl - np.interp(np.log(lg), np.log(blg), bias)
        f1, daic = fit_ts(lg, rlc, se)
        fits[cn] = f1
        rows.append(dict(continent=cn, M=E.shape[1], p_med=float(np.median(p)), **{f"raw_{k}": v for k, v in f0.items()},
                         **f1, nugget=1 - f1["a1"] - f1["a2"], dAIC=daic,
                         **{f"rhoL_raw_{d0}": at(lg, rl, d0) for d0 in (20, 100, 500, 2000)},
                         **{f"rhoL_cor_{d0}": at(lg, rlc, d0) for d0 in (20, 100, 500, 2000)}))
        r = rows[-1]
        L.append(f"{cn:6s} {r['M']:6d} {r['p_med']:6.3f}   {f0['a1']:7.3f} {f0['l1']:6.1f} {f0['a2']:6.3f} {f0['l2']:6.0f}   "
                 f"{f1['a1']:7.3f} {f1['l1']:6.1f} {f1['a2']:6.3f} {f1['l2']:6.0f} {r['nugget']*100:4.0f}% {daic:6.1f}   "
                 f"{r['rhoL_cor_20']:.3f}/{r['rhoL_cor_100']:.3f}/{r['rhoL_cor_500']:.3f}")
        print(L[-1], flush=True)
    pd.DataFrame(rows).to_csv(TABLE, index=False, encoding="utf-8-sig")

    # 三　组合算例
    m66 = _load("m66", "66_two_scale_portfolio.py")
    L += ["", "三　组合算例（与 66 同设定），相关换成潜在尺度（偏差校正后）的两尺度拟合"]
    prow = []
    for cn in ("北美", "欧洲", "大洋洲"):
        cfg = dict(kind="two", **fits[cn])
        for side in (12, 24, 48):
            r = m66.run(cfg, side)
            r.update(config=cn, km=side * m66.CELL)
            prow.append(r)
            print(f"  {cn} {side}×{side} {r['status']} 溢价@.95 {r['prem_0.95']:.3f} Φ* {r['phi_0.1']:.2f}", flush=True)
    L.append(f"{'大区':6s} {'边长km':>6s} {'平均ρ':>6s} {'邻格ρ':>6s} {'M_eff':>6s} {'溢价β=.90':>9s} {'.95':>6s} {'.99':>6s}"
             f" {'Φ*/E[L] c=.10':>13s} {'c=.05':>6s}")
    for r in prow:
        L.append(f"{r['config']:6s} {r['km']:6.0f} {r['rho_mean']:6.3f} {r['rho_nn']:6.3f} {r['meff']:6.1f}"
                 f" {r['prem_0.9']:9.3f} {r['prem_0.95']:6.3f} {r['prem_0.99']:6.3f} {r['phi_0.1']:13.2f}"
                 f" {r['phi_0.05']:6.2f}   {r['status']}")
    pd.DataFrame(prow).to_csv("out/latent_two_scale_portfolio.csv", index=False, encoding="utf-8-sig")
    L += ["", "对照（384 km）：66 观测尺度 北美 1.170 / 1.41，欧洲 1.190 / 1.44，大洋洲 1.394 / 1.68；"
          "旧设定 1.674 / 1.75（溢价 β=0.95 / Φ*/E[L] c=0.10）",
          "读法：66 把指示变量尺度的相关当潜在相关，偏低；本表为潜在尺度、已扣估计偏差，",
          "但仍是高斯 copula——第一节的阈值依赖说明真实尾部相依更强，极端分位上本表仍可能偏低"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
