"""92 — INLA 联合估计（脚本 91）隐含的年度潜在相关 vs 同一批格点上的四分相关反解（脚本 67 的方法），方案 §4.2 的检验。

INLA 模型：probit(P(E_it)) = β0 + β·X_it + y_t + u_i + v_it，潜在变量 Y_it = 线性预测 + ε，ε ~ N(0, 1)
  u_i 是持续的空间差异，属于边际（危险率的空间随机效应），不进入年际共现；
  同一年两格点的潜在相关（以各自边际为条件）：
    ρ(d) = [σ_y² + σ_v²·M(d) + Cov(βX_i, βX_j)] / [σ_y² + σ_v² + Var(βX) + 1]
  M(d) 为 Matérn（ν = 1）：M(d) = κd·K₁(κd)，κ = √8 / 实用范围；Cov(βX) 用数据中 FWI、SM 距平的实际协方差
四分相关：同一批 1,803 个格点、同一事件（≥ 树冠 1%），按距离段反解，扣模拟偏差（T = 22）
"""
import importlib.util as ilu
import numpy as np
import pandas as pd
from scipy.special import kv


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m67 = _load("m67", "67_latent_two_scale.py")
m88 = _load("m88", "88_real_portfolio_west.py")
SUMMARY = "out/summary_92.txt"


def matern1(d, rng_km):
    k = np.sqrt(8) / rng_km
    x = np.maximum(k * d, 1e-9)
    return x * kv(1, x)


def main():
    rng = np.random.default_rng(92)
    fit = pd.read_csv("out/wu/inla_pacific_fit.csv").set_index("name")
    d = pd.read_csv("out/wu/inla_pacific.csv")
    cl = pd.read_csv("out/wu/inla_pacific_cells.csv")
    M, T = len(cl), d.year.nunique()
    E = d.event.values.reshape(T, M)
    X = np.stack([d.fwi.values.reshape(T, M), d.sm.values.reshape(T, M)], -1)
    beta = np.array([fit.loc["fwi", "mean"], fit.loc["sm", "mean"]])
    bx = X @ beta                                                     # (T, M)
    sy2 = 1 / fit.loc["Precision for year", "mean"]
    sv2 = fit.loc["Stdev for v", "mean"] ** 2
    rv = fit.loc["Range for v", "mean"]
    su = fit.loc["Stdev for u", "mean"]
    bxa = bx - bx.mean(0)
    vbx = bxa.var(0).mean()
    den = sy2 + sv2 + vbx + 1
    la, lo = cl.lat.values, cl.lon.values
    I, J, D = m67.m60.sample_pairs(la, lo)
    cbx = (bxa[:, I] * bxa[:, J]).mean(0)
    rho_pair = (sy2 + sv2 * matern1(D, rv) + cbx) / den
    lag, rl, se, n, ri = m67.binned_latent(E.astype(float), la, lo)
    f0, _ = m67.fit_ts(lag, rl, se)
    keep = (E.mean(0) > 0) & (E.mean(0) < 1)
    blg, bias = m67.sim_bias(f0, la[keep], lo[keep], E.mean(0)[keep], T, rng)
    rlc = rl - np.interp(np.log(lag), np.log(blg), bias)
    idx = np.digitize(D, m67.m60.EDGES) - 1
    inla_b = np.array([rho_pair[idx == np.digitize(x, m67.m60.EDGES) - 1].mean() for x in lag])
    L = ["=" * 78, "92 — INLA 联合估计 vs 四分相关反解（太平洋三州，1,803 格点，2001–2022，事件 = 损失 ≥ 树冠 1%）", "=" * 78, "",
         "一　INLA 后验（均值 [95% 区间]）",
         f"  FWI 效应 β1 = {fit.loc['fwi', 'mean']:+.3f} [{fit.loc['fwi', 'q025']:+.3f}, {fit.loc['fwi', 'q975']:+.3f}]（每个标准差）；"
         f"土壤水 β2 = {fit.loc['sm', 'mean']:+.3f} [{fit.loc['sm', 'q025']:+.3f}, {fit.loc['sm', 'q975']:+.3f}]",
         f"  年份效应 σ_y = {np.sqrt(sy2):.3f}；年度空间场 v：σ_v = {np.sqrt(sv2):.3f}，实用范围 {rv:.0f} km "
         f"[{fit.loc['Range for v', 'q025']:.0f}, {fit.loc['Range for v', 'q975']:.0f}]",
         f"  持续空间场 u（边际的空间随机效应）：σ_u = {su:.2f}，实用范围 {fit.loc['Range for u', 'mean']:.0f} km",
         f"  隐含年度潜在相关的分母 = σ_y² + σ_v² + Var(βX) + 1 = {sy2:.3f} + {sv2:.3f} + {vbx:.3f} + 1 = {den:.3f}", "",
         "二　年度潜在相关 ρ(d)：INLA 隐含 vs 四分相关反解（同一批格点，偏差校正后）",
         f"  {'距离 km':>8s} {'点对':>7s} {'INLA':>7s} {'四分相关':>8s} {'（未校正）':>9s}"]
    for k in range(len(lag)):
        if lag[k] > 1500:
            break
        L.append(f"  {lag[k]:8.0f} {n[k]:7d} {inla_b[k]:7.3f} {rlc[k]:8.3f} {rl[k]:9.3f}")
    ok = lag < 1500
    L += ["", f"  20–1500 km 段上两者之差：中位 {np.median(inla_b[ok] - rlc[ok]):+.3f}，绝对值中位 {np.median(np.abs(inla_b[ok] - rlc[ok])):.3f}；"
          f"对数比的中位 {np.median(np.log(np.maximum(inla_b[ok], 1e-3) / np.maximum(rlc[ok], 1e-3))):+.2f}", "",
          "读法",
          "  · INLA 的单尺度 Matérn + 年份效应 对应两尺度形式里的「短程 + 区域常数」；年份效应 σ_y² / 分母 是远距离的相关下限",
          "  · probit 链接使潜在变量的噪声方差为 1，与高斯 copula 的四分相关在同一尺度上可比",
          "  · 两者接近说明方案 §4.2 的两种估计途径给出一致的潜在相关；差距大的距离段说明单尺度 Matérn 形式不足"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
