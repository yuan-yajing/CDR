"""81 — 年度事件的相关能否代替百年逆转的相关（方案 §3.1 的潜在场 vs 我们的估计）。

问题
----
方案的潜在场 Z(s) 在整个核算期（百年）只抽一次：逆转 = 1{T < T_H}，项目间的相关是这个百年尺度的相关。
我们（脚本 60/67/70/74/76/77）估的是年度事件的同步性。两者只在一种情形下相同：各年的共同冲击
完全持续（今年同步受灾的地方，以后年年也一起受灾）。若各年的共同冲击相互独立，百年里会平均掉，
百年尺度的相关远低于年度相关；若有多年持续（年代际气候、趋势），介于两者之间。

一　模拟（与 69 同设定：24×24、16 km、百年逆转概率 0.10 → 0.50，欧洲潜在两尺度相关作为年度相关）
  年度潜在场 Y_t = φ·Y_{t−1} + √(1−φ²)·η_t，η_t 的空间相关 = 年度相关 C；
  格点 i 在百年内逆转 ⇔ max_{t≤100} Y_it > z_i，z_i 取使逆转概率恰为 p100_i 的值（按 φ 用单格点模拟标定），
  所以各情形的边际逆转概率相同，只有相关的时间结构不同。φ = 1 即方案现在的做法（年度相关直接当百年相关）。
  报：均匀部署下的补偿比（β = 0.95 / 0.99）、押金 Φ*/E[L]、总损失变异系数、百年逆转指示变量的平均两两相关
二　数据中共同冲击的持续性：各区域年度共同冲击序列（标准化距平的格点平均，或区域总量的对数）的
  一阶自相关与方差比 VR(k) = Var(k 年均值) / (Var(年值)/k)；VR > 1 表示多年持续，= 1 表示各年独立
  序列：GFC 自然扰动（2001–2022，各大区）、GFED5 林地过火（2001–2020）、加州 CAL FIRE（1950–2024）、
        澳洲 GA 林地（1990–2023）
"""
import importlib.util as ilu
import numpy as np
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m66 = _load("m66", "66_two_scale_portfolio.py")
m69 = _load("m69", "69_latent_remark_numbers.py")
SUMMARY = "out/summary_81.txt"
H = 100
K = 3000
PHIS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.99, 1.0)


def max_quantiles(phi, probs, rng, n=200_000):
    """单格点 AR(1)（单位方差）百年最大值的分位数：P(max > z) = p100。"""
    if phi >= 1.0:
        return norm.ppf(1 - probs)
    y = rng.standard_normal(n)
    m = y.copy()
    s = np.sqrt(1 - phi * phi)
    for _ in range(H - 1):
        y = phi * y + s * rng.standard_normal(n)
        np.maximum(m, y, out=m)
    return np.quantile(m, 1 - probs)


def simulate(S, C, phi, rng):
    """返回 (K, M) 的百年逆转指示。"""
    Lc = m69.chol(C)
    p = S["p"]
    z = max_quantiles(phi, p, rng)
    M = len(p)
    y = (Lc @ rng.standard_normal((M, K))).T
    if phi >= 1.0:
        return (y > z[None]).astype(float)
    m = y.copy()
    s = np.sqrt(1 - phi * phi)
    for _ in range(H - 1):
        y = phi * y + s * (Lc @ rng.standard_normal((M, K))).T
        np.maximum(m, y, out=m)
    return (m > z[None]).astype(float)


def persistence(a):
    """一阶自相关（原始、去线性趋势）与重叠窗口方差比 VR(2)、VR(5)。"""
    a = np.asarray(a, float)
    t = np.arange(len(a)) - (len(a) - 1) / 2
    d = a - a.mean() - t * (t @ (a - a.mean())) / (t @ t)
    r1 = lambda x: np.corrcoef(x[:-1], x[1:])[0, 1]
    def vr(x, k):
        s = np.convolve(x - x.mean(), np.ones(k), "valid")
        return s.var(ddof=1) / (k * x.var(ddof=1))
    return r1(a), r1(d), vr(d, 2), vr(d, 5), len(a)


def series():
    out = {}
    m59 = _load("m59", "59_global_correlation.py")
    rate, lat, lon, bio, forest, area = m59.load(2)
    la2 = np.repeat(lat[:, None], len(lon), 1)
    lo2 = np.repeat(lon[None, :], len(lat), 0)
    for cn, f in m59.CONTINENTS.items():
        r = rate[:, f(lo2, la2) & forest]
        r = r[:, np.isfinite(r).all(0) & (r.std(0) > 0)]
        z = (r - r.mean(0)) / r.std(0)
        out[f"GFC 自然扰动 {cn}（2001–2022）"] = z.mean(1)
    g = np.load("out/wu/gfed5_forest_annual.npz")
    glat = 89.875 - 0.25 * np.arange(720)
    glon = -179.875 + 0.25 * np.arange(1440)
    gla, glo = np.repeat(glat[:, None], 1440, 1), np.repeat(glon[None, :], 720, 0)
    for cn, f in m59.CONTINENTS.items():
        tot = g["forest"][:, f(glo, gla)].sum(1)
        out[f"GFED5 林地过火 {cn}（2001–2020）"] = np.log(np.maximum(tot, 1e-6))
    m34 = _load("m34", "34_g10_retro.py")
    d, _ = m34.read_dbf(m34.DBF, {"YEAR_", "GIS_ACRES"})
    yrs = np.array([int(float(v)) if v.replace(".", "", 1).isdigit() else -1 for v in d["YEAR_"]])
    ac = np.array([float(v) if v else np.nan for v in d["GIS_ACRES"]], float)
    ca = np.array([np.nansum(ac[yrs == y]) for y in range(1950, 2025)])
    ca = np.maximum(ca, 1.0)
    out["加州 CAL FIRE（1950–2024）"] = np.log(ca)
    out["加州 CAL FIRE（2000–2024）"] = np.log(ca[50:])
    m80 = _load("m80", "80_au_validation.py")
    frac, years, *_r, forest_au, land = m80.au_forest_cells()
    lf = (frac[:, forest_au] * 256.0).sum(1)[years <= 2023]
    out["澳洲 GA 林地（1990–2023）"] = np.log(lf)
    out["澳洲 GA 林地（2000–2023）"] = np.log(lf[10:])
    return out


def main():
    rng = np.random.default_rng(81)
    S = m69.setup()
    C = m66.corr_of(S["xy"], m69.latent("欧洲"))
    u = np.ones(S["M"])
    L = ["=" * 78, "81 — 年度事件的相关能否代替百年逆转的相关", "=" * 78, "",
         "一　模拟：年度潜在场 AR(1)，持续系数 φ；边际百年逆转概率各情形相同（0.10 → 0.50）；均匀部署",
         "    年度相关 = 欧洲潜在两尺度拟合（67），格点平均 0.229；φ = 1 即方案现在的做法",
         f"  {'φ':>5s} {'e 折时间(年)':>11s} {'百年指示变量平均相关':>18s} {'损失CV':>7s} {'β=0.95':>7s} {'β=0.99':>7s} {'Φ*/E[L] .10':>11s} {'.05':>5s}"]
    for phi in PHIS:
        I = simulate(S, C, phi, rng)
        loss = I * S["psiH"]
        s = m69.stats(S, u, loss, C)
        cc = np.corrcoef(I.T)
        rbar = cc[~np.eye(len(cc), dtype=bool)].mean()
        La = loss @ u
        ef = "∞" if phi >= 1 else ("0" if phi == 0 else f"{-1 / np.log(phi):.0f}")
        L.append(f"  {phi:5.2f} {ef:>11s} {rbar:18.3f} {La.std() / La.mean():7.3f} {s['r0.95']:7.2f} {s['r0.99']:7.2f}"
                 f" {s['phi10']:11.2f} {s['phi05']:5.2f}")
        print(L[-1], flush=True)
    L += ["", "二　数据中共同冲击的持续性（一阶自相关 r1 原始 / 去趋势；方差比 VR 用去趋势序列；n 年的 r1 标准误约 1/√n）",
          f"  {'序列':34s} {'n':>3s} {'r1':>6s} {'r1去趋势':>8s} {'VR(2)':>6s} {'VR(5)':>6s}"]
    for nm, a in series().items():
        r1, r1d, v2, v5, n = persistence(a)
        L.append(f"  {nm:34s} {n:3d} {r1:+6.2f} {r1d:+8.2f} {v2:6.2f} {v5:6.2f}")
        print(L[-1], flush=True)
    L += ["",
          "读法",
          "  · 若数据的 r1 接近 0、VR 接近 1，共同冲击逐年独立，对应模拟中的 φ ≈ 0：百年尺度的相关远低于年度相关，",
          "    把年度相关直接当百年相关（φ = 1）会高估组合风险；趋势或年代际变化会让实际情形偏向 φ 较大的一侧",
          "  · 20 年左右的记录估不出年代际持续性：VR(5) 只有约 4 个独立窗口；加州 1950 年后的记录不完整，长序列的持续性部分来自记录增长",
          "  · 气候变化造成的区域共同上升，在给定情景下是确定的趋势，不进入相关；跨模式、跨情景的不确定性才进入"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
