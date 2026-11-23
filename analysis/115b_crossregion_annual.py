"""115b — 多区域组合的输入二：大区之间年度扰动的潜在相关（遥相关）。

数据：全球林地自然扰动记录（1/6°，2001–2022，事件 = 当年损失 ≥ 树冠 1%，与 67 同口径）
方法：每对大区各随机抽 3000 个格点，组成 A × B 的跨区点对（全部相距 > 2000 km），用脚本 67 的四分相关反解：
      全部跨区点对的平均共现 → 一个潜在相关；不做距离分箱
对照：同一大区内相距 2000–4000 km 的点对（同一方法），及同一方法在独立模拟场上的结果（零相关的估计偏差）
另给各大区年事件频率序列之间的皮尔逊相关（观测尺度，22 年）
输出：out/wu/crossregion_annual.npz，out/summary_115b.txt
"""
import importlib.util as ilu
import numpy as np
from scipy.optimize import brentq


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m67 = _load("m67", "67_latent_two_scale.py")
m59 = m67.m59
REG = ("北美", "欧洲", "北亚", "南美", "大洋洲")
OUT = "out/wu/crossregion_annual.npz"
SUMMARY = "out/summary_115b.txt"
rng = np.random.default_rng(115)


def pooled_latent(Ea, Eb):
    """Ea (T, na)、Eb (T, nb)：两组格点的事件矩阵；全部 a × b 点对的平均共现反解潜在相关（Hermite 展开，同 67）。"""
    T = Ea.shape[0]
    pa, pb = Ea.mean(0), Eb.mean(0)
    Aa, Ab = m67.coef_table(pa), m67.coef_table(pb)
    cov = ((Ea.T @ Eb) / T - np.outer(pa, pb)) * T / (T - 1)
    c = cov.mean()
    Abar = np.outer(Aa.mean(0), np.ones(1)).ravel() * Ab.mean(0)        # 点对平均的系数 = 两组平均系数之积（a、b 独立抽取）
    f = lambda r: float(np.polyval(np.r_[Abar[::-1], 0.0], r)) - c
    return brentq(f, -0.5, 0.97, xtol=1e-6) if f(-0.5) < 0 < f(0.97) else np.nan


def main():
    rate, lat, lon, bio, forest, area = m59.load(2)
    E, LL = {}, {}
    for r in REG:
        e, la, lo = m67.region_data(r, rate, lat, lon, forest, m67.THR_MAIN)
        k = rng.choice(e.shape[1], min(3000, e.shape[1]), replace=False)
        E[r], LL[r] = e[:, k], (la[k], lo[k])
    n = len(REG)
    R = np.full((n, n), np.nan)
    Ro = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i + 1, n):
            R[i, j] = R[j, i] = pooled_latent(E[REG[i]], E[REG[j]])
            Ro[i, j] = Ro[j, i] = np.corrcoef(E[REG[i]].mean(1), E[REG[j]].mean(1))[0, 1]
    # 零相关下的估计偏差：两组独立模拟的伯努利场，边际同实测
    null = []
    for _ in range(20):
        a = (rng.random(E["北美"].shape) < E["北美"].mean(0)).astype(float)
        b = (rng.random(E["欧洲"].shape) < E["欧洲"].mean(0)).astype(float)
        null.append(pooled_latent(a, b))
    # 同区远距离对照
    far = {}
    for r in REG:
        la, lo = LL[r]
        P = m59.xyz(la, lo)
        I = rng.integers(0, len(la), 200_000)
        J = rng.integers(0, len(la), 200_000)
        d = 2 * 6371 * np.arcsin(np.clip(np.linalg.norm(P[I] - P[J], axis=1) / 2, 0, 1))
        s = (d > 2000) & (d < 4000)
        if s.sum() > 1000:
            e = E[r]
            T = e.shape[0]
            p = e.mean(0)
            A = m67.coef_table(p)
            cov = ((e[:, I[s]] * e[:, J[s]]).mean(0) - p[I[s]] * p[J[s]]) * T / (T - 1)
            Abar = (A[I[s]] * A[J[s]]).mean(0)
            f = lambda x: float(np.polyval(np.r_[Abar[::-1], 0.0], x)) - cov.mean()
            far[r] = brentq(f, -0.5, 0.97) if f(-0.5) < 0 < f(0.97) else np.nan
    np.savez(OUT, regions=np.array(REG), latent=R, observed=Ro)
    L = ["=" * 78, "115b — 大区之间年度扰动的潜在相关（事件 = 当年损失 ≥ 树冠 1%，每区 3000 格点，2001–2022）", "=" * 78, "",
         "  跨大区潜在相关（四分相关反解，全部跨区点对合并）：", "        " + " ".join(f"{r:>6s}" for r in REG)]
    for i, r in enumerate(REG):
        L.append(f"  {r:6s} " + " ".join("     —" if i == j else f"{R[i, j]:6.3f}" for j in range(n)))
    L += ["", "  大区年事件频率序列的皮尔逊相关（观测尺度，22 年，标准误约 0.2）：", "        " + " ".join(f"{r:>6s}" for r in REG)]
    for i, r in enumerate(REG):
        L.append(f"  {r:6s} " + " ".join("     —" if i == j else f"{Ro[i, j]:+6.2f}" for j in range(n)))
    off = R[~np.eye(n, dtype=bool)]
    L += ["", f"  跨区潜在相关：平均 {np.nanmean(off):+.3f}，范围 [{np.nanmin(off):+.3f}, {np.nanmax(off):+.3f}]；"
              f"独立模拟场的估计 {np.mean(null):+.3f} ± {np.std(null):.3f}（零相关时的偏差与噪声）",
          "  同区内相距 2000–4000 km 的点对：" + "，".join(f"{r} {v:+.3f}" for r, v in far.items()),
          "", "读法",
          "  · 跨区潜在相关接近零时，大陆之间的同步主要来自共同的气候响应偏差（115a 的 κ），而不是同一年的天气遥相关",
          "  · 22 年里少数极端年份（如 2019–2021）可以让大区序列表现出相关，但不足以在格点尺度上形成同步"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
