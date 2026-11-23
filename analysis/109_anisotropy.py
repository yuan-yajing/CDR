"""109 — 方案定义 correlation 的两项扩展的检验：各向异性与非平稳（潜在尺度，四分相关反解，事件 = 当年损失 ≥ 树冠 1%）。

各向异性：同一大区、同一批点对，按点对连线的方位分组——南北向（与经线夹角 < 30°）与东西向（与纬线夹角 < 30°），
          分别做脚本 67 的分箱反解，比较 20 / 100 / 500 km 处的潜在相关
非平稳：北美分为西部（西经 100° 以西）与东部，太平洋三州单独，各自做分箱反解与两尺度拟合，比较相关与长尺度 ℓ2
未做偏差校正（同一估计器、同一事件定义，比较的是差别）；点对数不足 300 的距离段略去
输出：out/summary_109.txt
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
m60, m59 = m67.m60, m67.m59
SUMMARY = "out/summary_109.txt"
DS = (20, 100, 500)


def binned(E, la, lo, I, J, D, mask):
    T = E.shape[0]
    p = E.mean(0)
    A = m67.coef_table(p)
    I, J, D = I[mask], J[mask], D[mask]
    cov = ((E[:, I] * E[:, J]).mean(0) - p[I] * p[J]) * T / (T - 1)
    idx = np.digitize(D, m60.EDGES) - 1
    out = []
    for b in range(len(m60.EDGES) - 1):
        s = idx == b
        if s.sum() < 300:
            continue
        Abar = (A[I[s]] * A[J[s]]).mean(0)
        c = cov[s].mean()
        f = lambda r: float(np.polyval(np.r_[Abar[::-1], 0.0], r)) - c
        rl = m67.RHO_MAX if f(m67.RHO_MAX) < 0 else (-0.5 if f(-0.5) > 0 else brentq(f, -0.5, m67.RHO_MAX, xtol=1e-6))
        dfd = float(np.polyval(np.polyder(np.r_[Abar[::-1], 0.0]), rl))
        out.append((np.exp(np.mean(np.log(D[s]))), rl, cov[s].std(ddof=1) / np.sqrt(s.sum()) / max(dfd, 1e-12), int(s.sum())))
    return np.array(out)


def at(a, d0):
    if len(a) == 0:
        return np.nan
    k = np.argmin(np.abs(np.log(a[:, 0] / d0)))
    return a[k, 1] if abs(np.log(a[k, 0] / d0)) < 0.35 else np.nan


def bearing(la, lo, I, J):
    """点对连线与经线的夹角（度，0 = 南北，90 = 东西）。"""
    dy = la[J] - la[I]
    dx = (lo[J] - lo[I]) * np.cos(np.deg2rad((la[I] + la[J]) / 2))
    return np.degrees(np.arctan2(np.abs(dx), np.abs(dy)))


def main():
    rate, lat, lon, bio, forest, area = m59.load(2)
    L = ["=" * 78, "109 — 潜在相关的各向异性与非平稳（四分相关反解，未做偏差校正；事件 = 当年损失 ≥ 树冠 1%）", "=" * 78, "",
         "一　各向异性：南北向 vs 东西向点对（与坐标轴夹角 < 30°）",
         f"  {'大区':8s} │ " + " │ ".join(f"{d:>4d} km：南北 / 东西" for d in DS) + " │ 点对数（南北 / 东西）"]
    for zh in ("北美", "欧洲", "北亚", "南美", "大洋洲"):
        E, la, lo = m67.region_data(zh, rate, lat, lon, forest, m67.THR_MAIN)
        m60.rng = np.random.default_rng(109)
        I, J, D = m60.sample_pairs(la, lo)
        bdeg = bearing(la, lo, I, J)
        ns, ew = binned(E, la, lo, I, J, D, bdeg < 30), binned(E, la, lo, I, J, D, bdeg > 60)
        L.append(f"  {zh:8s} │ " + " │ ".join(f"{at(ns, d):12.2f} / {at(ew, d):.2f}" for d in DS)
                 + f" │ {int((bdeg < 30).sum()):,} / {int((bdeg > 60).sum()):,}")
        print(L[-1], flush=True)
    L += ["", "二　非平稳：北美西部 / 东部 / 太平洋三州分别估计（两尺度拟合为原始值）",
          f"  {'范围':14s} {'格点':>6s} │ " + " ".join(f"{'ρ@' + str(d):>7s}" for d in DS) + f" │ {'a1':>5s} {'ℓ1':>5s} {'a2':>5s} {'ℓ2':>6s}"]
    E, la, lo = m67.region_data("北美", rate, lat, lon, forest, m67.THR_MAIN)
    pac = (lo > -125) & (lo < -116) & (la > 32) & (la < 49.5)
    for nm, mk in (("北美全部", np.ones(len(la), bool)), ("北美西部", lo < -100), ("北美东部", lo >= -100), ("太平洋三州附近", pac)):
        m60.rng = np.random.default_rng(1090)
        I, J, D = m60.sample_pairs(la[mk], lo[mk])
        a = binned(E[:, mk], la[mk], lo[mk], I, J, D, np.ones(len(I), bool))
        try:
            f0, _ = m67.fit_ts(a[:, 0], a[:, 1], a[:, 2])
            fit = f"{f0['a1']:5.2f} {f0['l1']:5.0f} {f0['a2']:5.2f} {f0['l2']:6.0f}"
        except Exception:
            fit = "拟合失败"
        L.append(f"  {nm:14s} {int(mk.sum()):6d} │ " + " ".join(f"{at(a, d):7.2f}" for d in DS) + f" │ {fit}")
        print(L[-1], flush=True)
    L += ["", "读法",
          "  · 南北与东西差别小于 ±0.05 时，各向同性的假设对足迹地板与组合结果影响有限；差别大的地区，距离应改用方向加权的度量",
          "  · 非平稳：同一大区内不同部分的相关若明显不同，大区平均的两尺度拟合用于其中一部分（如试点）时会有偏",
          "  · 未做偏差校正：各组的事件频率相近时偏差相近，组间差别仍可比较"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
