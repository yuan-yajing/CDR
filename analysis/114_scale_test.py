"""114 — 原方案 §4.3 规模的检验（「10⁶ km²、10 km、6 种措施、约 6 万个变量」）：试点改用 1/12°（约 8 km）格点。

格点：太平洋三州树冠 > 10% 的 1/12° 格点（约为 1/6° 的四倍）
危险率：每个 1/12° 格点取所在 1/6° 试点格点的 Cox + LANDFIRE 下限危险率（父格点不在试点集合时取最近的）；
        相关按格点中心距离用同一两尺度年度相关与百年换算（φ = 0.9 + σ）；情景 K = 3000
问题：六种措施（两种逐格点，四种不分地点），成本、容量、约束同脚本 112；CVaR 上限 = 1.2 × 只造林的最小可达值
报告：变量数、各步耗时与内存规模、列生成迭代数，及与 1/6° 结果的比较
输出：out/summary_114.txt
"""
import time
import importlib.util as ilu
import numpy as np
import pyogrio
import shapely
from scipy.cluster.vq import kmeans2


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m112 = _load("m112", "112_six_measures.py")
m90, m88 = m112.m90, m112.m88
SUMMARY = "out/summary_114.txt"
T0 = time.time()
TL = []


def tick(label):
    TL.append((label, time.time() - (TL[-1][2] if TL else T0), time.time()))
    print(f"[{(time.time() - T0) / 60:6.1f} min] {label}", flush=True)


def cells12():
    rate, lat, lon, bio, forest, area = m88.m59.load(1)
    meta, _, wkb, fields = pyogrio.raw.read("../protocols/inputs/census/cb_2023_us_county_500k.shp", columns=["STUSPS"])
    st, geoms = fields[0], shapely.from_wkb(wkb)
    la2, lo2 = np.repeat(lat[:, None], len(lon), 1), np.repeat(lon[None, :], len(lat), 0)
    box = (lo2 > -125) & (lo2 < -114) & (la2 > 32) & (la2 < 49.5)
    state = np.full(la2.shape, -1)
    for k, s in enumerate(m88.STATES):
        u = shapely.union_all(geoms[st == s])
        mk = np.zeros_like(box)
        mk[box] = shapely.contains_xy(u, lo2[box], la2[box])
        state[mk] = k
    sel = forest & (state >= 0)
    ok = np.isfinite(rate[:, sel]).all(0)
    return dict(lat=la2[sel][ok], lon=lo2[sel][ok], state=state[sel][ok], M=int(ok.sum()))


def main():
    c6 = m90.cells_split()                                   # 1/6° 试点格点（Cox + 下限）
    c = cells12()
    P6 = m88.m59.xyz(c6["lat"], c6["lon"])
    P = m88.m59.xyz(c["lat"], c["lon"])
    from scipy.spatial import cKDTree
    _, nn = cKDTree(P6).query(P)
    c["r_fire"], c["r_other"] = c6["r_fire"][nn], c6["r_other"][nn]
    tick(f"格点 {c['M']}（1/6° 为 {c6['M']}）")
    m90.cells_split = lambda: c
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}
    md = m90.Model("ssp370", 1.0)
    tick("模型与距离矩阵")
    Cf, Co = md.corr(0.9, True, tables)
    tick("百年尺度相关矩阵（两个机制）")
    Ls = md.loss(Cf, Co)
    del Cf, Co
    tick("情景损失（含特征分解）")
    xy = np.c_[md.c["lat"], md.c["lon"] * np.cos(np.deg2rad(md.c["lat"]))]
    _, lab = kmeans2(xy, 12, minit="++", seed=96)
    res = {}
    for nm, ex in (("两措施", False), ("六措施", True)):
        t = time.time()
        r = m112.solve(md, Ls, m112.COST_IPCC, labels=lab, extra=ex)
        res[nm] = (r, time.time() - t)
        tick(f"{nm}最优（含最小 CVaR 线性规划）")
    S112 = open("out/summary_112.txt", encoding="utf-8").read().splitlines()
    ref = {nm: next(l for l in S112 if l.strip().startswith(f"{nm}，φ=0.9 + σ ")) for nm in ("两措施", "六措施")}
    nv = {"两措施": 2 * md.M, "六措施": 2 * md.M + 4}
    L = ["=" * 78, "114 — 原方案规模的检验：太平洋三州 1/12° 格点，六种措施（SSP3-7.0，φ = 0.9 + σ，K = 3000）", "=" * 78,
         f"格点 {md.M}（1/6° 试点为 {c6['M']}）；决策变量：两措施 {nv['两措施']:,}，六措施 {nv['六措施']:,}（另加 CVaR 的 {m90.K + 1} 个辅助变量）", "",
         "  各步耗时（分钟）：" + "；".join(f"{a} {b / 60:.1f}" for a, b, _ in TL), ""]
    L.append(f"  {'':8s} │ {'成本/格点':>8s} │ " + " ".join(f"{m112.LAB[k]:>6s}" for k in ("forest", "soil") + m112.EXTRA)
             + f" │ {'E[L]/全额':>6s} {'α比.95':>6s} {'Φ*/E[L]':>6s} │ {'加州':>5s} │ {'求解分钟':>6s}")
    for nm, (r, dt) in res.items():
        if r is None:
            L.append(f"  {nm}：求解失败")
            continue
        sh = " ".join(f"{r['share'].get(k, 0):6.0%}" for k in ("forest", "soil") + m112.EXTRA)
        L.append(f"  {nm + ' 1/12°':8s} │ {r['cost'] / md.M:8.2f} │ {sh} │ {r['EL']:6.3f} {r['r95']:6.2f} {r['buf']:6.2f} │ {r['ca']:5.0%} │ {dt / 60:6.1f}")
        L.append(f"  {nm + ' 1/6°':8s} │ （脚本 112）{ref[nm].split('│', 1)[1].strip()}")
    L += ["", "读法",
          "  · 成本/格点：1/12° 的格点面积约为 1/6° 的四分之一、容量每格点仍为 1，所以按格点数归一后与 1/6° 比较（1/6° 的成本除以 1803）",
          "  · 危险率取父格点值，所以差别只来自更细的空间相关（相邻 8 km 格点相关更高）与优化规模本身",
          "  · 原方案的例子为 6 万个变量（6 种措施都逐格点）；这里四种措施不分地点，逐格点的变量为两种措施 × 格点数"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
