"""70 — 足迹地板 1/ρ̄(D) 的潜在尺度版本（给方案 rem:footprint 补数字）。

rem:footprint 现在的数字是观测尺度（标准化的逐年扰动率的两两相关）。67 给出了潜在尺度、
偏差校正后的两尺度拟合。这里用与脚本 60 geo_check 相同的做法算足迹平均相关：
  随机取 40 个林地格点为中心，半径 D 内的真实林地格点（多于 1500 个时随机抽子集），
  ρ̄(D) = 两两格点（i ≠ j）的拟合相关 ρ(d_ij) 的平均，取各中心的中位数。
同一批中心、同一批格点上分别代入
  观测尺度拟合（脚本 60，out/wu/two_scale_fit.csv「全部林地」）
  潜在尺度拟合（脚本 67，out/wu/latent_two_scale.csv，事件 = 当年损失 ≥ 树冠 1%）
两者之比就是「由观测尺度换到潜在尺度」对地板的影响，不受格点分布与中心抽样的影响。
"""
import importlib.util as ilu
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m59 = _load("m59", "59_global_correlation.py")
SUMMARY = "out/summary_70.txt"
RADII = (100, 250, 500, 1000, 2000)
REGIONS = ("北美", "欧洲", "北亚", "南美", "大洋洲")
R_EARTH = 6371.0


def rho_fit(d, a1, l1, a2, l2):
    return a1 * np.exp(-d / l1) + a2 * np.exp(-d / l2)


def main():
    rng = np.random.default_rng(70)
    rate, lat, lon, bio, forest, area = m59.load(2)
    la2 = np.repeat(lat[:, None], len(lon), 1)
    lo2 = np.repeat(lon[None, :], len(lat), 0)
    obs = pd.read_csv("out/wu/two_scale_fit.csv", encoding="utf-8-sig")
    obs = obs[obs.biome == "全部林地"].set_index("continent")
    lat_ = pd.read_csv("out/wu/latent_two_scale.csv", encoding="utf-8-sig").set_index("continent")
    par = lambda df, cn: tuple(float(df.loc[cn, k]) for k in ("a1", "l1", "a2", "l2"))
    L = ["=" * 78, "70 — 足迹地板 1/ρ̄(D)：观测尺度拟合 vs 潜在尺度拟合（同一批中心与格点）", "=" * 78, "",
         f"{'大区':6s} {'口径':6s}" + "".join(f" {str(D) + ' km':>9s}" for D in RADII)]
    rows = []
    for cn in REGIONS:
        mk = m59.CONTINENTS[cn](lo2, la2) & forest
        r = rate[:, mk]
        ok = np.isfinite(r).all(0) & (np.nanmax(r, 0) > 0)            # 与脚本 60 相同的格点集
        la, lo = la2[mk][ok], lo2[mk][ok]
        P = m59.xyz(la, lo)
        tree = cKDTree(P)
        cen = rng.choice(len(la), 40, replace=False)
        po, pl = par(obs, cn), par(lat_, cn)
        res = {"观测": {}, "潜在": {}}
        for D in RADII:
            vo, vl = [], []
            for nb in tree.query_ball_point(P[cen], 2 * np.sin(D / R_EARTH / 2)):
                if len(nb) < 50:
                    continue
                nb = np.asarray(nb)
                s = nb if nb.size <= 1500 else rng.choice(nb, 1500, replace=False)
                Q = P[s]
                d = 2 * R_EARTH * np.arcsin(np.clip(np.sqrt(np.maximum(2 - 2 * Q @ Q.T, 0)) / 2, 0, 1))
                off = ~np.eye(len(s), dtype=bool)
                vo.append(rho_fit(d[off], *po).mean())
                vl.append(rho_fit(d[off], *pl).mean())
            res["观测"][D] = np.median(vo) if len(vo) >= 10 else np.nan
            res["潜在"][D] = np.median(vl) if len(vl) >= 10 else np.nan
        for tag in ("观测", "潜在"):
            L.append(f"{cn:6s} {tag:6s}" + "".join(f" {1 / res[tag][D]:9.1f}" for D in RADII))
            rows.append(dict(continent=cn, scale=tag, **{f"floor_{D}": 1 / res[tag][D] for D in RADII},
                             **{f"rho_{D}": res[tag][D] for D in RADII}))
        L.append(f"{'':6s} {'比值':6s}" + "".join(f" {res['观测'][D] / res['潜在'][D]:9.2f}" for D in RADII))
        print("\n".join(L[-3:]), flush=True)
    L += ["", "表中为地板 1/ρ̄(D)；「比值」= 观测尺度地板 / 潜在尺度地板（潜在尺度下地板降低的倍数）",
          "潜在尺度拟合对应事件定义「当年损失 ≥ 树冠 1%」；67 的阈值扫描显示事件越大潜在相关越高（尾部相依），",
          "所以对大事件，潜在尺度的地板还要更低"]
    pd.DataFrame(rows).to_csv("out/latent_footprint.csv", index=False, encoding="utf-8-sig")
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
