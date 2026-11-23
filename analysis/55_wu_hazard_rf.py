"""55 — 复刻 Wu 第 2、3 步：随机森林扰动概率 → 逐十年危险率与损失比例（简化版，不做生长曲线）。

输入
----
  out/wu/gee_conus_8km.nc   脚本 54（GEE 聚合到 1/12°）
  out/wu/cmip6_deltas.nc    脚本 53（22 模式 pseudo-global-warming 增量，0.5°）

步骤（对应原文方法 2.1 第二、三步）
----------------------------------
1. 林地格点：2000 年格点平均树冠 > 10%
2. 重度经营格点（Lesiv 31/32/40/53 类面积分数 > 15%）不参与训练，最后用 IDW 回填
3. 观测年扰动概率 p = 2001–2022 自然扰动的 GFC 损失面积 / 格点面积 / 22
   去人为损失两种判据（命令行参数）：
     gfw（默认）  GFW 驱动因子图的野火 + 其他自然扰动份额（脚本 56）
     glc          GLC_FCS30D 2022 年耕地 / 不透水面判据（脚本 54 的 loss_nat，留不住采伐）
4. 随机森林 p ~ MAT + MAP + AGB + 生物群区，70 / 30 划分报告检验 R²
   （原文全球解释方差 43.3%；试点区不可直接比）
5. 未来：MAT + ΔT、MAP × R，逐十年 2010s–2090s 重新预测；AGB 固定在 2017 年
   （原文 AGB 随生长曲线演化，简化版不做这一步）
6. 十年概率 P10 = 1 − (1 − p)^10；年危险率 h = −ln(1 − P10) / 10
7. 损失比例：热带 45 / 55 / 65 %，温带与北方 38.5 / 71.6 / 91.3 %（Table S4）

注意：这里的 P10 是【扰动】概率。原文的「逆转」还要求扣除再生长后净 AGB 比
2010 年代低 10% 以上，所以本脚本的百年积分是原文逆转概率的上界。
"""
import os
import sys
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

DOMAIN = os.environ.get("WU_DOMAIN", "conus")              # 与脚本 54、56 相同
GEE = f"out/wu/gee_{DOMAIN}_8km.nc"
DELTA = "out/wu/cmip6_deltas.nc"
SHARE = f"out/wu/natural_share_{DOMAIN}.nc"
SRC = sys.argv[1] if len(sys.argv) > 1 else "gfw"
assert SRC in ("gfw", "glc"), SRC
OUT = f"out/wu/wu_hazard_{DOMAIN}_{SRC}.nc"
SUMMARY = f"out/summary_55_{DOMAIN}_{SRC}.txt"
# 原文未给超参数。样本多于 MAX_SAMPLES 时每棵树只抽这么多，叶子最小样本随之放大，控制内存
MAX_SAMPLES = 400_000
BIOMES = {1: "热带湿润阔叶林", 2: "热带干旱阔叶林", 3: "热带针叶林", 4: "温带阔叶混交林",
          5: "温带针叶林", 6: "北方林", 7: "热带草原稀树", 8: "温带草原", 9: "淹水草地",
          10: "山地草地", 11: "苔原", 12: "地中海林地", 13: "荒漠", 14: "红树林"}

TC_MIN = 10.0
MANAGED_MAX = 0.15
TROPICAL_BIOMES = [1, 2, 3, 7, 14]           # RESOLVE 2017 BIOME_NUM
SEVERITY = {"low": (0.45, 0.385), "moderate": (0.55, 0.716), "high": (0.65, 0.913)}
# 原文 100 年积分：2020s–2090s 八个十年，再重复 2080s、2090s
P100_DECADES = list(range(2020, 2100, 10)) + [2080, 2090]
SEED = 0


def idw_fill(lat, lon, val, need, k=12, power=2.0):
    """用最近 k 个有值格点的反距离加权回填 need 位置（单位球面弦距）。"""
    def xyz(la, lo):
        la, lo = np.deg2rad(la), np.deg2rad(lo)
        return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
    src = np.isfinite(val)
    tree = cKDTree(xyz(lat[src], lon[src]))
    d, i = tree.query(xyz(lat[need], lon[need]), k=k)
    w = 1.0 / np.maximum(d, 1e-9) ** power
    out = val.copy()
    out[need] = (w * val[src][i]).sum(1) / w.sum(1)
    return out


def main():
    g = xr.open_dataset(GEE)
    dl = xr.open_dataset(DELTA)
    LAT, LON = np.meshgrid(g.lat.values, g.lon.values, indexing="ij")
    forest = (g.tc2000_mean > TC_MIN).values
    managed = (g.managed_frac > MANAGED_MAX).values & forest
    if SRC == "gfw":                                       # 格点面积分母、逐年平均
        s = xr.open_dataset(SHARE).natural_share.fillna(0).values   # 无损失格点 s 为 NaN，p 本就为 0
        p_obs = g.loss_all.mean("year").values * s
    else:
        p_obs = g.loss_nat.mean("year").values
    X = np.stack([g["mat"].values, g["map"].values, g["agb_mean"].values, g["biome"].values], -1)
    ok = forest & ~managed & np.isfinite(X).all(-1) & np.isfinite(p_obs)

    Xt, Xv, yt, yv = train_test_split(X[ok], p_obs[ok], test_size=0.3, random_state=SEED)
    big = len(yt) > MAX_SAMPLES
    rf = RandomForestRegressor(n_estimators=300 if big else 500, min_samples_leaf=20 if big else 5,
                               max_samples=MAX_SAMPLES if big else None, n_jobs=-1,
                               random_state=SEED, oob_score=True).fit(Xt, yt)
    r2v = r2_score(yv, rf.predict(Xv))
    L = ["=" * 76, f"55 — Wu 第 2、3 步复刻（{DOMAIN}，简化版；去人为损失判据 {SRC}）", "=" * 76,
         f"林地格点 {forest.sum()}（树冠 > {TC_MIN:.0f}%），其中重度经营 {managed.sum()} 个剔除后回填",
         f"训练 / 检验 {len(yt)} / {len(yv)}；检验 R² {r2v:.3f}，袋外 R² {rf.oob_score_:.3f}"
         f"（原文全球 43.3%）",
         "变量重要性 MAT / MAP / AGB / biome：" + " / ".join(f"{v:.2f}" for v in rf.feature_importances_),
         f"观测年扰动概率（训练格点）中位 {np.median(p_obs[ok])*100:.3f} %/yr，"
         f"均值 {p_obs[ok].mean()*100:.3f} %/yr", ""]

    # 增量插到 1/12°（双线性）
    dsel = dict(lat=g.lat, lon=g.lon)
    dT = dl.dT_mean.interp(**dsel).values                  # (scen, decade, lat, lon)
    R = dl.R_pr_mean.interp(**dsel).values
    scen, dec = list(dl.scen.values), [int(d) for d in dl.decade.values]
    tropical = np.isin(g.biome.values, TROPICAL_BIOMES)
    p = np.full((len(scen), len(dec)) + forest.shape, np.nan, "float32")
    fill_need = managed | (forest & ~ok)
    for i in range(len(scen)):
        for j in range(len(dec)):
            Xf = X.copy()
            Xf[..., 0] = X[..., 0] + dT[i, j]
            Xf[..., 1] = X[..., 1] * R[i, j]
            m = ok & np.isfinite(Xf).all(-1)
            pij = np.full(forest.shape, np.nan)
            pij[m] = rf.predict(Xf[m])
            pij = idw_fill(LAT.ravel(), LON.ravel(), pij.ravel(), fill_need.ravel()).reshape(forest.shape)
            p[i, j] = np.where(forest, pij, np.nan)

    P10 = 1 - (1 - np.clip(p, 0, 1)) ** 10
    h = -np.log1p(-np.clip(P10, 0, 1 - 1e-12)) / 10
    idx = [dec.index(d) for d in P100_DECADES]
    P100 = 1 - np.prod(1 - P10[:, idx], axis=1)
    sev = {k: np.where(tropical, a, b) for k, (a, b) in SEVERITY.items()}
    out = xr.Dataset(
        {"p_annual": (("scen", "decade", "lat", "lon"), p),
         "P10": (("scen", "decade", "lat", "lon"), P10.astype("float32")),
         "hazard": (("scen", "decade", "lat", "lon"), h.astype("float32")),
         "P100_disturbance": (("scen", "lat", "lon"), P100.astype("float32")),
         "p_obs": (("lat", "lon"), np.where(forest, p_obs, np.nan).astype("float32")),
         "managed_filled": (("lat", "lon"), fill_need),
         **{f"severity_{k}": (("lat", "lon"), np.where(forest, v, np.nan).astype("float32"))
            for k, v in sev.items()}},
        coords={"scen": scen, "decade": dec, "lat": g.lat, "lon": g.lon},
        attrs={"note": "disturbance (not net-reversal) probability; AGB fixed at 2017; "
                       "Wu et al. bioRxiv 2026.06.19.733404 steps 2-3"})
    out.to_netcdf(OUT, encoding={k: {"zlib": True} for k in out.data_vars})

    w = np.cos(np.deg2rad(LAT))
    wm = lambda a: float(np.nansum(a * w) / np.nansum(w * np.isfinite(a)))
    for i, s in enumerate(scen):
        L.append(f"[{s}] 林地面积加权均值")
        for d in (2020, 2050, 2090):
            j = dec.index(d)
            L.append(f"  {d}s  年扰动概率 {wm(p[i, j])*100:.3f} %/yr   P10 {wm(P10[i, j])*100:.2f} %")
        L.append(f"  百年扰动概率 P100 {wm(P100[i])*100:.1f} %（原文逆转概率全球 31–42%，"
                 f"本值不扣再生长，是上界）")
        for k, v in sev.items():
            L.append(f"  预期损失 P100 × severity_{k}：{wm(P100[i] * np.where(forest, v, np.nan))*100:.1f} %")
        p0, p1 = p[i, dec.index(2010)], p[i, dec.index(2090)]
        L.append(f"  2090s 相对 2010s：林地面积加权均值变化 {wm(p1) / wm(p0) - 1:+.1%}")
        base = forest & (p0 >= 1e-4)                       # 基期 ≥ 0.01 %/yr，避免除以近零
        q = np.nanpercentile((p1 / p0)[base], [5, 25, 50, 75, 95])
        L.append(f"  逐格点比值（基期 ≥ 0.01 %/yr 的 {base.sum()} 个格点）5/25/50/75/95 分位："
                 + " / ".join(f"{x:.2f}" for x in q))
        L.append("")
    if DOMAIN != "conus":
        wmm = lambda a, mk: float(np.nansum((a * w)[mk]) / np.nansum((w * np.isfinite(a))[mk]))
        L.append(f"{'生物群区':14s} {'林地格点':>8s} {'观测 %/yr':>9s} {'P100 4.5':>8s} {'P100 8.5':>8s}"
                 f" {'2090s/2010s（8.5）':>16s}")
        for b, nm in BIOMES.items():
            mk = forest & (g.biome.values == b)
            if mk.sum() < 200:
                continue
            j0, j1 = dec.index(2010), dec.index(2090)
            L.append(f"{b:2d} {nm:12s} {mk.sum():8d} {wmm(np.where(forest, p_obs, np.nan), mk)*100:9.3f}"
                     f" {wmm(P100[0], mk)*100:8.1f} {wmm(P100[1], mk)*100:8.1f}"
                     f" {wmm(p[1, j1], mk) / wmm(p[1, j0], mk):16.2f}")
    text = "\n".join(L)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
