"""106 — LANDFIRE 历史火情（LF 2016 Remap FRI）给出的长期林分替代火危险率，按试点 1/6° 格点汇总，并与 2001–2022 观测比较。

数据：LFPS 下载的三州 LF2016_FRI 类别栅格（990 m，最近邻重采样，../raw/LANDFIRE/pacific），属性表 LF2016_FRI.csv（从全国 zip 中只取属性表）
  每个像元的生物物理类型（BpS）给出历史火情下林分替代火的平均重现期 FRI_REPLAC（年）；长期危险率 = 1 / FRI_REPLAC
  只取 BpS 名称含 Forest / Woodland 的像元（格点内的草地、灌丛不计）；FRI_REPLAC ≤ 0 为无数据
格点值：格点内森林像元的 1 / FRI_REPLAC 平均（面积加权的长期年林分替代比例）
输出：out/wu/landfire_hazard.npy（试点格点顺序），out/summary_106.txt
"""
import glob
import numpy as np
import pandas as pd
import rasterio

SUMMARY = "out/summary_106.txt"


def main():
    tif = glob.glob("../raw/LANDFIRE/pacific/*.tif")[0]
    att = pd.read_csv("../raw/LANDFIRE/attr/LF2016_FRI.csv")
    forest = att.BPS_NAME.str.contains("Forest|Woodland", case=False, na=False)
    fri = np.where(forest & (att.FRI_REPLAC > 0), att.FRI_REPLAC, np.nan)
    lut = dict(zip(att.VALUE, fri))
    with rasterio.open(tif) as s:
        a = s.read(1)
        T = s.transform
    vals = np.unique(a)
    h = np.full(a.shape, np.nan)
    for v in vals:
        f = lut.get(int(v), np.nan)
        if np.isfinite(f):
            h[a == v] = 1.0 / f
    cl = pd.read_csv("out/wu/inla_pacific_cells.csv")
    rows, cols = rasterio.transform.rowcol(T, cl.lon.values, cl.lat.values)
    half_r = int(round((1 / 12) / abs(T.e)))
    half_c = int(round((1 / 12) / T.a))
    hz = np.full(len(cl), np.nan)
    nfor = np.zeros(len(cl), int)
    for k, (r, c) in enumerate(zip(rows, cols)):
        blk = h[max(r - half_r, 0):r + half_r + 1, max(c - half_c, 0):c + half_c + 1]
        ok = np.isfinite(blk)
        nfor[k] = ok.sum()
        if ok.any():
            hz[k] = blk[ok].mean()
    np.save("out/wu/landfire_hazard.npy", hz)
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    i = np.rint((z["lat"][0] - cl.lat.values) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((cl.lon.values - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    F = np.nan_to_num(z["fire"][:, i, j])
    obs = F.mean(0)
    cox = np.load("out/wu/cox_hazard.npz")
    rc, rs = cox["Cox_clim_fire"], cox["收缩频率_fire"] if "收缩频率_fire" in cox.files else None
    st = cl.state.values
    q = lambda x: f"中位 {np.nanmedian(x):.3%}，10–90% [{np.nanpercentile(x, 10):.3%}, {np.nanpercentile(x, 90):.3%}]"
    nofire = F.sum(0) == 0
    L = ["=" * 78, "106 — LANDFIRE 历史火情的长期林分替代火危险率（1 / FRI_REPLAC，森林与林地 BpS），太平洋三州试点格点", "=" * 78,
         f"格点 {len(cl)}；有森林 BpS 像元的格点 {np.isfinite(hz).sum()}；每格点森林像元数中位 {int(np.median(nfor))}",
         f"长期危险率：{q(hz)}（重现期中位 {1 / np.nanmedian(hz):.0f} 年）",
         f"  加州 {q(hz[st == 'CA'])}；俄勒冈 {q(hz[st == 'OR'])}；华盛顿 {q(hz[st == 'WA'])}",
         f"2001–2022 观测火损失率：{q(obs)}；Cox：{q(rc)}",
         f"观测 / 长期：全部格点合计 {obs.sum() / np.nansum(hz):.2f}；格点间相关 {pd.Series(obs).corr(pd.Series(hz)):.2f}，秩相关 {pd.Series(obs).corr(pd.Series(hz), method='spearman'):.2f}",
         f"2001–2022 无火记录的 {nofire.sum()} 个格点：长期危险率 {q(hz[nofire])}；Cox {q(rc[nofire])}",
         f"Cox 低于长期危险率的格点比例 {np.nanmean(rc < hz):.0%}；低于其十分之一的 {np.nanmean(rc < 0.1 * hz):.0%}",
         "", "读法",
         "  · FRI_REPLAC 是 BpS 模型在历史（欧洲移民前）火情下的林分替代火重现期，不含火灾抑制与气候变化，所以是长期基线而非当前危险率",
         "  · 观测 / 长期 > 1 表示 2001–2022 的林分替代火多于历史基线（西部近年火灾增加的已知现象）"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
