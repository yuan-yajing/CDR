"""72 — 用官方下载文件重算 ACR Risk Tool v2.0 的野火输入（WHP 2023），并试读 NIDRM 2024。

65 的 WHP 分级是从 GeoPlatform ImageServer 按项目外包框导出的（USFS 档案当时 403）。
现在有了官方压缩包 RDS-2015-0047-4_Data.zip（Dillon 2023，含 2024-07 修正）：
  whp2023_cls_conus.tif（EPSG:5070）、whp2023_cls_ak.tif（EPSG:3338），270 m，
  值 1–5 极低…极高，6 不可燃，7 水体，255 无数据
做法：项目多边形（与 65 同一批 74 个）投影到栅格坐标系，取像元中心落在多边形内的像元，
统计分级面积占比，代入 64 的 acr_wildfire（林业、美国、无减灾处理），与 65 对照。

NIDRM：下载的 L48_composite_hazard2024.zip 只有 risk.tif（240 m，0 = 有林无风险，
1 = 有风险，即预计 15 年内活立木断面积死亡 ≥ 25%）。ACR v2.0 §3.5 要的是 2012 版
「L48_composite_hazard.zip」里的 pct_tbaloss（整数百分比），2024 版的这个文件里没有。
这里只给出各项目有林面积中「有风险」的占比，作为对照，不作为 ACR 输入。

输出：protocols/inputs/acr_inputs_official.csv、out/summary_72.txt
"""
import importlib.util as ilu
import os
import numpy as np
import pandas as pd
import rasterio
from rasterio.mask import mask as rmask
from rasterio.warp import transform_geom
from shapely.geometry import mapping


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m64 = _load("m64", "64_registry_protocols.py")
m65 = _load("m65", "65_protocol_inputs.py")
ROOT = "../protocols/inputs"
WHP_TIF = {"conus": f"{ROOT}/whp2023/whp2023_cls_conus.tif", "ak": f"{ROOT}/whp2023/whp2023_cls_ak.tif"}
NIDRM = f"{ROOT}/nidrm2024/composite_hazard2024/risk.tif"
OUT = f"{ROOT}/acr_inputs_official.csv"
SUMMARY = "out/summary_72.txt"
CLS = m65.WHP_CLASS


def pixels(path, geom):
    with rasterio.open(path) as s:
        g = transform_geom("EPSG:4326", s.crs, mapping(geom))
        a, _ = rmask(s, [g], crop=True, filled=False, all_touched=False)
    a = a[0]
    return a.compressed() if np.ma.isMaskedArray(a) else a.ravel()


def is_alaska(geom):
    x0, y0, x1, y1 = geom.bounds
    return x1 < -129 and y0 > 51


def main():
    old = pd.read_csv(m65.OUT).set_index("opr_id")
    pids = sorted(f[:-5] for f in os.listdir(m65.SHAPES) if f.endswith(".json"))
    rows = []
    for pid in pids:
        geom = m65.load_geom(pid)
        reg = "ak" if is_alaska(geom) else "conus"
        v = pixels(WHP_TIF[reg], geom)
        v = v[(v >= 1) & (v <= 7)]
        n = len(v)
        frac = {c: float((v == k).sum() / n) if n else np.nan for k, c in CLS.items()}
        row = dict(opr_id=pid, region=reg, n_whp_px=n, **{f"whp_{c}": f for c, f in frac.items()})
        row["acr_wildfire"] = m64.acr_wildfire("forest", True, frac) if n else np.nan
        if pid in old.index and old.loc[pid, "n_whp_px"] > 0:
            of = {c: float(old.loc[pid, f"whp_{c}"]) for c in CLS.values()}
            row["acr_wildfire_65"] = m64.acr_wildfire("forest", True, of)
            row["n_whp_px_65"] = int(old.loc[pid, "n_whp_px"])
        else:
            row["acr_wildfire_65"], row["n_whp_px_65"] = np.nan, 0
        if reg == "conus":
            r = pixels(NIDRM, geom)
            treed = (r == 0) | (r == 1)
            row["nidrm24_treed_px"] = int(treed.sum())
            row["nidrm24_risk_share"] = float((r == 1).sum() / treed.sum()) if treed.sum() else np.nan
        rows.append(row)
        print(f"{pid:10s} {reg:5s} WHP 像元 {n:6d}（65：{row['n_whp_px_65']:6d}）  野火 {row['acr_wildfire']:.2f}%"
              f"（65：{row['acr_wildfire_65']:.2f}%）", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)
    both = df.dropna(subset=["acr_wildfire", "acr_wildfire_65"])
    d = both.acr_wildfire - both.acr_wildfire_65
    ak = df[df.region == "ak"]
    L = ["=" * 76, "72 — ACR v2.0 野火输入：官方 WHP 2023 文件重算，对照 65（ImageServer）", "=" * 76,
         f"项目 {len(df)} 个（阿拉斯加 {len(ak)} 个，用 whp2023_cls_ak.tif）", "",
         "一　ACR 野火风险（林业，无减灾处理），%",
         f"  官方文件：中位 {df.acr_wildfire.median():.2f}，范围 {df.acr_wildfire.min():.2f}–{df.acr_wildfire.max():.2f}，"
         f"处于 4% 下限的 {int((df.acr_wildfire <= 4.0 + 1e-9).sum())} 个",
         f"  两者都有值的 {len(both)} 个项目：差值（官方 − 65）中位 {d.median():+.3f}，绝对值最大 {d.abs().max():.3f} 个百分点；"
         f"相关 {np.corrcoef(both.acr_wildfire, both.acr_wildfire_65)[0, 1]:.4f}",
         f"  像元数之比（官方 / 65）中位 {np.median(both.n_whp_px / both.n_whp_px_65):.3f}"]
    if len(ak):
        L.append("  阿拉斯加：" + "；".join(f"{r.opr_id} {r.acr_wildfire:.2f}%（65：{'无' if np.isnan(r.acr_wildfire_65) else format(r.acr_wildfire_65, '.2f') + '%'}）"
                                         for r in ak.itertuples()))
    L += ["", "二　WHP 分级面积占比（项目间中位 / 最大）"]
    for c in CLS.values():
        L.append(f"  {c:13s} {df[f'whp_{c}'].median():.3f} / {df[f'whp_{c}'].max():.3f}")
    cn = df[df.region == "conus"]
    L += ["", "三　NIDRM 2024（只作对照，不是 ACR 输入）",
          f"  本土 {len(cn)} 个项目有林面积中「有风险」（15 年断面积死亡 ≥ 25%）的占比：中位 {cn.nidrm24_risk_share.median():.3f}，"
          f"最大 {cn.nidrm24_risk_share.max():.3f}，为 0 的 {int((cn.nidrm24_risk_share == 0).sum())} 个",
          "  ACR §3.5 的基础生物风险 = 项目内 pct_tbaloss 的面积加权均值（下限 4%）；2024 版只有是否 ≥ 25% 的二值图，",
          "  算不出这个均值。需要 2012 版「L48_composite_hazard.zip」（ACR 脚注 15 指定的文件）与阿拉斯加的 ak.zip"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
