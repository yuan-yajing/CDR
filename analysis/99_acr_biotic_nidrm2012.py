"""99 — ACR Risk Tool v2.0 §3.5 生物风险：用 NIDRM 2012 的 pct_tbaloss（ACR 脚注 15 指定的文件）替换 4% 下限。

数据（../protocols/inputs/nidrm2012，2026-11-14 下载）
  本土 48 州：L48_composite_hazard.zip → composite_hazard/pct_tbaloss（ArcInfo 栅格，EPSG:5070，240 m，
              2013–2027 年病虫害造成的总断面积损失百分比，非林地为无数据）
  阿拉斯加：AK_HUC12_NIDRM_summaries.zip → 流域（HUC12）汇总 AK_WS_Composite.Pct_TBA_Loss + 流域边界
ACR 规则（式 6、7）：基础 = 项目内 pct_tbaloss 的面积加权均值；含枯立木碳库时减半；减半后下限 4%；无减灾调整
  CARB 林业协议的项目计量包含枯立木碳库，主口径按「含枯立木」（减半），另报不减半
输出
  protocols/inputs/acr_biotic_nidrm2012.csv（逐项目：均值、两种口径的生物风险、ACR 押金上下界）
  out/wu/pacific_nidrm2012_pct.npy（太平洋三州 1/6° 格点的 pct_tbaloss 均值，供脚本 93 使用）
  out/summary_99.txt
"""
import os
import importlib.util as ilu
import numpy as np
import pandas as pd
import pyogrio
import shapely
import rasterio
from rasterio.mask import mask as rmask
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m64 = _load("m64", "64_registry_protocols.py")
m65 = _load("m65", "65_protocol_inputs.py")
N = "../protocols/inputs/nidrm2012"
L48 = f"{N}/composite_hazard/pct_tbaloss"
AKG = f"{N}/AK_HUC12_NIDRM_summaries/AK_NIDRM_watershed_summaries.gdb"
OUT = "../protocols/inputs/acr_biotic_nidrm2012.csv"
CELLS = "out/wu/pacific_nidrm2012_pct.npy"
SUMMARY = "out/summary_99.txt"


def l48_mean(geom, src):
    g = transform_geom("EPSG:4326", src.crs, mapping(geom))
    a, _ = rmask(src, [g], crop=True, filled=False)
    v = a[0].compressed() if np.ma.isMaskedArray(a[0]) else a[0].ravel()
    v = v[v != 255]
    return (float(v.mean()), int(v.size)) if v.size else (np.nan, 0)


def ak_table():
    meta, _, wkb, f = pyogrio.raw.read(AKG, layer="AK_HUC12_Watersheds", columns=["HUC_12"])
    info = pyogrio.read_info(AKG, layer="AK_HUC12_Watersheds")
    geoms = shapely.from_wkb(wkb)
    m2, _, _, f2 = pyogrio.raw.read(AKG, layer="AK_WS_Composite", read_geometry=False)
    comp = pd.DataFrame({k: f2[i] for i, k in enumerate(m2["fields"])})
    pct = dict(zip(comp.HUC_12.astype(str), pd.to_numeric(comp.Pct_TBA_Loss, errors="coerce")))
    return geoms, np.array([pct.get(str(h), np.nan) for h in f[0]]), info["crs"]


def ak_mean(geom, geoms, pct, crs, tree):
    from shapely.validation import make_valid
    g = make_valid(shapely.geometry.shape(transform_geom("EPSG:4326", crs, mapping(geom))))
    idx = tree.query(g, predicate="intersects")
    if len(idx) == 0:
        return np.nan, 0
    w = np.array([g.intersection(make_valid(geoms[i])).area for i in idx])
    v = pct[idx]
    ok = np.isfinite(v) & (w > 0)
    return (float((v[ok] * w[ok]).sum() / w[ok].sum()), int(ok.sum())) if ok.any() else (np.nan, 0)


def acr_total(wf, biotic_pct, hydro_uncovered):
    p = dict(project_type="forest", in_us=True, avg_wgi=0.974, wildfire=dict(whp_fractions=wf),
             biotic=dict(nidrm_mean_pct=biotic_pct, dead_wood_included=True),
             hydrologic=dict(nfhl_fractions=hydro_uncovered))
    return m64.acr_buffer(p)


def main():
    from shapely.strtree import STRtree
    off = pd.read_csv("../protocols/inputs/acr_inputs_official.csv").set_index("opr_id")
    old = pd.read_csv(m65.OUT).set_index("opr_id")
    carb = pd.read_csv("out/wu/carb_projects_116.csv").set_index("opr_id")
    db = pd.read_csv("../protocols/inputs/badgley_db/forest-offsets-database-v1.0.csv").set_index("opr_id")
    geoms, pct, crs = ak_table()
    tree = STRtree(geoms)
    rows = []
    with rasterio.open(L48) as src:
        for pid in off.index:
            g = m65.load_geom(pid)
            reg = off.loc[pid, "region"]
            mval, n = l48_mean(g, src) if reg == "conus" else ak_mean(g, geoms, pct, crs, tree)
            wf = {c: float(off.loc[pid, f"whp_{c}"]) for c in m65.WHP_CLASS.values()}
            nf_lo = {k: float(old.loc[pid, f"nfhl_{k}"]) for k in ("A_or_V", "B_or_X_shaded", "no_data", "C_or_X_unshaded")}
            nf_lo["C_or_X_unshaded"] += float(old.loc[pid, "nfhl_uncovered"])          # 未覆盖 → 最低风险 X（0%）
            nf_hi = dict(nf_lo)
            nf_hi["C_or_X_unshaded"] -= float(old.loc[pid, "nfhl_uncovered"])
            nf_hi["no_data"] += float(old.loc[pid, "nfhl_uncovered"])                 # 未覆盖 → 无数据（5%）
            b_dw = m64.acr_biotic(True, mval if np.isfinite(mval) else 0.0, dead_wood_included=True)
            b_nodw = m64.acr_biotic(True, mval if np.isfinite(mval) else 0.0, dead_wood_included=False)
            lo, det = acr_total(wf, mval if np.isfinite(mval) else 0.0, nf_lo)
            hi, _ = acr_total(wf, mval if np.isfinite(mval) else 0.0, nf_hi)
            lo4, _ = acr_total(wf, 4.0, nf_lo)
            rec = db.loc[pid, "buffer_contribution"] / db.loc[pid, "arbocs_issuance"] * 100 if pid in db.index and db.loc[pid, "arbocs_issuance"] > 0 else np.nan
            rows.append(dict(opr_id=pid, region=reg, n_units=n, pct_tbaloss_mean=mval, biotic_deadwood=b_dw, biotic_no_deadwood=b_nodw,
                             acr_lo=lo, acr_hi=hi, acr_lo_biotic4=lo4, carb_rating=carb.loc[pid, "overall_risk_report"] if pid in carb.index else np.nan,
                             recorded_buffer_pct=rec))
    df = pd.DataFrame(rows)
    df.to_csv(OUT, index=False)

    # 太平洋三州 1/6° 格点（脚本 93 用）
    m88 = _load("m88", "88_real_portfolio_west.py")
    c = m88.cells()
    h = 1 / 12
    cell = np.full(c["M"], np.nan)
    with rasterio.open(L48) as src:
        for i in range(c["M"]):
            cell[i] = l48_mean(box(c["lon"][i] - h, c["lat"][i] - h, c["lon"][i] + h, c["lat"][i] + h), src)[0]
    np.save(CELLS, cell)
    q = lambda x: f"中位 {np.nanmedian(x):.1f}，10–90% [{np.nanpercentile(x, 10):.1f}, {np.nanpercentile(x, 90):.1f}]，最大 {np.nanmax(x):.1f}"
    L = ["=" * 78, "99 — ACR v2.0 生物风险：NIDRM 2012 pct_tbaloss（本土栅格 240 m；阿拉斯加按 HUC12 流域汇总）", "=" * 78,
         f"项目 {len(df)} 个（阿拉斯加 {int((df.region == 'ak').sum())} 个）；有值 {int(df.pct_tbaloss_mean.notna().sum())} 个",
         f"项目内 pct_tbaloss 面积加权均值（2013–2027 年断面积损失 %）：{q(df.pct_tbaloss_mean)}",
         f"ACR 生物风险（含枯立木碳库，减半后下限 4%）：{q(df.biotic_deadwood)}；处于 4% 下限的 {int((df.biotic_deadwood <= 4.0 + 1e-9).sum())} 个",
         f"  （不含枯立木：{q(df.biotic_no_deadwood)}）",
         f"ACR 押金（水文 0% / 5% 两端）：{q(df.acr_lo)} / {q(df.acr_hi)}",
         f"  对照：生物取 4% 下限时 {q(df.acr_lo_biotic4)}；替换后平均增加 {np.nanmean(df.acr_lo - df.acr_lo_biotic4):.2f} 个百分点",
         f"  CARB 项目的登记风险评级 {q(df.carb_rating)}；实际缴纳 / 发证 {q(df.recorded_buffer_pct)}（有记录的 {int(df.recorded_buffer_pct.notna().sum())} 个）",
         f"太平洋三州 1/6° 格点 pct_tbaloss 均值：{q(cell)}（{int(np.isfinite(cell).sum())} / {c['M']} 有值）", "",
         "读法",
         "  · NIDRM 2012 预测期 2013–2027，ACR 要求用核查时最新且含分灾种图层的版本；2024 版只有是否 ≥ 25% 的二值图，所以用 2012 版",
         "  · CARB 林业项目计入枯立木碳库，主口径按减半；减半后约三分之一的项目低于 4%，落在下限"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
