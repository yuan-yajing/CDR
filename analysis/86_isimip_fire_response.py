"""86 — 火灾危险率的气候响应：ISIMIP3b 火灾模型（6 个模型 × 最多 5 个气候模式 = 27 组）的过火比例变化，及 σ。

数据   ../raw/ISIMIP3b_fire/<模型>/*burntarea-total_global_monthly*.nc，0.5°，逐月，单位 %（占格点面积），
       土地利用固定在 2015 年（2015soc），CO₂ 随情景（default）——变化只来自气候与 CO₂
       ISIMIP3b 的气候是偏差校正后的 GCM 输出，年际变化与观测不同步，所以历史段只比气候态（空间格局与量级），不比年际
口径
  年过火比例 = 12 个月之和 / 100；林地格点 = GFC 2000 年树冠 > 10%（0.5°，与 74 同口径的 2×2 合并）
  基准期 1985–2014（与脚本 78 一致）；近期 2021–2050、远期 2071–2100；情景 SSP1-2.6 / 3-7.0 / 5-8.5
内容
  一  历史段（2001–2014）对照 GFED5（总过火，0.5°）：全球年过火面积、林地格点的过火比例、空间相关（对数）
  二  各大区林地格点的过火比例倍增因子（未来 / 基准，面积加权）：27 组的中位与四分位
  三  σ = 27 组的 log 倍增因子的标准差，并拆成「火灾模型间」与「气候模式间」两部分
  四  与 Seidl et al. 2020（温带/北方，SSP2-4.5 本世纪末扰动 +50~74%）、脚本 74 的 FWI 关联作对照
输出：out/summary_86.txt；out/wu/isimip_fire_multiplier.npz（逐格点的倍增因子中位、log 标准差，0.5°）
"""
import os
import glob
import importlib.util as ilu
import numpy as np
import netCDF4 as nc
import xarray as xr

SRC = "../raw/ISIMIP3b_fire"
SUMMARY = "out/summary_86.txt"
NPZ = "out/wu/isimip_fire_multiplier.npz"
SCEN = ("ssp126", "ssp370", "ssp585")
REF = (1985, 2014)
CHK = (2001, 2014)
PERIODS = {"近期": (2021, 2050), "远期": (2071, 2100)}


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def annual_mean(path, y_start, y0, y1):
    """文件从 y_start 年 1 月起逐月；返回 y0–y1 年均过火比例（0.5°，北 → 南），以及逐年值。"""
    d = nc.Dataset(path)
    v = [k for k in d.variables if k.startswith("burntarea")][0]
    a, b = (y0 - y_start) * 12, (y1 - y_start + 1) * 12
    assert b <= d[v].shape[0], (path, d[v].shape)
    x = np.ma.filled(d[v][a:b].astype("float32"), np.nan) / 100.0
    lat = d["lat"][:]
    yr = x.reshape(y1 - y0 + 1, 12, *x.shape[1:]).sum(1)
    if lat[0] < lat[-1]:
        yr = yr[:, ::-1]
    return yr.mean(0), yr


def combos():
    out = {}
    for f in glob.glob(f"{SRC}/*/*.nc"):
        b = os.path.basename(f).split("_")
        model, gcm, scen = b[0], b[1], b[3]
        out.setdefault((model, gcm), {})[scen] = f
    return {k: v for k, v in sorted(out.items()) if "historical" in v and all(s in v for s in SCEN)}


def grids():
    m74 = _load("m74", "74_fire_gfed5.py")
    carea = np.ma.filled(nc.Dataset("../luh2/staticData_quarterdeg.nc")["carea"][:], 0.0).astype("float64")
    tc = np.nan_to_num(m74.to025(xr.open_dataset("out/wu/gee_global_8km.nc").tc2000_mean.values[None])[0])
    g = np.load("out/wu/gfed5_forest_annual.npz")
    k = (g["years"] >= CHK[0]) & (g["years"] <= CHK[1])
    agg = lambda a: a.reshape(a.shape[:-2] + (360, 2, 720, 2)).sum((-3, -1))
    A5 = agg(carea)
    gf = agg(g["total"][k].astype("float64")) / np.maximum(A5, 1e-9)
    tc5 = agg(tc * carea) / np.maximum(A5, 1e-9)
    lat = 89.75 - 0.5 * np.arange(360)
    lon = -179.75 + 0.5 * np.arange(720)
    return dict(A=A5, gfed=gf, forest=(tc5 > 10) & (A5 > 0), lat=lat, lon=lon)


def main():
    m59 = _load("m59", "59_global_correlation.py")
    G = grids()
    A, fm = G["A"], G["forest"]
    la2 = np.repeat(G["lat"][:, None], 720, 1)
    lo2 = np.repeat(G["lon"][None, :], 360, 0)
    regs = {"全球": fm, **{k: f(lo2, la2) & fm for k, f in m59.CONTINENTS.items()}}
    C = combos()
    keys = list(C)
    gmean = G["gfed"].mean(0)
    land = np.isfinite(gmean) & (A > 0)
    rmean = lambda a, mk: np.nansum(a[mk] * A[mk]) / np.sum(A[mk] * np.isfinite(a[mk]))
    L = ["=" * 78, "86 — 火灾危险率的气候响应：ISIMIP3b 火灾模型 × 气候模式（0.5°，土地利用固定 2015）", "=" * 78,
         f"组合 {len(keys)} 个：" + "，".join(f"{m}×{g}" for m, g in keys), ""]

    # 一　历史对照
    L += [f"一　历史段 {CHK[0]}–{CHK[1]} 气候态对照 GFED5（总过火）",
          f"  {'组合':32s} {'全球 Mkm²/年':>12s} {'林地过火 %/年':>12s} {'空间 r（对数，陆地）':>18s} {'空间 r（林地）':>13s}"]
    gg = (gmean * A)[land].sum() / 1e6
    L.append(f"  {'GFED5 观测':32s} {gg:12.2f} {rmean(gmean, fm) * 100:12.2f} {'—':>18s} {'—':>13s}")
    ref, chk, fut = {}, {}, {}
    for k in keys:
        f = C[k]["historical"]
        ref[k], _ = annual_mean(f, 1850, *REF)
        chk[k], _ = annual_mean(f, 1850, *CHK)
        x = chk[k]
        ok = land & np.isfinite(x)
        lg = lambda a: np.log10(np.maximum(a, 1e-5))
        r_l = np.corrcoef(lg(x[ok]), lg(gmean[ok]))[0, 1]
        okf = fm & np.isfinite(x)
        r_f = np.corrcoef(x[okf], gmean[okf])[0, 1]
        L.append(f"  {k[0] + '×' + k[1]:32s} {(x * A)[ok].sum() / 1e6:12.2f} {rmean(x, fm) * 100:12.2f} {r_l:18.2f} {r_f:13.2f}")
        for s in SCEN:
            for pn, (a, b) in PERIODS.items():
                fut[(k, s, pn)], _ = annual_mean(C[k][s], 2015, a, b)
        print(L[-1], flush=True)
    L.append("")

    # 二、三　倍增因子与 σ
    models = sorted({k[0] for k in keys})
    gcms = sorted({k[1] for k in keys})
    for s in SCEN:
        for pn in PERIODS:
            L += [f"二　{s} {pn}（{PERIODS[pn][0]}–{PERIODS[pn][1]}）：林地过火比例倍增因子（未来 / {REF[0]}–{REF[1]}）与 σ",
                  f"  {'大区':8s} {'中位':>6s} {'[25–75%]':>13s} {'>1 组合占比':>10s} │ {'σ 全部':>6s} {'σ 模型间':>8s} {'σ 气候模式间':>11s}"]
            for nm, mk in regs.items():
                lr = {k: np.log(rmean(fut[(k, s, pn)], mk) / rmean(ref[k], mk)) for k in keys}
                v = np.array(list(lr.values()))
                v = v[np.isfinite(v)]
                q = np.exp(np.percentile(v, [25, 50, 75]))
                mm = np.array([np.mean([lr[k] for k in keys if k[0] == m and np.isfinite(lr[k])]) for m in models])
                gm = np.array([np.mean([lr[k] for k in keys if k[1] == g and np.isfinite(lr[k])]) for g in gcms])
                L.append(f"  {nm:8s} {q[1]:6.2f} [{q[0]:.2f}–{q[2]:.2f}] {np.mean(v > 0):10.0%} │ {v.std(ddof=1):6.2f}"
                         f" {np.nanstd(mm, ddof=1):8.2f} {np.nanstd(gm, ddof=1):11.2f}")
            L.append("")
    L += ["  各火灾模型的远期 SSP3-7.0 全球林地倍增因子（各气候模式平均）：" + "，".join(
        f"{m} {np.exp(np.mean([np.log(rmean(fut[(k, 'ssp370', '远期')], fm) / rmean(ref[k], fm)) for k in keys if k[0] == m])):.2f}"
        for m in models), ""]

    # 逐格点产品
    out = {}
    for s in SCEN:
        for pn in PERIODS:
            with np.errstate(all="ignore"):
                st = np.stack([np.log(np.maximum(fut[(k, s, pn)], 1e-6) / np.maximum(ref[k], 1e-6)) for k in keys])
            st[:, ~fm] = np.nan
            out[f"{s}_{'near' if pn == '近期' else 'far'}_median"] = np.exp(np.nanmedian(st, 0)).astype("float32")
            out[f"{s}_{'near' if pn == '近期' else 'far'}_logsd"] = np.nanstd(st, 0, ddof=1).astype("float32")
    np.savez_compressed(NPZ, lat=G["lat"], lon=G["lon"], forest=fm, combos=np.array([f"{a}|{b}" for a, b in keys]), **out)
    L += ["读法",
          "  · 倍增因子乘在观测的当前林地火灾危险率上（脚本 74 的 GFED5），得到情景下的危险率；σ 即 rem:horizon-scale 的共同因子尺度",
          "  · σ 拆分：模型间 = 各火灾模型（对气候模式平均）之间的标准差；气候模式间 = 各气候模式（对火灾模型平均）之间的标准差",
          "  · 这里是总过火面积在林地格点上的变化，没有区分林地内与林地外的火；严重度（林冠全失的比例）的变化不在其中",
          "  · ISIMIP3b 没有 SSP2-4.5，方案的中间情景用 SSP3-7.0 代替时会偏高"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
