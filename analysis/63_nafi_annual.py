"""63 — 北领地逐年过火（NAFI 250 m），补上 Geoscience Australia 火场数据缺的北领地。

数据（../nafi/tif，脚本 fetch_nafi.sh 下载）
------------------------------------------------
NAFI 不提供逐年火场下载，只有累计产品「2000–Y 年过火次数」FF_2000_Y（Y = 2009…2025）。
相邻两年相减即第 Y 年是否过火：ΔFF ∈ {0, 1}。已核对差值几乎只有 0 和 1（脚本说明见 summary）。
「距上次过火年数」TSLB 各年编码不一致（0、23–27、255 都曾表示未过火），不用。
2000–2009 年只有合计，分不出年份。

网格与时段
----------
  两套 0.0025° 网格（2020 年起向南扩到昆士兰南部），像元对齐，统一放进大网格
  逐年 0/1 → 平均重采样到 EPSG:3577 的 2 km 网格 → 8×8 合并成 16 km，与脚本 47/49 的
  GA 网格完全相同（E0 −2 200 000，N1 −1 040 000）
  NAFI 是日历年；GA 是 7 月–次年 6 月的火年（标为起始年）。北澳火季是旱季（4–11 月），
  落在一个日历年内，但 4–6 月的火在 GA 口径里属于上一火年

输出
----
  out/au_nafi_annual_16km.npz   frac (年, 250, 277)、years、nafi_valid、nt_mask
  out/summary_63.txt            与 GA 在两者都覆盖的区域对照；北领地的危险率与相关地板
"""
import os
import glob
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling, transform_geom
from rasterio.features import rasterize
from rasterio.transform import from_origin
from shapely.geometry import box, mapping

TIF = "../nafi/tif"
OUT = "out/au_nafi_annual_16km.npz"
SUMMARY = "out/summary_63.txt"
GA = "out/au_frac_bushfire_all.npz"
RES = 0.0025
BIG = dict(west=111.999427, north=-9.0, w=17201, h=12400)     # 2020 年起的大网格
FINE, FACTOR = 2000, 8                                         # 与脚本 47/49 相同
E0, E1, N0, N1 = -2_200_000, 2_240_000, -5_040_000, -1_040_000
NXF, NYF = (E1 - E0) // FINE, (N1 - N0) // FINE
TR_FINE = from_origin(E0, N1, FINE, FINE)
# 北领地：西界 129°E、东界 138°E、南界 26°S 都是直线，北为海岸（NAFI 覆盖范围即陆地）
NT_BOX = (129.0, -26.0, 138.0, -10.0)


def ff_file(y):
    """2000–y 年累计过火次数文件（命名不统一）。"""
    yy = f"{y % 100:02d}"
    for pat in (f"FF_2000_{yy}_gda94.tif", f"FF2000_{yy}_gda94.tif", f"FF2000-{y}.tif"):
        f = os.path.join(TIF, pat)
        if os.path.exists(f):
            return f
    raise FileNotFoundError(y)


def read_big(y):
    """读入并放进大网格；返回 (计数, 有效掩膜)。各文件的无数据值不同（99/128/255/无）。"""
    with rasterio.open(ff_file(y)) as s:
        a = s.read(1)
        nd = s.nodata
        c0 = round((s.transform.c - BIG["west"]) / RES)
        r0 = round((BIG["north"] - s.transform.f) / RES)
        assert abs(s.transform.a - RES) < 1e-9
    out = np.zeros((BIG["h"], BIG["w"]), "int16")
    ok = np.zeros((BIG["h"], BIG["w"]), bool)
    v = a.astype("int16")
    good = (a != nd) if nd is not None else np.ones(a.shape, bool)
    good &= v <= 40                                            # 计数不可能超过 26
    out[r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = np.where(good, v, 0)
    ok[r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = good
    return out, ok


def to_16km(burn, valid):
    """0.0025° 的 0/1（无效为 NaN）→ 2 km 平均 → 16 km 平均。"""
    src = np.where(valid, burn.astype("float32"), np.nan)
    tr = from_origin(BIG["west"], BIG["north"], RES, RES)
    dst = np.full((NYF, NXF), np.nan, "float32")
    reproject(src, dst, src_transform=tr, src_crs="EPSG:4283", dst_transform=TR_FINE,
              dst_crs="EPSG:3577", resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
    by, bx = NYF // FACTOR, NXF // FACTOR
    blk = dst[:by * FACTOR, :bx * FACTOR].reshape(by, FACTOR, bx, FACTOR)
    n = np.isfinite(blk).sum((1, 3))
    s = np.nansum(blk, (1, 3))
    return np.where(n >= 0.8 * FACTOR * FACTOR, s / np.maximum(n, 1), np.nan)


def nt_mask_16km():
    g = transform_geom("EPSG:4326", "EPSG:3577", mapping(box(*NT_BOX)))
    m = rasterize([(g, 1)], out_shape=(NYF, NXF), transform=TR_FINE, fill=0, dtype="uint8")
    by, bx = NYF // FACTOR, NXF // FACTOR
    return m[:by * FACTOR, :bx * FACTOR].reshape(by, FACTOR, bx, FACTOR).mean((1, 3)) > 0.5


def build():
    years = list(range(2010, 2026))
    frac, anom = [], []
    prev, pok = read_big(2009)
    for y in years:
        cur, cok = read_big(y)
        d = cur - prev
        ok = pok & cok & (d >= 0) & (d <= 1)
        anom.append(float(((pok & cok) & ~((d >= 0) & (d <= 1))).sum() / max((pok & cok).sum(), 1)))
        frac.append(to_16km((d == 1) & ok, ok))
        print(f"  {y}: 有效像元 {ok.sum():,}  过火比例 {((d == 1) & ok).sum() / ok.sum():.4f}  "
              f"异常差值 {anom[-1]:.5f}", flush=True)
        prev, pok = cur, cok
    frac = np.stack(frac).astype("float32")
    nt = nt_mask_16km()
    np.savez_compressed(OUT, frac=frac, years=np.array(years), nt_mask=nt,
                        nafi_valid=np.isfinite(frac).all(0), anomaly=np.array(anom))
    return frac, np.array(years), nt, np.array(anom)


def main():
    import importlib.util as ilu
    s = ilu.spec_from_file_location("m59", "59_global_correlation.py")
    m59 = ilu.module_from_spec(s)
    s.loader.exec_module(m59)
    if os.path.exists(OUT):
        z = np.load(OUT)
        frac, years, nt, anom = z["frac"], z["years"], z["nt_mask"], z["anomaly"]
    else:
        frac, years, nt, anom = build()
    valid = np.isfinite(frac).all(0)
    g = np.load(GA)
    gfrac, gyears = g["frac"].astype("float64"), g["years"]
    by, bx = frac.shape[1:]
    yy, xx = np.mgrid[0:by, 0:bx]
    x_km = (E0 + (xx + 0.5) * FINE * FACTOR) / 1000.0
    y_km = (N1 - (yy + 0.5) * FINE * FACTOR) / 1000.0
    L = ["=" * 76, "63 — 北领地逐年过火（NAFI 250 m，累计过火次数逐年相减），16 km", "=" * 76,
         f"年份 {years[0]}–{years[-1]}；相邻累计产品差值不在 {{0, 1}} 的像元比例最大 {anom.max():.5f}"
         f"（{years[int(anom.argmax())]} 年）", ""]

    # ---- 一　与 GA 在两者都覆盖的区域（北领地以外的 NAFI 范围）对照
    ov = valid & ~nt
    yrs = [y for y in years if y in gyears]
    nafi_y = frac[[list(years).index(y) for y in yrs]][:, ov]
    L.append("一　与 GA（Bushfire，火年 7 月–次年 6 月）在 NAFI 覆盖、北领地以外的格点对照")
    L.append(f"  共 {ov.sum()} 格；年份 {yrs[0]}–{yrs[-1]}")
    for lag, lab in ((0, "GA 火年 Y（7 月 Y – 6 月 Y+1）"), (1, "GA 火年 Y−1（7 月 Y−1 – 6 月 Y）")):
        gi = [list(gyears).index(y - lag) for y in yrs if (y - lag) in gyears]
        if len(gi) != len(yrs):
            continue
        ga_y = gfrac[gi][:, ov]
        tn, tg = nafi_y.mean(1), ga_y.mean(1)
        r_t = np.corrcoef(tn, tg)[0, 1]
        mn, mg = nafi_y.mean(0), ga_y.mean(0)
        r_c = np.corrcoef(mn, mg)[0, 1]
        L.append(f"  对 {lab}：区域年总量相关 {r_t:+.2f}；格点多年均值相关 {r_c:+.2f}；"
                 f"区域平均年过火比例 NAFI {tn.mean()*100:.2f}% / GA {tg.mean()*100:.2f}%")
    west, east = ov & (x_km < -400), ov & (x_km >= -400)
    for nm, mk in (("西澳北部", west), ("昆士兰", east)):
        if mk.sum() > 50:
            L.append(f"    {nm}（{mk.sum()} 格）：NAFI {frac[:len(yrs)][:, mk].mean()*100:.2f}%/yr，"
                     f"GA {gfrac[[list(gyears).index(y) for y in yrs]][:, mk].mean()*100:.2f}%/yr")
    L.append("")

    # ---- 二　北领地的危险率与相关地板（16 km，与脚本 47、61 同口径）
    r = frac[:, nt & valid].astype("float64")
    burned = (r > 0).any(0)
    r = r[:, burned]
    R, vc, vy, rho_c = m59.decompose(r)
    rb = m59.rho_pair(r)
    L += ["二　北领地（16 km，至少过火一年的格点）",
          f"  格点 {r.shape[1]}（北领地内有效格点 {int((nt & valid).sum())}）；年份 {len(years)}",
          f"  年均过火比例 {r.mean()*100:.2f}%/yr（格点中位 {np.median(r.mean(0))*100:.2f}%）",
          f"  两两相关 ρ̄ = {rb:.4f} → 地板 1/ρ̄ = {1/rb:.1f}；方差加权 ρc = {rho_c:.4f}（只作对照）",
          f"  对照：GA 澳洲其余地区（1990–2024，脚本 61）ρ̄ = 0.0431，1/ρ̄ = 23.2", ""]
    la = y_km[nt & valid][burned]
    lo = x_km[nt & valid][burned]
    L.append("  半径 D 内的 ρ̄（30 个随机中心的中位数，平面距离）：")
    rng = np.random.default_rng(63)
    from scipy.spatial import cKDTree
    P = np.c_[lo, la]
    tree = cKDTree(P)
    cen = rng.choice(len(P), 30, replace=False)
    for D in (100, 250, 500, 1000):
        v = [m59.rho_pair(r[:, nb]) for nb in tree.query_ball_point(P[cen], D) if len(nb) >= 50]
        v = [x for x in v if np.isfinite(x)]
        if len(v) >= 10:
            L.append(f"    D = {D:4d} km：ρ̄ {np.median(v):.4f}，1/ρ̄ {1/np.median(v):6.1f}（{len(v)} 个中心）")
    L += ["", "注：NAFI 为日历年、GA 为 7 月起的火年；北领地以外的对照用于检验两套记录的一致性"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
