"""77 — 地中海火灾（EFFIS 火场边界，2016–2025）：林地过火的危险率、空间相关与潜在尺度地板。

数据
----
  EFFIS 快速损失评估（RDA）火场边界 modis.ba.poly（../effis，公开下载只含 2016 年起）
    MODIS 250 m；readme：约 30 ha 以上的火都制图，也收部分更小的；不区分野火与计划烧除
    每个火场带 CORINE 土地覆盖比例：阔叶林 BROADLEA、针叶林 CONIFER、混交林 MIXED 等
  国界：Eurostat GISCO CNTR_RG_10M_2020（国家代码与 EFFIS 相同，希腊为 EL）
  林地与树冠：与脚本 67 相同的 1/6°（约 16 km）网格，GFC 2000 树冠 > 10%
口径
----
  地区   地中海五国：葡萄牙 PT、西班牙 ES、法国 FR、意大利 IT、希腊 EL（本土与近岸岛屿，框 −10…30°E、34…52°N）
  年份   2016–2025（10 个完整火季；2026 年未完）
  火场   主口径只用 AREA_HA ≥ 30：2016 年后记录数涨了 17 倍，主要是小火收录变多，不截断会把口径变化当成趋势
  林地过火  火场多边形栅格化到 1/480°，每个像元记该火场的林地比例（阔叶 + 针叶 + 混交），
         汇总到 1/6° 格点，除以树冠面积 = 林地过火比例（与脚本 74 的 GFED5 同口径）
  对照   GFC × GFW 自然扰动（野火 + 其他，脚本 58），2016–2022，同一批格点
内容
----
  一  各国过火面积与林地过火；与 GFC 自然扰动对照
  二  危险率（林地年过火比例）
  三  观测尺度两两相关 ρ̄ 与随足迹半径的地板
  四  潜在尺度：阈值扫描、偏差校正两尺度拟合（T = 10）、地板；与 67（欧洲自然扰动）和 74（欧洲 GFED5 火）对照
"""
import os
import importlib.util as ilu
import numpy as np
import pandas as pd
import pyogrio
import shapely
import xarray as xr
from rasterio.features import rasterize
from rasterio.transform import from_origin


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m59 = _load("m59", "59_global_correlation.py")
m67 = _load("m67", "67_latent_two_scale.py")
m74 = _load("m74", "74_fire_gfed5.py")
SHP = "../effis/layer/effis_layer/modis.ba.poly.shp"
GISCO = "../effis/gisco/CNTR_RG_10M_2020_4326.geojson"
CACHE = "out/wu/effis_med_16km.npz"
SUMMARY = "out/summary_77.txt"
TABLE = "out/wu/effis_med_latent.csv"
MED = ("PT", "ES", "FR", "IT", "EL")
BOX = (-10.0, 34.0, 30.0, 52.0)               # 西、南、东、北
YEARS = np.arange(2016, 2026)
MIN_HA = 30.0
FINE = 80                                      # 每个 1/6° 格点分成 80×80 个 1/480° 像元
FOREST_LC = ("BROADLEA", "CONIFER", "MIXED")
RADII = (100, 250, 500, 1000)


def grid():
    """1/6° 网格（脚本 59 的 load(2)）在框内的部分：行列切片、经纬度、树冠比例、林地掩膜、格点面积、GFC 自然扰动率。"""
    rate, lat, lon, bio, forest, area = m59.load(2)
    assert lat[0] > lat[1]                                     # 北 → 南
    rs = np.where((lat > BOX[1]) & (lat < BOX[3]))[0]
    cs = np.where((lon > BOX[0]) & (lon < BOX[2]))[0]
    sl = (slice(rs[0], rs[-1] + 1), slice(cs[0], cs[-1] + 1))
    g = xr.open_dataset(m59.SRC)
    tc = g.tc2000_mean.values.astype("float64") / 100.0
    ny, nx = tc.shape
    tc = np.nanmean(tc[:ny // 2 * 2, :nx // 2 * 2].reshape(ny // 2, 2, nx // 2, 2), axis=(1, 3))[sl]
    d = abs(lat[1] - lat[0])
    west, north = lon[cs[0]] - d / 2, lat[rs[0]] + d / 2
    return dict(lat=lat[sl[0]], lon=lon[sl[1]], tc=tc, forest=forest[sl], area=area[sl], gfc=rate[:, sl[0], sl[1]],
                west=west, north=north, d=d)


def country_map(G):
    meta, _, wkb, fields = pyogrio.raw.read(GISCO, columns=["CNTR_ID"])
    ids, geoms = fields[0], shapely.from_wkb(wkb)
    ny, nx = G["tc"].shape
    tr = from_origin(G["west"], G["north"], G["d"], G["d"])
    cc = np.zeros((ny, nx), "uint8")
    for k, c in enumerate(MED, 1):
        gs = [geoms[i] for i in np.where(ids == c)[0]]
        cc = np.maximum(cc, rasterize([(g, k) for g in gs], out_shape=(ny, nx), transform=tr, fill=0, dtype="uint8"))
    return cc                                                  # 0 = 不在五国，k = MED[k−1]


def read_fires():
    meta, _, wkb, fields = pyogrio.raw.read(SHP, columns=["FIREDATE", "COUNTRY", "AREA_HA", *FOREST_LC])
    f = pd.DataFrame({n: fields[i] for i, n in enumerate(meta["fields"])})
    f["year"] = pd.to_numeric(f.FIREDATE.str[:4], errors="coerce")
    for c in ("AREA_HA", *FOREST_LC):
        f[c] = pd.to_numeric(f[c], errors="coerce").fillna(0.0)
    f["fshare"] = np.clip(f[list(FOREST_LC)].sum(1) / 100.0, 0, 1)
    f["geom"] = shapely.from_wkb(wkb)
    return f[f.COUNTRY.isin(MED) & f.year.between(YEARS[0], YEARS[-1])].reset_index(drop=True)


def burn_rasters(G, fires):
    """逐年：主口径火场（≥ 30 ha）的林地过火面积占 1/6° 格点面积的比例。"""
    ny, nx = G["tc"].shape
    tr = from_origin(G["west"], G["north"], G["d"] / FINE, G["d"] / FINE)
    out = np.zeros((len(YEARS), ny, nx), "float32")
    for t, y in enumerate(YEARS):
        s = fires[(fires.year == y) & (fires.AREA_HA >= MIN_HA)]
        if len(s) == 0:
            continue
        val = np.maximum(np.round(s.fshare.values * 100), 0).astype("uint8")
        R = rasterize(list(zip(s.geom.values, val)), out_shape=(ny * FINE, nx * FINE), transform=tr, fill=0,
                      dtype="uint8", all_touched=False)
        out[t] = R.reshape(ny, FINE, nx, FINE).sum((1, 3), dtype="uint32") / (100.0 * FINE * FINE)
        print(f"  {y}：火场 {len(s)}，林地过火 {(out[t] * G['area']).sum():.0f} km²", flush=True)
        del R
    return out


def main():
    rng = np.random.default_rng(77)
    G = grid()
    fires = read_fires()
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        burn, cc = z["burn"], z["cc"]
    else:
        cc = country_map(G)
        burn = burn_rasters(G, fires)
        np.savez_compressed(CACHE, burn=burn, cc=cc, years=YEARS)
    la2 = np.repeat(G["lat"][:, None], len(G["lon"]), 1)
    lo2 = np.repeat(G["lon"][None, :], len(G["lat"]), 0)
    fm = G["forest"] & (cc > 0)
    canopy = G["area"] * G["tc"]
    with np.errstate(all="ignore"):
        rate = np.where(fm[None], np.minimum(burn * G["area"][None] / canopy[None], 1.0), np.nan)
    L = ["=" * 78, f"77 — 地中海五国林地火灾（EFFIS 火场边界，{YEARS[0]}–{YEARS[-1]}，1/6°）", "=" * 78,
         f"林地格点（树冠 > 10%，格点中心在五国境内）{int(fm.sum())} 个；主口径火场 ≥ {MIN_HA:.0f} ha", ""]

    # 一　过火面积
    L += ["一　各国年均过火面积（千 ha/年）：全部火场 / ≥ 30 ha / 其中林地（CORINE 阔叶 + 针叶 + 混交）",
          f"{'国家':6s} {'全部':>7s} {'≥30ha':>7s} {'林地':>7s} {'林地占比':>7s} {'火场数/年':>9s} {'≥30ha 火场/年':>12s}"]
    for c in MED + ("合计",):
        s = fires if c == "合计" else fires[fires.COUNTRY == c]
        b = s[s.AREA_HA >= MIN_HA]
        n = len(YEARS)
        L.append(f"{c:6s} {s.AREA_HA.sum() / n / 1e3:7.1f} {b.AREA_HA.sum() / n / 1e3:7.1f} "
                 f"{(b.AREA_HA * b.fshare).sum() / n / 1e3:7.1f} {(b.AREA_HA * b.fshare).sum() / b.AREA_HA.sum():7.1%}"
                 f" {len(s) / n:9.0f} {len(b) / n:12.0f}")
    yr = fires.groupby("year").apply(lambda s: pd.Series({"n_all": len(s), "n30": int((s.AREA_HA >= MIN_HA).sum()),
                                                          "ha30": s.AREA_HA[s.AREA_HA >= MIN_HA].sum()}))
    L.append("  逐年 ≥30 ha 火场数 / 全部火场数 / ≥30 ha 面积（千 ha）："
             + "；".join(f"{y} {int(r.n30)}/{int(r.n_all)}/{r.ha30 / 1e3:.0f}" for y, r in yr.iterrows()))
    cw = canopy[fm]
    i7 = slice(0, 7)                                           # 2016–2022，与 GFC 重叠
    gfc = G["gfc"][2016 - 2001:2023 - 2001][:, fm]
    ef = np.nan_to_num(rate[i7][:, fm])
    se, sg = (ef * cw).sum(1) / cw.sum(), (np.nan_to_num(gfc) * cw).sum(1) / cw.sum()
    L += [f"  对照 2016–2022（同一批林地格点，占树冠面积 %/年）：EFFIS 林地过火 {se.mean() * 100:.3f}，"
          f"GFC 自然扰动 {sg.mean() * 100:.3f}；年序列相关 {np.corrcoef(se, sg)[0, 1]:+.2f}；"
          f"格点多年均值相关 {np.corrcoef(ef.mean(0), np.nan_to_num(gfc).mean(0))[0, 1]:+.2f}", ""]


    # 二　危险率
    sub = {"五国合计": cc > 0, **{c: cc == k for k, c in enumerate(MED, 1)},
           "伊比利亚": (cc == 1) | (cc == 2), "意大利+希腊": (cc == 4) | (cc == 5)}
    L += ["二　危险率：林地年过火比例（占树冠面积，面积加权，%/年）",
          f"{'地区':10s} {'格点':>6s} {'%/年':>7s} {'有火格点':>8s} {'最大年/均值':>10s} {'最大年':>6s}"]
    for nm, m in sub.items():
        mk = fm & m
        r, w = np.nan_to_num(rate[:, mk]), canopy[mk]
        s = (r * w).sum(1) / w.sum()
        L.append(f"{nm:10s} {int(mk.sum()):6d} {s.mean() * 100:7.3f} {(r > 0).any(0).mean():8.1%} {s.max() / s.mean():10.1f}"
                 f" {YEARS[int(s.argmax())]:6d}")
    L.append("")

    # 三　观测尺度相关
    L += ["三　观测尺度相关（标准化逐年林地过火比例的两两相关 ρ̄；只用有变化的格点）",
          f"{'地区':10s} {'格点':>6s} {'ρ̄':>7s} {'1/ρ̄':>6s}  1/ρ̄ @" + "/".join(str(D) for D in RADII) + " km"]
    for nm in ("五国合计", "伊比利亚", "意大利+希腊", "FR"):
        mk = fm & sub[nm]
        r = np.nan_to_num(rate[:, mk])
        ok = r.std(0) > 0
        r, la, lo = r[:, ok], la2[mk][ok], lo2[mk][ok]
        if r.shape[1] < 100:
            L.append(f"{nm:10s} {r.shape[1]:6d}  格点太少")
            continue
        a = m59.rho_pair(r)
        cr = m74.rho_curve(r, la, lo, rng, radii=RADII)
        L.append(f"{nm:10s} {r.shape[1]:6d} {a:7.3f} {m74.inv(a):>6s}  " + "/".join(m74.inv(cr[D]) for D in RADII))
        print(L[-1], flush=True)
    L.append("")


    # 四　潜在尺度
    T = len(YEARS)
    L += ["四　潜在尺度相关（事件 = 当年林地过火 ≥ 树冠的某一比例；四分相关反解，T = 10 年）",
          "  1 阈值扫描（五国合计；同一批格点：≥ 5% 下至少一年有事件、≥ 0.1% 下并非每年都有）",
          f"  {'阈值':>6s} {'格点':>6s} {'p中位':>6s}  {'ρL@20':>6s} {'@100':>6s} {'@500':>6s} {'@1000':>6s}"]
    mk = fm & sub["五国合计"]
    r = np.nan_to_num(rate[:, mk])
    bs = ((r > 0.05).mean(0) > 0) & ((r > 0.001).mean(0) < 1)
    rb, lab, lob = r[:, bs], la2[mk][bs], lo2[mk][bs]
    for thr in (0.001, 0.01, 0.05):
        E = (rb > thr).astype(float)
        lg, rl, se_, n, ri = m67.binned_latent(E, lab, lob)
        L.append(f"  {thr:6.3f} {rb.shape[1]:6d} {np.median(E.mean(0)):6.3f}  {m74.at(lg, rl, 20):6.3f}"
                 f" {m74.at(lg, rl, 100):6.3f} {m74.at(lg, rl, 500):6.3f} {m74.at(lg, rl, 1000):6.3f}")
        print(L[-1], flush=True)
    L += ["", f"  2 主口径（阈值 {m74.THR:.0%}）：偏差校正后的两尺度拟合与地板 1/ρ̄L",
          f"  {'地区':10s} {'格点':>6s} {'p中位':>6s}  {'a1':>6s} {'ℓ1':>6s} {'a2':>6s} {'ℓ2':>7s} {'块金':>5s} {'ΔAIC':>6s}"
          "  地板 @" + "/".join(str(D) for D in RADII) + " km"]
    rows = []
    for nm in ("五国合计", "伊比利亚", "意大利+希腊"):
        mk = fm & sub[nm]
        r = np.nan_to_num(rate[:, mk])
        E, ok = m74.events(r, m74.THR)
        if ok.sum() < 300:
            L.append(f"  {nm:10s} 有事件的格点太少（{int(ok.sum())}）")
            continue
        E, la, lo = E[:, ok], la2[mk][ok], lo2[mk][ok]
        p = E.mean(0)
        lg, rl, se_, n, ri = m67.binned_latent(E, la, lo)
        f0, _ = m67.fit_ts(lg, rl, se_)
        blg, bias = m67.sim_bias(f0, la, lo, p, T, rng)
        f1, daic = m67.fit_ts(lg, rl - np.interp(np.log(lg), np.log(blg), bias), se_)
        fl = m74.floor_fit(f1, la, lo, rng, radii=RADII)
        rows.append(dict(region=nm, M=E.shape[1], p_med=float(np.median(p)), **f1, nugget=1 - f1["a1"] - f1["a2"],
                         dAIC=daic, **{f"floorL_{D}": 1 / v for D, v in fl.items()}))
        L.append(f"  {nm:10s} {E.shape[1]:6d} {np.median(p):6.3f}  {f1['a1']:6.3f} {f1['l1']:6.1f} {f1['a2']:6.3f}"
                 f" {f1['l2']:7.0f} {(1 - f1['a1'] - f1['a2']) * 100:4.0f}% {daic:6.1f}  " + "/".join(m74.inv(v) for v in fl.values()))
        print(L[-1], flush=True)
    pd.DataFrame(rows).to_csv(TABLE, index=False, encoding="utf-8-sig")
    L += ["  对照：欧洲林地自然扰动（67/70，2001–2022）地板 @100/250/500/1000 km = 2.9/4.5/7.0/12.1；",
          "        欧洲 GFED5 林地火（74，2001–2020）@100/500 km = 3.5/8.7",
          "",
          "读法",
          "  · 只有 10 年：危险率和短程相关可用；长程分量（a2、ℓ2）主要由 2017、2022、2025 几个大火年决定，误差大",
          "  · 偏差校正按 T = 10 模拟，已计入短记录造成的高估，但不能消除抽样误差",
          "  · EFFIS 不区分野火与计划烧除；林地比例来自 CORINE，按火场整体分摊到各像元"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
