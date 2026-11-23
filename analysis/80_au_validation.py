"""80 — 实证验证的第二个地区（方案 §4.6、H7）：澳洲林地火灾的回溯押金检验；同时复核加州的条件化押金。

做法与加州（脚本 34/35）相同，改两处
------------------------------------
1 只算林地：GA 火场（Bushfire，1990 起，16 km，脚本 47 的网格，不含北领地）× GFC 2000 年树冠 > 10% 的格点。
  损失 = 林地格点的过火面积（km²）；火年 Y = Y 年 7 月至 Y+1 年 6 月。2024 火年可能未收齐，不用
2 条件化押金的协变量只用火季开始前已知的信息：
    澳洲  Y 年 6 月的 SPEI-12（覆盖 Y−1 年 7 月至 Y 年 6 月），即火年开始时的干旱状态
    加州  Y 年 5 月的 SPEI-12（火季约 6–11 月之前）
  并与「火季末」的 SPEI 对照（澳洲 Y+1 年 3 月；加州 Y 年 9 月，即脚本 35 与方案 §4.6 现在的做法）。
  火季末的 SPEI 在定押金时还不知道，用它等于偷看结果
检验
----
  滚动：用此前全部年份（至少 10 年）定 β = 0.95 的押金，看当年是否覆盖
  方法：经验分位、对数正态分位、固定比例（历史均值 × 1.18，现行协议的代理，同脚本 34）、
        条件化（log 损失 = a + b·SPEI + ε，押金 = exp(a + b·SPEI + ε 的 95% 分位)）
  评分：覆盖数（只作描述）；分位数评分 QS = mean[(1{y < q} − β)(q − y)]，越小越好，
        报相对对数正态的技巧 1 − QS/QS_对数正态；平均押金 / 平均损失（押金是否靠「一律定高」换来覆盖）；
        Brier 技巧（事件 = 损失超过全期中位）
输出：out/summary_80.txt
"""
import importlib.util as ilu
import numpy as np
import netCDF4 as nc
import cftime
import xarray as xr
from rasterio.warp import transform
from scipy.stats import norm

GA = "out/au_frac_bushfire_all.npz"
NAFI = "out/au_nafi_annual_16km.npz"
SPEI = "../spei/spei12.nc"
SUMMARY = "out/summary_80.txt"
E0, N1, CELL = -2_200_000, -1_040_000, 16_000
BETA, N_MIN = 0.95, 10
CA = dict(lat=(32.5, 42.0), lon=(-124.5, -114.0))


def nearest(grid, v):
    """规则网格（升序或降序）上最近格点的下标。"""
    d = grid[1] - grid[0]
    return np.clip(np.rint((v - grid[0]) / d).astype(int), 0, len(grid) - 1)


def au_forest_cells():
    z = np.load(GA)
    frac, years = z["frac"].astype("float64"), z["years"]
    ny, nx = frac.shape[1:]
    yy, xx = np.mgrid[0:ny, 0:nx]
    X = (E0 + (xx + 0.5) * CELL).ravel()
    Y = (N1 - (yy + 0.5) * CELL).ravel()
    lon, lat = transform("EPSG:3577", "EPSG:4326", X, Y)
    lon, lat = np.array(lon).reshape(ny, nx), np.array(lat).reshape(ny, nx)
    g = xr.open_dataset("out/wu/gee_global_8km.nc")
    il, io = nearest(g.lat.values, lat.ravel()), nearest(g.lon.values, lon.ravel())
    tc = g.tc2000_mean.values[il, io].reshape(ny, nx)
    nt = np.load(NAFI)["nt_mask"]
    forest = (np.nan_to_num(tc) > 10) & ~nt & np.isfinite(frac).all(0)
    land = ~nt & np.isfinite(frac).all(0)
    return frac, years, lat, lon, forest, land


def spei_series(months, lat=None, lon=None, box=None):
    """{(年, 月): 区域平均 SPEI-12}，区域为点集（lat、lon）或经纬框。"""
    d = nc.Dataset(SPEI)
    la, lo = d["lat"][:], d["lon"][:]
    t = d["time"]
    dates = cftime.num2date(t[:], t.units)
    if box is not None:
        il = np.where((la >= box["lat"][0]) & (la <= box["lat"][1]))[0]
        io = np.where((lo >= box["lon"][0]) & (lo <= box["lon"][1]))[0]
        get = lambda k: np.ma.filled(d["spei"][k, il.min():il.max() + 1, io.min():io.max() + 1].astype(float), np.nan)
    else:
        il, io = nearest(np.asarray(la), lat), nearest(np.asarray(lo), lon)
        get = lambda k: np.ma.filled(d["spei"][k].astype(float), np.nan)[il, io]
    out = {}
    for k, dt in enumerate(dates):
        if (dt.year, dt.month) in months:
            out[(dt.year, dt.month)] = float(np.nanmean(get(k)))
    return out


def evaluate(years, loss, cov, start):
    """滚动检验。start：第一个检验年；训练用此前全部年份（至少 N_MIN 年）。返回 {方法: (预测分位, 超中位概率)}。"""
    thr = np.median(loss)
    z = norm.ppf(BETA)
    res = {k: ([], []) for k in ("经验分位", "对数正态", "固定比例", *cov)}
    test = [k for k, y in enumerate(years) if y >= start and k >= N_MIN]
    for k in test:
        h, lh = loss[:k], np.log(loss[:k])
        mu, sd = lh.mean(), lh.std(ddof=1)
        res["经验分位"][0].append(np.quantile(h, BETA))
        res["经验分位"][1].append(np.mean(h > thr))
        res["对数正态"][0].append(np.exp(mu + sd * z))
        res["对数正态"][1].append(1 - norm.cdf((np.log(thr) - mu) / sd))
        res["固定比例"][0].append(h.mean() * 1.18)
        res["固定比例"][1].append(np.mean(h > thr))
        for nm, x in cov.items():
            A = np.c_[np.ones(k), x[:k]]
            coef, *_ = np.linalg.lstsq(A, lh, rcond=None)
            e = lh - A @ coef
            m = coef[0] + coef[1] * x[k]
            res[nm][0].append(np.exp(m + np.quantile(e, BETA)))
            res[nm][1].append(1 - norm.cdf((np.log(thr) - m) / e.std(ddof=2)))
    yt = loss[test]
    obs = (yt > thr).astype(float)
    qs = lambda q: np.mean(((yt < q).astype(float) - BETA) * (q - yt))
    clim = np.mean((obs.mean() - obs) ** 2)
    out = {}
    for nm, (q, p) in res.items():
        q, p = np.array(q), np.array(p)
        out[nm] = dict(q=q, cover=int((yt <= q).sum()), n=len(yt), qs=qs(q), size=q.mean() / yt.mean(),
                       brier=1 - np.mean((p - obs) ** 2) / clim)
    return out, np.array(years)[test], yt


def table(L, title, out):
    L += [title, f"  {'方法':26s} {'覆盖':>7s} {'QS':>9s} {'QS 技巧':>8s} {'押金/损失':>9s} {'Brier 技巧':>10s}"]
    base = out["对数正态"]["qs"]
    for nm, r in out.items():
        L.append(f"  {nm:26s} {r['cover']:3d}/{r['n']:<3d} {r['qs']:9.1f} {1 - r['qs'] / base:+8.2f} {r['size']:9.2f} {r['brier']:+10.2f}")
    L.append("")


def main():
    L = ["=" * 78, "80 — 回溯押金检验：澳洲林地火灾（GA，不含北领地）与加州复核", "=" * 78,
         f"β = {BETA}；训练窗口至少 {N_MIN} 年；覆盖数在这么短的检验期里分辨不了方法，只作描述，主要看 QS", ""]
    frac, years, lat, lon, forest, land = au_forest_cells()
    keep = years <= 2023
    frac, years = frac[keep], years[keep]
    lf = (frac[:, forest] * 256.0).sum(1)
    la_ = (frac[:, land] * 256.0).sum(1)
    months = {(int(y), 6) for y in years} | {(int(y) + 1, 3) for y in years}
    sp = spei_series(months, lat=lat[forest], lon=lon[forest])
    x6 = np.array([sp[(int(y), 6)] for y in years])
    x3 = np.array([sp[(int(y) + 1, 3)] for y in years])
    cov = {"条件化：6 月 SPEI（火季前）": x6, "条件化：次年 3 月（火季末）": x3}
    ll = np.log(lf)
    L += [f"澳洲林地格点（16 km，树冠 > 10%，不含北领地）{int(forest.sum())} 个；火年 {years[0]}–{years[-1]}",
          f"  林地年过火面积：中位 {np.median(lf):.0f} km²，最大 {lf.max():.0f} km²（{years[lf.argmax()]} 火年），"
          f"最小 {lf.min():.0f} km²；1990–1999 年均 {lf[years < 2000].mean():.0f}，2000–2023 年均 {lf[years >= 2000].mean():.0f}",
          f"  log 损失与 SPEI 的相关：6 月 {np.corrcoef(ll, x6)[0, 1]:+.2f}，次年 3 月 {np.corrcoef(ll, x3)[0, 1]:+.2f}"
          "（SPEI 负 = 干，负相关 = 越干烧得越多）", ""]
    out, ty, yt = evaluate(list(years), lf, cov, 2000)
    table(L, "一　澳洲林地，训练自 1990 年，检验 2000–2023 火年", out)
    L.append(f"  {'火年':>5s} {'损失':>7s} {'6月SPEI':>8s} {'经验':>7s} {'对数正态':>8s} {'固定比例':>8s} {'条件(6月)':>9s}  覆盖")
    for k, y in enumerate(ty):
        qq = [out[m]["q"][k] for m in ("经验分位", "对数正态", "固定比例", "条件化：6 月 SPEI（火季前）")]
        L.append(f"  {y:5d} {yt[k]:7.0f} {x6[list(years).index(y)]:+8.2f} " + " ".join(f"{q:8.0f}" for q in qq)
                 + "  " + "".join("O" if yt[k] <= q else "X" for q in qq))
    L.append("")
    s = years >= 2000
    out2, _, _ = evaluate(list(years[s]), lf[s], {k: v[s] for k, v in cov.items()}, 2010)
    table(L, "二　敏感性：训练只从 2000 年起（1990 年代的记录可能不全），检验 2010–2023", out2)
    out3, _, _ = evaluate(list(years), la_, cov, 2000)
    table(L, "三　敏感性：全部土地（不限林地），训练自 1990，检验 2000–2023", out3)

    g = np.load("out/g10_retro.npz")
    cy, ca = g["years"], g["annual"]
    msp = spei_series({(int(y), 5) for y in cy} | {(int(y), 9) for y in cy}, box=CA)
    c5 = np.array([msp[(int(y), 5)] for y in cy])
    c9 = np.array([msp[(int(y), 9)] for y in cy])
    lc = np.log(ca)
    L += [f"加州（CAL FIRE 火场，2000–2024，脚本 34 的逐年面积）：log 损失与 SPEI 的相关 5 月 {np.corrcoef(lc, c5)[0, 1]:+.2f}，"
          f"9 月 {np.corrcoef(lc, c9)[0, 1]:+.2f}", ""]
    out4, _, _ = evaluate(list(cy), ca, {"条件化：5 月 SPEI（火季前）": c5, "条件化：9 月 SPEI（火季末）": c9}, 2010)
    table(L, "四　加州复核：训练自 2000，检验 2010–2024（方案 §4.6 现在用的是 9 月 SPEI）", out4)
    L += ["读法",
          "  · QS（分位数评分）是 95% 分位预测的严格评分，越小越好；QS 技巧 > 0 表示优于无条件对数正态",
          "  · 押金/损失 > 1 越多，说明覆盖靠的是普遍定高；条件化押金的好处应体现在 QS 降低而押金不变大",
          "  · 「火季末」的 SPEI 包含了火季本身的干旱信息，定押金时还不知道；它的成绩是上限，不能作为方法的成绩",
          "  · 固定比例 = 历史均值 × 1.18，是现行协议的组合层面代理（同脚本 34），不是真实缴纳记录"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
