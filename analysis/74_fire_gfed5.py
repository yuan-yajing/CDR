"""74 — 火灾风险（方案 §4.1 Fire risk）：GFED5 林地过火的危险率与空间相关，及其与火险天气 FWI 的关系。

方案原文：火灾危险率由 GFED5（月度过火面积，1997–2020）与火险天气指数得出；相关长度由数据库中
火事件的空间聚集、按 §4.2 的方法估计（潜在场上估，不在指示变量上估）。

数据
----
  GFED5   gfed5/ba/BAyyyymm.nc，0.25°；只用 2001–2020（1997–2000 为 1°，readme 不建议做格点尺度变率分析）
          「Norm」按土地覆盖分层，取林地 1 北方林、2 热带林、3 温带林、17 稀疏北方林；
          毁林火（Defo）、农田火（Crop）、泥炭火（Peat）不计——毁林火是土地利用变化，不是逆转
          GFED5 的纬度是南 → 北，这里翻成北 → 南，与 LUH2、脚本 68、73 一致
  分母    树冠面积 = 格点面积（LUH2 carea）× GFC 2000 年树冠覆盖（与脚本 67 的「树冠面积」同口径）；
          林地格点：树冠 > 10%
  FWI     脚本 73 的逐年指标（日 FWI 均值、95% 分位数、> 30 的天数），0.25°
  对照    GFC × GFW 自然扰动（野火 + 其他自然扰动，脚本 62）在同一 0.25° 格点上

内容
----
  一  危险率：各大区林地年过火比例，与 GFC 自然扰动对照
  二  观测尺度相关：两两相关 ρ̄、地板 1/ρ̄ 随足迹半径的变化（同一批格点上与 GFC 对照）
  三  潜在尺度相关：事件 = 当年林地过火 ≥ 树冠 1%，四分相关反解 + 模拟偏差校正 + 两尺度拟合（脚本 67 的函数）；
      阈值扫描检验高斯 copula；拟合函数在足迹上平均得潜在尺度地板（脚本 70 的做法）
  四  火险天气：大区年过火与 FWI 的相关；格点上扣掉 FWI 后同步性还剩多少；FWI 本身的空间尺度
"""
import os
import glob
import importlib.util as ilu
import numpy as np
import pandas as pd
import xarray as xr
import netCDF4 as nc
from scipy.spatial import cKDTree


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m59 = _load("m59", "59_global_correlation.py")
m67 = _load("m67", "67_latent_two_scale.py")
GFED = "../gfed5/ba"
CACHE = "out/wu/gfed5_forest_annual.npz"
FWI = "out/wu/fwi_annual_025.npz"
SUMMARY = "out/summary_74.txt"
TABLE = "out/wu/fire_latent_two_scale.csv"
FOREST_LCT = [1, 2, 3, 17]
Y0, Y1 = 2001, 2020
THR = 0.01
REGIONS = ("北美", "南美", "欧洲", "非洲", "北亚", "东亚南亚", "大洋洲")


def to025(a):
    """脚本 62/58 的 1/12° 网格（−56°…80°，1632 行）→ 0.25° 全球网格（720 行，北 → 南），3×3 平均。"""
    T, ny, nx = a.shape
    with np.errstate(all="ignore"):
        b = np.nanmean(a.reshape(T, ny // 3, 3, nx // 3, 3), axis=(2, 4))
    out = np.full((T, 720, 1440), np.nan, "float32")
    out[:, 40:40 + ny // 3] = b
    return out


def read_gfed():
    """逐年林地过火面积（km²），(年, 720, 1440)，北 → 南。另存总过火、毁林火作对照。"""
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    years = np.arange(Y0, Y1 + 1)
    acc = {k: np.zeros((len(years), 720, 1440), "float32") for k in ("forest", "total", "defo")}
    for t, y in enumerate(years):
        for m in range(1, 13):
            d = xr.open_dataset(f"{GFED}/BA{y}{m:02d}.nc")
            acc["forest"][t] += np.nan_to_num(d.Norm.isel(time=0).sel(iLCT=FOREST_LCT).sum("iLCT").values)[::-1]
            acc["total"][t] += np.nan_to_num(d.Total.isel(time=0).values)[::-1]
            acc["defo"][t] += np.nan_to_num(d.Defo.isel(time=0).values)[::-1]
            d.close()
        print(f"  GFED5 {y}：林地过火 {acc['forest'][t].sum() / 1e6:.3f} Mkm²，总 {acc['total'][t].sum() / 1e6:.3f} Mkm²",
              flush=True)
    np.savez_compressed(CACHE, years=years, **acc)
    return dict(years=years, **acc)


def load_all():
    g = read_gfed()
    carea = np.ma.filled(nc.Dataset("../luh2/staticData_quarterdeg.nc")["carea"][:], 0.0)
    tc = to025(xr.open_dataset("out/wu/gee_global_8km.nc").tc2000_mean.values[None])[0]
    canopy = carea * np.nan_to_num(tc) / 100.0
    forest = (np.nan_to_num(tc) > 10) & (carea > 0)
    with np.errstate(all="ignore"):
        rate = np.where(forest[None], np.minimum(g["forest"] / np.maximum(canopy, 1e-9)[None], 1.0), np.nan)
    gfc = to025(xr.open_dataset("out/wu/gfc_loss_by_driver_global.nc").sel(year=slice(Y0, Y1)).loss_natural.values)
    with np.errstate(all="ignore"):
        gfc_rate = np.where(forest[None], np.nan_to_num(gfc) * carea[None] / np.maximum(canopy, 1e-9)[None], np.nan)
    f = np.load(FWI)
    k = (f["years"] >= Y0) & (f["years"] <= Y1)
    fwi = {m: f[m][k] for m in ("mean", "p95", "ndays30")}
    lat = 89.875 - 0.25 * np.arange(720)
    lon = -179.875 + 0.25 * np.arange(1440)
    la2 = np.repeat(lat[:, None], 1440, 1)
    lo2 = np.repeat(lon[None, :], 720, 0)
    return dict(rate=rate, gfc=gfc_rate, fwi=fwi, canopy=canopy, forest=forest, la2=la2, lo2=lo2,
                ba=g["forest"], years=g["years"])


def detrend(a):
    T = a.shape[0]
    x = np.arange(T) - (T - 1) / 2
    return a - np.outer(x, (x @ a) / (x @ x))


def rho_curve(r, la, lo, rng, radii=(100, 500, 2000), n_center=40):
    P = m59.xyz(la, lo)
    tree = cKDTree(P)
    cen = rng.choice(len(la), min(n_center, len(la)), replace=False)
    out = {}
    for D in radii:
        v = [m59.rho_pair(r[:, nb]) for nb in tree.query_ball_point(P[cen], 2 * np.sin(D / 6371 / 2)) if len(nb) >= 30]
        v = [x for x in v if np.isfinite(x)]
        out[D] = np.median(v) if len(v) >= 10 else np.nan
    return out


def floor_fit(f, la, lo, rng, radii=(100, 500, 2000), n_center=40, max_sub=1500):
    """拟合的两尺度相关在真实林地格点足迹上的平均（与脚本 70 同法），返回 {D: ρ̄}。"""
    P = m59.xyz(la, lo)
    tree = cKDTree(P)
    cen = rng.choice(len(la), min(n_center, len(la)), replace=False)
    out = {}
    for D in radii:
        v = []
        for nb in tree.query_ball_point(P[cen], 2 * np.sin(D / 6371 / 2)):
            if len(nb) < 30:
                continue
            nb = np.asarray(nb)
            s = nb if nb.size <= max_sub else rng.choice(nb, max_sub, replace=False)
            Q = P[s]
            d = 2 * 6371 * np.arcsin(np.clip(np.sqrt(np.maximum(2 - 2 * Q @ Q.T, 0)) / 2, 0, 1))
            v.append(m67.two_scale(d[~np.eye(len(s), dtype=bool)], f).mean())
        out[D] = np.median(v) if len(v) >= 10 else np.nan
    return out


def events(r, thr):
    E = (r > thr).astype(float)
    ok = (E.mean(0) > 0) & (E.mean(0) < 1)
    return E, ok


def inv(x):
    return "—" if not np.isfinite(x) else (f"{1 / x:.1f}" if x > 0 else "inf")


def at(lg, v, d0):
    return v[np.argmin(np.abs(np.log(lg / d0)))]


def main():
    rng = np.random.default_rng(74)
    S = load_all()
    rate, gfc, fwi, canopy, forest = S["rate"], S["gfc"], S["fwi"], S["canopy"], S["forest"]
    la2, lo2, T = S["la2"], S["lo2"], rate.shape[0]
    L = ["=" * 78, f"74 — 火灾风险：GFED5 林地过火（{Y0}–{Y1}，0.25°）的危险率、空间相关与火险天气", "=" * 78,
         f"林地格点（GFC 2000 树冠 > 10%）{int(forest.sum())} 个；林地过火 = GFED5 Norm 的北方林、热带林、温带林、稀疏北方林", ""]
    mk_of = lambda cn: m59.CONTINENTS[cn](lo2, la2) & forest

    # 一　危险率
    L += ["一　危险率：林地年过火比例（占树冠面积，面积加权），与 GFC 自然扰动（野火 + 其他）对照",
          f"{'大区':8s} {'格点':>6s} {'GFED5 %/yr':>11s} {'有火格点':>8s} {'GFC 自然 %/yr':>13s} {'年序列相关':>10s}"]
    for cn in REGIONS:
        mk = mk_of(cn)
        cw = canopy[mk]
        ba = np.nansum(rate[:, mk] * cw, 1) / cw.sum()
        gn = np.nansum(gfc[:, mk] * cw, 1) / cw.sum()
        anyf = (np.nan_to_num(rate[:, mk]) > 0).any(0).mean()
        L.append(f"{cn:8s} {int(mk.sum()):6d} {ba.mean() * 100:11.3f} {anyf:8.1%} {gn.mean() * 100:13.3f} "
                 f"{np.corrcoef(ba, gn)[0, 1]:+10.2f}")
    L.append("")

    # 二　观测尺度相关
    L += ["二　观测尺度相关（标准化逐年过火率的两两相关 ρ̄；同一批格点：两套数据都非恒定）",
          f"{'大区':8s} {'格点':>6s} │ {'GFED5 ρ̄':>8s} {'1/ρ̄':>6s} {'去趋势':>7s} │ {'GFC ρ̄':>7s} {'1/ρ̄':>6s} │ "
          f"1/ρ̄ @100/500/2000 km：GFED5 ‖ GFC"]
    for cn in REGIONS:
        mk = mk_of(cn)
        r, g = np.nan_to_num(rate[:, mk]), np.nan_to_num(gfc[:, mk])
        ok = (r.std(0) > 0) & (g.std(0) > 0)
        r, g, la, lo = r[:, ok], g[:, ok], la2[mk][ok], lo2[mk][ok]
        if r.shape[1] < 200:
            L.append(f"{cn:8s} {r.shape[1]:6d}  格点太少")
            continue
        a, ad, b = m59.rho_pair(r), m59.rho_pair(detrend(r)), m59.rho_pair(g)
        cr, cg = rho_curve(r, la, lo, rng), rho_curve(g, la, lo, rng)
        L.append(f"{cn:8s} {r.shape[1]:6d} │ {a:8.3f} {inv(a):>6s} {ad:7.3f} │ {b:7.3f} {inv(b):>6s} │ "
                 + "/".join(inv(cr[D]) for D in cr) + " ‖ " + "/".join(inv(cg[D]) for D in cg))
        print(L[-1], flush=True)
    L.append("")


    # 三　潜在尺度相关
    L += ["三　潜在尺度相关（事件 = 当年林地过火 ≥ 树冠的某一比例；四分相关反解）",
          "  1 阈值扫描（同一批格点：≥ 5% 阈值下至少一年有事件、≥ 0.1% 下并非每年都有）；高斯 copula 下 ρL 应与阈值无关",
          f"  {'大区':8s} {'阈值':>6s} {'格点':>6s} {'p中位':>6s}  {'ρL@30':>6s} {'@100':>6s} {'@500':>6s} {'@2000':>6s}"]
    for cn in REGIONS:
        mk = mk_of(cn)
        r = np.nan_to_num(rate[:, mk])
        base = ((r > 0.05).mean(0) > 0) & ((r > 0.001).mean(0) < 1)
        if base.sum() < 300:
            L.append(f"  {cn:8s} 格点太少（{int(base.sum())}）")
            continue
        r, la, lo = r[:, base], la2[mk][base], lo2[mk][base]
        for thr in (0.001, 0.01, 0.05):
            E = (r > thr).astype(float)
            lg, rl, se, n, ri = m67.binned_latent(E, la, lo)
            L.append(f"  {cn:8s} {thr:6.3f} {r.shape[1]:6d} {np.median(E.mean(0)):6.3f}  {at(lg, rl, 30):6.3f}"
                     f" {at(lg, rl, 100):6.3f} {at(lg, rl, 500):6.3f} {at(lg, rl, 2000):6.3f}")
        print(L[-1], flush=True)
    L += ["", f"  2 主口径（阈值 {THR:.0%}）：两尺度拟合，原始 → 模拟偏差校正后；潜在尺度地板 = 拟合函数在足迹上的平均",
          f"  {'大区':8s} {'格点':>6s} {'p中位':>6s}  {'校正 a1':>7s} {'ℓ1':>6s} {'a2':>6s} {'ℓ2':>7s} {'块金':>5s} {'ΔAIC':>6s}"
          f"  ρL校正@30/100/500  地板 1/ρ̄L @100/500/2000 km"]
    rows = []
    for cn in REGIONS:
        mk = mk_of(cn)
        r = np.nan_to_num(rate[:, mk])
        E, ok = events(r, THR)
        if ok.sum() < 300:
            L.append(f"  {cn:8s} 有事件的格点太少（{int(ok.sum())}）")
            continue
        E, la, lo = E[:, ok], la2[mk][ok], lo2[mk][ok]
        p = E.mean(0)
        lg, rl, se, n, ri = m67.binned_latent(E, la, lo)
        f0, _ = m67.fit_ts(lg, rl, se)
        blg, bias = m67.sim_bias(f0, la, lo, p, T, rng)
        rlc = rl - np.interp(np.log(lg), np.log(blg), bias)
        f1, daic = m67.fit_ts(lg, rlc, se)
        fl = floor_fit(f1, la, lo, rng)
        rows.append(dict(continent=cn, M=E.shape[1], p_med=float(np.median(p)), **{f"raw_{k}": v for k, v in f0.items()},
                         **f1, nugget=1 - f1["a1"] - f1["a2"], dAIC=daic,
                         **{f"rhoL_cor_{d0}": at(lg, rlc, d0) for d0 in (30, 100, 500, 2000)},
                         **{f"floorL_{D}": 1 / v for D, v in fl.items()}))
        L.append(f"  {cn:8s} {E.shape[1]:6d} {np.median(p):6.3f}  {f1['a1']:7.3f} {f1['l1']:6.1f} {f1['a2']:6.3f} {f1['l2']:7.0f}"
                 f" {(1 - f1['a1'] - f1['a2']) * 100:4.0f}% {daic:6.1f}  {at(lg, rlc, 30):.3f}/{at(lg, rlc, 100):.3f}/"
                 f"{at(lg, rlc, 500):.3f}  " + "/".join(inv(v) for v in fl.values()))
        print(L[-1], flush=True)
    pd.DataFrame(rows).to_csv(TABLE, index=False, encoding="utf-8-sig")
    L.append("")


    # 四　火险天气
    L += ["四　火险天气 FWI（脚本 73，ERA5 驱动）",
          "  大区年过火（面积加权）与树冠加权的 FWI 年指标的相关；格点上过火率与 FWI p95 的相关（≥ 3 个火年的格点，中位）；",
          "  扣 FWI 后的同步：逐格点把标准化过火率对标准化 FWI p95 做回归，残差的 ρ̄ 与原 ρ̄ 之比；FWI p95 自身的 ρ̄ 与地板",
          f"  {'大区':8s} {'r(均值)':>7s} {'r(p95)':>7s} {'r(>30天)':>8s} {'格点r中位':>9s} │ {'过火 ρ̄':>7s} {'残差 ρ̄':>7s} {'比':>5s} │"
          f" {'FWI ρ̄':>7s}  FWI 1/ρ̄ @100/500/2000 km"]
    for cn in REGIONS:
        mk = mk_of(cn)
        r = np.nan_to_num(rate[:, mk])
        fp = fwi["p95"][:, mk]
        good = np.isfinite(fp).all(0)
        r, fp, cw, la, lo = r[:, good], fp[:, good], canopy[mk][good], la2[mk][good], lo2[mk][good]
        ba = (r * cw).sum(1) / cw.sum()
        reg = {m: np.nansum(fwi[m][:, mk][:, good] * cw, 1) / cw.sum() for m in ("mean", "p95", "ndays30")}
        rr = {m: np.corrcoef(ba, v)[0, 1] for m, v in reg.items()}
        fy = (r > 0).sum(0) >= 3
        okc = fy & (fp.std(0) > 0) & (r.std(0) > 0)          # 封顶为 1 的格点可能每年相同
        zr = (r[:, okc] - r[:, okc].mean(0)) / r[:, okc].std(0, ddof=1)
        zf = (fp[:, okc] - fp[:, okc].mean(0)) / fp[:, okc].std(0, ddof=1)
        cc = (zr * zf).sum(0) / (T - 1)
        res = zr - cc[None] * zf
        a, b = m59.rho_pair(zr), m59.rho_pair(res)
        ff = fp[:, fp.std(0) > 0]
        rf = m59.rho_pair(ff)
        cf = rho_curve(ff, la[fp.std(0) > 0], lo[fp.std(0) > 0], rng)
        L.append(f"  {cn:8s} {rr['mean']:+7.2f} {rr['p95']:+7.2f} {rr['ndays30']:+8.2f} {np.median(cc):+9.2f} │ {a:7.3f} {b:7.3f}"
                 f" {b / a:5.2f} │ {rf:7.3f}  " + "/".join(inv(cf[D]) for D in cf))
        print(L[-1], flush=True)
    L += ["",
          "读法",
          "  · 一与二是观测尺度；方案用的是潜在尺度（三），两者差别与森林自然扰动（脚本 67）的情形相同",
          "  · 三之 1：欧洲、南美、大洋洲的 ρL 随阈值上升，幅度大于估计偏差（脚本 67 的模拟：p 0.30 → 0.045 时 20 km 处偏差 +0.04 → +0.12），"
          "即上尾相依；北美、北亚的上升与偏差相当；非洲、东亚南亚反而下降（无火年比大火年更同步）",
          "  · 四中「比」越小，过火的空间同步越多由火险天气解释；FWI 的地板可视为共享气象条件设下的那一部分",
          "  · GFED5 0.25° 一个格点约 28 km，比脚本 67 的 16 km 网格粗，ℓ1 小于一个格点时估不准"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
