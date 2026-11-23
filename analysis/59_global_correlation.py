"""59 — 全球自然扰动的共同年份效应与空间相关：两个分散化上界在哪里成立。

数据：out/wu/gee_global_8km.nc 的 loss_nat_gfw（GFC v1.10 × GFW 驱动因子野火 + 其他自然扰动，
      1/12°，2001–2022，脚本 58）。

口径与脚本 47/48 相同
--------------------
  r(s,t)   格点年自然扰动率。分母用冠层面积（格点面积 × 2000 年平均树冠覆盖度）；
           47/48 用森林像元数，全球数据没有逐像元森林掩膜，冠层面积是最接近的替代
  残差     r'(s,t) = r(s,t) − 该格点的时间均值
  var_cell 各格点残差时间方差的均值；var_year 区域平均残差的年际方差
  ρc       两两平均相关 ρ̄ = (ρ̂·M − 1)/(M − 1)，ρ̂ = var_year / var_cell（扣有限样本项）；
           共同冲击界 1/ρc
  变差函数 保留年效应的残差变差函数，拟合 nugget + Matérn（ν ∈ {0.5, 1, 1.5, 2}），
           得 ℓ；空间界 Cν·A/ℓ²，Cν = 1/(4πν)，A 为有效格点总面积
  有效格点 林地（树冠 > 10%）且期内至少一年有自然扰动；与 47 的「至少烧过一年」相同

与 47/48 不同之处
----------------
  · 距离为球面距离；配对按「每个锚点只配 400 km 内的邻居」抽，否则大陆尺度上短距离点对太少
  · 尺度两档：1/12°（约 8 km）与 2×2 合并的 1/6°（约 16 km，与 47/48 的 16 km 可比）
  · 时段两档：2001–2022 与 2001–2014。GFC 在 2015 年换算法与传感器，可能人为制造
    「共同年份」信号；两档 ρc 差别大的区域要当心
  · 窗口：每个区域再切 5°×5° 窗口各算 ρc，看 ρc 是否随区域大小变化（理论里地板与面积无关
    的前提是 ρc 不随面积变）
  · 潜在尺度：ρc 是扰动率的 Pearson 相关。方案的闭式（Vasicek 型）要的是潜在高斯相关 ρL，
    按单因子模型 Φ2(c,c;ρL) − p² = ρc·p(1−p)（c = Φ⁻¹(p)）反解。格点损失是面积分数而非
    0/1 指示变量，这个换算是近似
"""
import os
import importlib.util as ilu
import numpy as np
import xarray as xr
from scipy.spatial import cKDTree
from scipy.stats import norm, multivariate_normal
from scipy.optimize import brentq

SRC = "out/wu/gee_global_8km.nc"
SUMMARY = "out/summary_59.txt"
TABLE = "out/wu/global_correlation.csv"
R_EARTH = 6371.0
MAXLAG_KM, NBIN, N_PAIRS = 400.0, 36, 600_000
MIN_CELLS = 300
WIN_DEG, WIN_MIN = 5.0, 100
PERIODS = {"2001–2022": slice(None), "2001–2014": slice(0, 14)}
FOREST_BIOMES = {1: "热带湿润阔叶林", 2: "热带干旱阔叶林", 4: "温带阔叶混交林", 5: "温带针叶林",
                 6: "北方林", 7: "热带草原稀树", 11: "苔原", 12: "地中海林地"}
CONTINENTS = {   # 经纬度框，粗分；(lon, lat) → bool
    "北美": lambda lo, la: (lo < -50) & (la > 15),
    "南美": lambda lo, la: (lo < -30) & (la <= 15),
    "欧洲": lambda lo, la: (lo >= -30) & (lo < 60) & (la >= 35),
    "非洲": lambda lo, la: (lo >= -30) & (lo < 60) & (la < 35),
    "北亚": lambda lo, la: (lo >= 60) & (la >= 50),
    "东亚南亚": lambda lo, la: (lo >= 60) & (la < 50) & ~((lo >= 110) & (la < -10)),
    "大洋洲": lambda lo, la: (lo >= 110) & (la < -10),
}
rng = np.random.default_rng(59)

_s = ilu.spec_from_file_location("e7", "07_efda_rho_for_sigmaR.py")
e7 = ilu.module_from_spec(_s)
_s.loader.exec_module(e7)


def load(k):
    """返回 rate(T, ny, nx)、lat、lon、biome、林地掩膜、格点面积 km²；k = 1（1/12°）或 2（1/6°）。"""
    g = xr.open_dataset(SRC)
    loss = g.loss_nat_gfw.values.astype("float64")             # 格点面积分数
    tc = g.tc2000_mean.values.astype("float64") / 100.0
    bio = g.biome.values
    lat, lon = g.lat.values, g.lon.values
    if k > 1:
        T, ny, nx = loss.shape
        ny2, nx2 = ny // k * k, nx // k * k
        blk = lambda a: a[..., :ny2, :nx2].reshape(a.shape[:-2] + (ny2 // k, k, nx2 // k, k))
        loss = np.nanmean(blk(loss), axis=(-3, -1))
        tc = np.nanmean(blk(tc), axis=(-3, -1))
        b4 = blk(bio).transpose(0, 2, 1, 3).reshape(ny2 // k, nx2 // k, k * k)
        bio = np.array([[np.bincount(v[np.isfinite(v)].astype(int), minlength=15).argmax()
                         if np.isfinite(v).any() else -1 for v in row] for row in b4], float)
        lat = lat[:ny2].reshape(-1, k).mean(1)
        lon = lon[:nx2].reshape(-1, k).mean(1)
    forest = tc > 0.10
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(forest[None], loss / np.where(forest, tc, 1), np.nan)
    d = np.deg2rad(abs(lat[1] - lat[0]))
    area = (R_EARTH * d) * (R_EARTH * d * np.cos(np.deg2rad(lat)))[:, None] * np.ones(len(lon))[None]
    return rate, lat, lon, bio, forest, area


def latent_rho(rho_c, p):
    """单因子高斯：Φ2(c,c;ρ) − p² = ρc·p(1−p)，c = Φ⁻¹(p)，反解 ρ。"""
    from scipy.integrate import quad
    if not (0 < p < 1) or rho_c <= 0:
        return np.nan
    c = norm.ppf(p)
    def phi2(r):
        f = lambda z: norm.pdf(z) * norm.cdf((c - np.sqrt(r) * z) / np.sqrt(1 - r)) ** 2
        return quad(f, -9, 9, limit=400, epsabs=1e-14)[0]
    target = rho_c * p * (1 - p) + p * p
    lo, hi = 1e-8, 0.999
    if phi2(hi) < target:
        return hi
    return brentq(lambda r: phi2(r) - target, lo, hi, xtol=1e-6)


def xyz(la, lo):
    la, lo = np.deg2rad(la), np.deg2rad(lo)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def variogram_sphere(R, la, lo, n_anchor=2000, per_bin=10):
    """R: (T, M) 残差。按距离分箱分层抽点对（每个锚点每箱至多 per_bin 对），球面距离 km。"""
    P = xyz(la, lo)
    tree = cKDTree(P)
    M = len(la)
    anc = rng.choice(M, min(n_anchor, M), replace=False)
    rad = 2 * np.sin(MAXLAG_KM / R_EARTH / 2)
    edges = np.linspace(0, MAXLAG_KM, NBIN + 1)
    I, J, D = [], [], []
    for a, nb in zip(anc, tree.query_ball_point(P[anc], rad)):
        nb = np.asarray([b for b in nb if b != a])
        if nb.size == 0:
            continue
        d = 2 * R_EARTH * np.arcsin(np.clip(np.linalg.norm(P[nb] - P[a], axis=1) / 2, 0, 1))
        bi = np.digitize(d, edges) - 1
        for b in np.unique(bi):
            s = np.where(bi == b)[0]
            s = rng.choice(s, min(per_bin, s.size), replace=False)
            I.append(np.full(s.size, a)); J.append(nb[s]); D.append(d[s])
    I, J, D = np.concatenate(I), np.concatenate(J), np.concatenate(D)
    sq = 0.5 * np.mean((R[:, I] - R[:, J]) ** 2, axis=0)
    idx = np.digitize(D, edges) - 1
    lag, gam = [], []
    for b in range(NBIN):
        s = idx == b
        if s.sum() >= 200:
            lag.append(D[s].mean()); gam.append(sq[s].mean())
    return np.array(lag), np.array(gam)


def decompose(rate_tm):
    """rate_tm: (T, M)。返回残差、var_cell、var_year、ρc。

    var_year / var_cell = ρ̄ + (1 − ρ̄)/M，ρ̄ 为两两相关的（按方差加权的）平均。
    M 个项目时 Meff 恰为 var_cell / var_year；M → ∞ 的地板是 1/ρ̄。
    这里返回 ρ̄ = (ρ̂·M − 1)/(M − 1)：区域 M 上千时与 ρ̂ 无别，半径 100 km 内 M 约百，
    不扣会把 ρc 抬高约 0.01，与 ρc 本身同量级。47/48 的 M 也上千，原值不受影响。
    """
    T, M = rate_tm.shape
    R = rate_tm - rate_tm.mean(0, keepdims=True)
    var_cell = float(np.mean(np.var(R, axis=0, ddof=0)) * T / (T - 1.0))
    var_year = float(np.var(R.mean(axis=1), ddof=1))
    if not var_cell > 0:
        return R, var_cell, var_year, np.nan
    rho_hat = var_year / var_cell
    return R, var_cell, var_year, (rho_hat * M - 1.0) / (M - 1.0)


def rho_pair(rate_tm):
    """标准化后的两两相关平均 ρ̄（等权），即方案推论 equicorrelated 里的 ρ̄。

    ρc（方差加权）≈ ρ̄ × h，h = ((Σσ)²/Σσ² − 1)/(M − 1) 衡量格点方差的不均匀；
    方案的 Rayleigh 商 M_eff 在 M → ∞ 时趋于 1/ρ̄，不是 1/ρc。
    """
    R = rate_tm - rate_tm.mean(0, keepdims=True)
    s = R.std(0, ddof=1)
    ok = s > 0
    return decompose(R[:, ok] / s[ok])[3]


def region_stats(rate, la2, lo2, area, mask, ysl, fit=True):
    r = rate[ysl][:, mask]                                   # (T, M)
    ok = np.isfinite(r).all(0) & (np.nanmax(r, 0) > 0)
    r, la, lo, ar = r[:, ok], la2[mask][ok], lo2[mask][ok], area[mask][ok]
    M = r.shape[1]
    if M < MIN_CELLS:
        return None
    R, vc, vy, rho = decompose(r)
    rb = rho_pair(r)
    p = float(np.clip(r.mean(), 1e-9, 0.5))
    p_med = float(np.clip(np.median(r.mean(0)), 1e-9, 0.5))
    sd = R.std(0, ddof=1)
    h = ((sd.sum() ** 2 / (sd ** 2).sum()) - 1) / (M - 1)
    out = dict(M=M, A=float(ar.sum()), p=p, p_med=p_med, rho_c=rho, inv=1 / rho if rho > 0 else np.inf,
               rho_bar=rb, inv_bar=1 / rb if rb > 0 else np.inf, h=h,
               rho_L=latent_rho(rb, p_med))
    # 5° 窗口内的 ρc
    key = np.floor(la / WIN_DEG) * 1000 + np.floor(lo / WIN_DEG)
    wr = []
    for k in np.unique(key):
        s = key == k
        if s.sum() >= WIN_MIN:
            wr.append(decompose(r[:, s])[3])
    wr = np.array([w for w in wr if np.isfinite(w)])
    out.update(n_win=len(wr), win_med=float(np.median(wr)) if len(wr) else np.nan,
               win_q25=float(np.percentile(wr, 25)) if len(wr) else np.nan,
               win_q75=float(np.percentile(wr, 75)) if len(wr) else np.nan)
    if fit:
        lag, gam = variogram_sphere(R, la, lo)
        f = e7.fit_matern_floor(lag, gam, vc) if len(lag) > 4 else None
        if f:
            cnu = 1 / (4 * np.pi * f["nu"])
            sb = cnu * out["A"] / f["ell"] ** 2
            out.update(nu=f["nu"], ell=f["ell"], nug=f["nugget"] / (f["nugget"] + f["psill"]),
                       sbound=sb, binds="共同冲击" if out["inv"] < sb else "空间",
                       ell_edge=f["ell"] <= 0.6 or f["ell"] >= 790)
    return out


RADII = (50, 100, 250, 500, 1000, 2000)          # km
N_CENTER = 60


def radius_curve(rate, la2, lo2, mask, ysl):
    """在区域内随机取中心，统计半径 D 内的 ρc，返回 {D: (中位, 25%, 75%, 样本数)}。

    直接检验「1/ρc 地板与面积无关」：若 ρc 随 D 增大而下降，地板就取决于组合覆盖的范围。
    """
    r = rate[ysl][:, mask]
    ok = np.isfinite(r).all(0) & (np.nanmax(r, 0) > 0)
    r, la, lo = r[:, ok], la2[mask][ok], lo2[mask][ok]
    if r.shape[1] < MIN_CELLS:
        return None
    P = xyz(la, lo)
    tree = cKDTree(P)
    cen = rng.choice(r.shape[1], min(N_CENTER, r.shape[1]), replace=False)
    out = {}
    for D in RADII:
        rad = 2 * np.sin(D / R_EARTH / 2)
        nbs = [nb for nb in tree.query_ball_point(P[cen], rad) if len(nb) >= 50]
        v = np.array([decompose(r[:, nb])[3] for nb in nbs])
        u = np.array([rho_pair(r[:, nb]) for nb in nbs])
        ok = np.isfinite(v) & np.isfinite(u)
        v, u = v[ok], u[ok]
        if len(v) >= 10:
            out[D] = (np.median(v), np.percentile(v, 25), np.percentile(v, 75), len(v),
                      np.median(u), np.percentile(u, 25), np.percentile(u, 75))
        else:
            out[D] = (np.nan, np.nan, np.nan, len(v), np.nan, np.nan, np.nan)
    return out


def main():
    import pandas as pd
    rows, curves = [], []
    for k, lab in ((2, "1/6°"), (1, "1/12°")):
        rate, lat, lon, bio, forest, area = load(k)
        la2 = np.repeat(lat[:, None], len(lon), 1)
        lo2 = np.repeat(lon[None, :], len(lat), 0)
        for pname, ysl in PERIODS.items():
            for cn, cf in CONTINENTS.items():
                cm = cf(lo2, la2) & forest
                for b, bn in [(0, "全部林地")] + list(FOREST_BIOMES.items()):
                    m = cm if b == 0 else cm & (bio == b)
                    st = region_stats(rate, la2, lo2, area, m, ysl, fit=(pname == "2001–2022"))
                    if st:
                        rows.append(dict(scale=lab, period=pname, continent=cn, biome=bn, **st))
                        if lab == "1/6°" and b in (0, 6):
                            rc = radius_curve(rate, la2, lo2, m, ysl)
                            for D, (md, q1, q3, n, ub, u1, u3) in (rc or {}).items():
                                curves.append(dict(period=pname, continent=cn, biome=bn, D_km=D,
                                                   rho_med=md, rho_q25=q1, rho_q75=q3, n=n,
                                                   rbar_med=ub, rbar_q25=u1, rbar_q75=u3))
                        print(f"{lab:5s} {pname} {cn:6s} {bn:8s} M={st['M']:6d} ρc={st['rho_c']:.4f}"
                              f" 1/ρc={st['inv']:7.1f} ρ̄={st['rho_bar']:.4f} 1/ρ̄={st['inv_bar']:6.1f} ρL={st['rho_L']:.3f}"
                              + (f" ℓ={st['ell']:6.1f} km 空间界={st['sbound']:9.0f} → {st['binds']}"
                                 if 'ell' in st else ""), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TABLE, index=False, encoding="utf-8-sig")
    cv = pd.DataFrame(curves)
    cv.to_csv(TABLE.replace(".csv", "_radius.csv"), index=False, encoding="utf-8-sig")
    report(df, cv)
    return df, cv


def report(df, cv):
    L = ["=" * 78, "59 — 全球自然扰动的共同年份效应与空间相关（GFC × GFW，脚本 58 数据）", "=" * 78, "",
         "两种相关口径（区别见 rho_pair 的说明）：",
         "  ρ̄   标准化后两两相关的等权平均，即方案推论 equicorrelated 的 ρ̄；M_eff 的地板是 1/ρ̄",
         "  ρc  方差加权（var_year/var_cell，47/48 与方案 def:common-shock 的估计式）≈ ρ̄ × h；",
         "      h 衡量格点方差的不均匀；1/ρc 比正确的地板 1/ρ̄ 高 ρ̄/ρc 倍（相关与方差无关时约 1/h 倍）", ""]
    def tab(sub, title):
        L.append(title)
        L.append(f"{'大区':6s} {'生物群区':8s} {'格点':>6s} {'p中位%/yr':>9s} {'ρ̄':>7s} {'1/ρ̄':>5s} {'ρc':>7s} {'1/ρc':>5s}"
                 f" {'h':>5s} {'ρL':>6s} {'ℓ km':>6s} {'块金':>5s} {'空间界':>8s} {'起作用':>6s}")
        for _, r in sub.iterrows():
            ell = f"{r.ell:6.1f}" if np.isfinite(r.get("ell", np.nan)) else "     -"
            sb = r.get("sbound", np.nan)
            binds = "-" if not np.isfinite(sb) else ("共同冲击" if r.inv_bar < sb else "空间")
            L.append(f"{r.continent:6s} {r.biome:8s} {r.M:6d} {r.p_med*100:9.4f} {r.rho_bar:7.4f} {r.inv_bar:5.0f}"
                     f" {r.rho_c:7.4f} {r.inv:5.0f} {r.h:5.2f} {r.rho_L:6.3f} {ell} {r.get('nug', np.nan)*100:4.0f}%"
                     f" {sb:8.0f} {binds:>6s}")
        L.append("")
    main = df[(df.scale == "1/6°") & (df.period == "2001–2022")]
    tab(main, "一　主表：1/6°（约 16 km，与脚本 47/48 同尺度），2001–2022；「起作用」按 1/ρ̄ 与空间界比较")
    unres = main[(main.ell < 16) | main.ell_edge.astype(bool)] if "ell" in main else main.iloc[:0]
    L += [f"1/ρ̄ 范围 {main.inv_bar.min():.0f}–{main.inv_bar.max():.0f}，中位 {main.inv_bar.median():.0f}；"
          f"1/ρc 中位 {main.inv.median():.0f}；h 中位 {main.h.median():.2f}（范围 {main.h.min():.2f}–{main.h.max():.2f}）",
          f"ℓ 小于格点尺度或顶到拟合边界的 {len(unres)} 个（空间界不可信）", ""]
    key = ["continent", "biome"]
    a = main.set_index(key).rho_bar
    b = df[(df.scale == "1/6°") & (df.period == "2001–2014")].set_index(key).rho_bar
    j = (b / a).dropna()
    L += ["二　时段敏感性：ρ̄(2001–2014) / ρ̄(2001–2022)，1/6°",
          f"  中位 {j.median():.2f}，范围 {j.min():.2f}–{j.max():.2f}；> 1.5 或 < 0.67 的："
          + "，".join(f"{c}{bn} {v:.2f}" for (c, bn), v in j.items() if v > 1.5 or v < 0.67), ""]
    c8 = df[(df.scale == "1/12°") & (df.period == "2001–2022")].set_index(key).rho_bar
    s = (c8 / a).dropna()
    L += ["三　尺度敏感性：ρ̄(1/12°) / ρ̄(1/6°)，2001–2022",
          f"  中位 {s.median():.2f}，范围 {s.min():.2f}–{s.max():.2f}", ""]
    L.append("四　ρ̄ 随组合覆盖半径 D 的变化（1/6°，2001–2022，60 个随机中心的中位数；括号内为 1/ρ̄）")
    L.append(f"{'大区':6s} {'生物群区':8s} " + " ".join(f"{D:>13d}" for D in RADII))
    for (cn, bn), g in cv[cv.period == "2001–2022"].groupby(key, sort=False):
        g = g.set_index("D_km").rbar_med
        L.append(f"{cn:6s} {bn:8s} " + " ".join(
            f"{g.get(D, np.nan):7.4f}({1/g.get(D, np.nan):4.0f})" if np.isfinite(g.get(D, np.nan)) else f"{'-':>13s}"
            for D in RADII))
    L.append("")
    L.append("  对数斜率 d ln ρ̄ / d ln D（100–2000 km）；对照方差加权 ρc 的斜率：")
    for (cn, bn), g in cv[cv.period == "2001–2022"].groupby(key, sort=False):
        g = g.set_index("D_km")
        x = [D for D in RADII if D >= 100 and g.rbar_med.get(D, 0) > 0 and g.rho_med.get(D, 0) > 0]
        if len(x) >= 4:
            k1 = np.polyfit(np.log(x), np.log([g.rbar_med[D] for D in x]), 1)[0]
            k2 = np.polyfit(np.log(x), np.log([g.rho_med[D] for D in x]), 1)[0]
            L.append(f"    {cn:6s} {bn:8s} ρ̄ {k1:+.2f}   ρc {k2:+.2f}")
    L += ["",
          "读法",
          "  · 1/ρ̄ 是等权组合在该范围内无论摊多少项目都降不下去的有效独立数上限",
          "  · 若 ρ̄ 随 D 下降，「地板与面积无关」只在固定覆盖范围内成立，扩大地理范围仍能分散",
          "  · ρL 由 ρ̄ 与格点年扰动率中位数按单因子高斯反解，是代入方案闭式的潜在相关（近似）"]
    text = "\n".join(L)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")

if __name__ == "__main__":
    main()
