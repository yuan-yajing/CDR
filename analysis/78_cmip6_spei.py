"""78 — 干旱风险的未来部分（方案 §4.1 Drought risk）：由 CMIP6 计算 SPEI-12，Penman–Monteith 蒸散，
并用模式表层土壤水 mrsos 作对照。

为什么用 Penman–Monteith
------------------------
方案的观测段是 SPEIbase v2.11，由 CRU TS 4.09 的降水与潜在蒸散算出；CRU TS 的潜在蒸散是
FAO-56 Penman–Monteith。未来段用同一公式，观测与未来才是同一个指数。
已知局限：FAO-56 的表面阻力固定（70 s/m），不含 CO₂ 升高使气孔关闭的效应，会高估未来变干；
故另用模式土壤水 mrsos（方案「或直接用土壤水」）对照。

做法
----
  模式   Pangeo CMIP6（gs://cmip6，经代理读取），Amon：pr tas hurs sfcWind rsds rsus rlds rlus，
         historical + ssp126 / ssp245 / ssp585 齐全的同一成员（r1i1p1f1 优先），共 24 个模式
  PET    FAO-56：ET0 = [0.408Δ Rn + γ·900/(T+273)·u2·(es − ea)] / [Δ + γ(1 + 0.34 u2)]，mm/天
         Rn = rsds − rsus + rlds − rlus（W/m² × 0.0864 → MJ/m²/天），G = 0（月尺度）；
         es 用月均温（FAO-56 建议用最高、最低温各自的 es 平均，此处略低估 es − ea）；
         ea = es·hurs/100；u2 = 0.748·sfcWind（10 m → 2 m）；γ 取海平面气压 101.3 kPa 下的 0.0674 kPa/°C
         （高原上 γ 偏大；SPEI 在各格点相对自身基准期标准化，常数偏差大部分抵消）
  SPEI   D = P − PET，12 个月滑动和；每个格点、每个日历月，在基准期 1985–2014 拟合三参数
         log-logistic（无偏概率加权矩，Beguería 2014），未来值用同一参数转成标准正态分位数
  时段   基准 1985–2014；近期 2021–2050；远期 2071–2100
  指标   f15 = SPEI-12 ≤ −1.5 的月份比例（基准期按构造约 0.067）；
         y15 = 至少有一个月 ≤ −1.5 的年份比例；SPEI-12 均值；P、PET 的变化（%）
  土壤水 mrsos（表层约 10 cm），每个日历月以基准期的 10% 分位为阈，f10 = 低于阈值的月份比例（基准 0.10）
  网格   在模式原生网格上算，指标双线性插值到 1°；陆地 = SPEIbase 有值的格点
输出：out/wu/cmip6_spei/<模式>.npz（逐模式），out/summary_78.txt
运行：需设 HTTPS_PROXY（直连 Google 云存储约 0.1 MB/s，代理约 4 MB/s）
"""
import os
import re
import sys
import time
import warnings
import importlib.util as ilu
import numpy as np
import pandas as pd
import xarray as xr
import gcsfs
from scipy.special import gamma as G
from scipy.stats import norm

warnings.filterwarnings("ignore")
CAT = "out/wu/pangeo-cmip6.csv"
DIR = "out/wu/cmip6_spei"
SUMMARY = "out/summary_78.txt"
SPEIBASE = "../spei/spei12.nc"
EXP = ("historical", "ssp126", "ssp245", "ssp585")
SCEN = EXP[1:]
VARS = ("pr", "tas", "hurs", "sfcWind", "rsds", "rsus", "rlds", "rlus")
REF = (1985, 2014)
PERIODS = {"近期": (2021, 2050), "远期": (2071, 2100)}
LAT1 = np.arange(-89.5, 90, 1.0)
LON1 = np.arange(-179.5, 180, 1.0)
GAMMA = 0.000665 * 101.3


def member_no(m):
    return tuple(int(x) for x in re.findall(r"\d+", m))


def pick(cat, table, vars_):
    """{模式: 成员}：所有 vars_ 在四个试验都齐全的成员，r1i1p1f1 优先，否则编号最小。"""
    s = cat[(cat.table_id == table) & cat.variable_id.isin(vars_) & cat.experiment_id.isin(EXP)]
    need = {(e, v) for e in EXP for v in vars_}
    out = {}
    for (src, mem), g in s.groupby(["source_id", "member_id"]):
        if need <= set(zip(g.experiment_id, g.variable_id)):
            out.setdefault(src, []).append(mem)
    return {k: ("r1i1p1f1" if "r1i1p1f1" in v else sorted(v, key=member_no)[0]) for k, v in sorted(out.items())}


def retry(fn, n=5):
    for k in range(n):
        try:
            return fn()
        except Exception:
            if k == n - 1:
                raise
            time.sleep(20 * (k + 1))


def open_var(fs, cat, table, src, mem, exp, var):
    d = cat[(cat.table_id == table) & (cat.source_id == src) & (cat.member_id == mem)
            & (cat.experiment_id == exp) & (cat.variable_id == var)]
    zs = d.sort_values("version").iloc[-1].zstore
    ds = retry(lambda: xr.open_zarr(fs.get_mapper(zs), consolidated=True, use_cftime=True))
    ds = ds.rename({a: b for a, b in (("latitude", "lat"), ("longitude", "lon")) if a in ds.dims})
    da = ds[var]
    if da.ndim != 3 or "lat" not in da.dims:
        raise ValueError(f"{src} {exp} {var} 不是规则经纬网格：{da.dims}")
    return da


def years(da, y0, y1):
    """y0–y1 逐月值 → (T, ny, nx) float32、每月天数、(年, 月)。要求月份完整。"""
    yr, mo = da.time.dt.year.values, da.time.dt.month.values
    idx = np.where((yr >= y0) & (yr <= y1))[0]
    if len(idx) != 12 * (y1 - y0 + 1):
        raise ValueError(f"{da.name} {y0}–{y1} 月数 {len(idx)}")
    sub = da.isel(time=idx)
    x = retry(lambda: sub.load().values.astype("float32"))
    return x, sub.time.dt.days_in_month.values.astype("float32"), mo[idx]


def water_balance(v, days):
    """各变量 (T, ny, nx) → P − PET（mm/月）、P、PET。"""
    T = v["tas"] - 273.15
    es = 0.6108 * np.exp(17.27 * T / (T + 237.3))
    ea = es * np.clip(v["hurs"], 0, 100) / 100.0
    D = 4098.0 * es / (T + 237.3) ** 2
    u2 = 0.748 * np.maximum(v["sfcWind"], 0)
    Rn = (v["rsds"] - v["rsus"] + v["rlds"] - v["rlus"]) * 0.0864
    et0 = (0.408 * D * Rn + GAMMA * 900.0 / (T + 273.0) * u2 * (es - ea)) / (D + GAMMA * (1 + 0.34 * u2))
    pet = np.maximum(et0, 0) * days[:, None, None]
    p = np.maximum(v["pr"], 0) * 86400.0 * days[:, None, None]
    return p - pet, p, pet


def roll12(D):
    c = np.cumsum(D, axis=0, dtype="float64")
    out = np.full(D.shape, np.nan)
    out[11:] = c[11:] - np.concatenate([np.zeros((1,) + D.shape[1:]), c[:-12]])
    return out


def fit_ll(X):
    """X (N, …)：无偏 PWM 拟合三参数 log-logistic，返回 α、β、γ 与是否有效（β > 1、α > 0）。"""
    N = X.shape[0]
    x = np.sort(X, axis=0)
    i = np.arange(1, N + 1).reshape((N,) + (1,) * (X.ndim - 1))
    w0 = x.mean(0)
    w1 = (x * (N - i) / (N - 1)).mean(0)
    w2 = (x * (N - i) * (N - i - 1) / ((N - 1) * (N - 2))).mean(0)
    with np.errstate(all="ignore"):
        b = (2 * w1 - w0) / (6 * w1 - w0 - 6 * w2)
        g = G(1 + 1 / b) * G(1 - 1 / b)
        a = (w0 - 2 * w1) * b / g
        c = w0 - a * g
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c) & (b > 1) & (a > 0)
    return a, b, c, ok


def to_z(x, a, b, c, ok, mu, sd):
    with np.errstate(all="ignore"):
        F = np.where(x > c, 1.0 / (1.0 + (a / (x - c)) ** b), 0.0)
        z = norm.ppf(np.clip(F, 1e-6, 1 - 1e-6))
    return np.where(ok, z, (x - mu) / sd)                     # 拟合失败的格点退回标准化


def selftest():
    rng = np.random.default_rng(0)
    a, b, c = 40.0, 6.0, -30.0
    u = rng.random((30, 5000))
    X = c + a * (u / (1 - u)) ** (1 / b)                        # log-logistic 反函数
    fa, fb, fc, ok = fit_ll(X)
    z = to_z(X, fa, fb, fc, ok, X.mean(0), X.std(0))
    return (f"log-logistic 拟合自检（N = 30，5000 次）：α 中位 {np.median(fa):.1f}（真值 {a}）β {np.median(fb):.2f}（{b}）"
            f"γ {np.median(fc):.1f}（{c}）有效 {ok.mean():.1%}；z 均值 {z.mean():+.3f} 标准差 {z.std():.3f}"
            f" P(z ≤ −1.5) {np.mean(z <= -1.5):.3f}（理论 {norm.cdf(-1.5):.3f}）")


def to1deg(a, lat, lon):
    """原生网格 (…, ny, nx) → 1°，经度转 [-180, 180) 并环绕后双线性插值。"""
    da = xr.DataArray(a, dims=[f"d{k}" for k in range(a.ndim - 2)] + ["lat", "lon"],
                      coords={"lat": lat, "lon": ((lon + 180) % 360) - 180})
    da = da.sortby("lon").sortby("lat")
    da = xr.concat([da.isel(lon=[-1]).assign_coords(lon=da.lon[-1:] - 360), da,
                    da.isel(lon=[0]).assign_coords(lon=da.lon[:1] + 360)], "lon")
    return da.interp(lat=LAT1, lon=LON1, method="linear", kwargs={"fill_value": None}).values.astype("float32")


def load_segment(handles, y0, y1):
    """y0 − 1 到 y1 的全部变量（多读前一年，供 12 个月滑动和）；远期缺 2100 年时退到 y1 − 1。"""
    from concurrent.futures import ThreadPoolExecutor
    def grab(a, b):                                            # 8 个变量并行下载（单连接经代理只有约 1 MB/s）
        with ThreadPoolExecutor(len(handles)) as ex:
            fut = {v: ex.submit(years, h, a, b) for v, h in handles.items()}
            return {v: f.result() for v, f in fut.items()}
    try:
        got = grab(y0 - 1, y1)
    except ValueError:
        y1 -= 1
        got = grab(y0 - 1, y1)
    vals = {v: g[0] for v, g in got.items()}
    days, mo = got["tas"][1], got["tas"][2]
    return water_balance(vals, days) + (mo, y1)


def metrics(z, mo):
    """z (12·年数, ny, nx)，从 1 月开始：f15、y15、均值。"""
    ny = z.shape[0] // 12
    hit = z <= -1.5
    return (hit.mean(0), hit.reshape(ny, 12, *z.shape[1:]).any(1).mean(0), z.mean(0))


def run_model(fs, cat, src, mem):
    h = {v: open_var(fs, cat, "Amon", src, mem, "historical", v) for v in VARS}
    lat, lon = h["tas"].lat.values, h["tas"].lon.values
    D, P, PET, mo, _ = load_segment(h, *REF)
    D12, mo = roll12(D)[12:], mo[12:]
    P0, E0 = P[12:].mean(0), PET[12:].mean(0)
    par = {k: np.empty((12,) + D.shape[1:]) for k in ("a", "b", "c", "mu", "sd")}
    ok = np.empty((12,) + D.shape[1:], bool)
    z = np.empty(D12.shape)
    for m in range(12):
        X = D12[mo == m + 1]
        a, b, c, k = fit_ll(X)
        par["a"][m], par["b"][m], par["c"][m], ok[m] = a, b, c, k
        par["mu"][m], par["sd"][m] = X.mean(0), np.maximum(X.std(0), 1e-6)
        z[mo == m + 1] = to_z(X, a, b, c, k, par["mu"][m], par["sd"][m])
    f0, y0, m0 = metrics(z, mo)
    del D, P, PET, D12, z
    sh = (len(SCEN), len(PERIODS)) + f0.shape
    out = {k: np.full(sh, np.nan, "float32") for k in ("f15", "y15", "mean", "dP", "dPET")}
    notes = []
    for i, s in enumerate(SCEN):
        hs = {v: open_var(fs, cat, "Amon", src, mem, s, v) for v in VARS}
        f0y = min(a for a, _ in PERIODS.values())
        l1y = max(b for _, b in PERIODS.values())
        Dall, Pall, Eall, moall, y1 = load_segment(hs, f0y, l1y)  # 近期、远期在同一批数据块里，一次读完
        if y1 != l1y:
            notes.append(f"{s} 止于 {y1}")
        D12all = roll12(Dall)
        yrs = (f0y - 1) + np.arange(len(moall)) // 12
        for j, (a0, a1) in enumerate(PERIODS.values()):
            sel = (yrs >= a0) & (yrs <= min(a1, y1))
            D12, mo, P, PET = D12all[sel], moall[sel], Pall[sel], Eall[sel]
            z = np.empty(D12.shape)
            for m in range(12):
                q = mo == m + 1
                z[q] = to_z(D12[q], par["a"][m], par["b"][m], par["c"][m], ok[m], par["mu"][m], par["sd"][m])
            f, y, mm = metrics(z, mo)
            with np.errstate(all="ignore"):
                out["f15"][i, j], out["y15"][i, j], out["mean"][i, j] = f, y, mm
                out["dP"][i, j] = (P.mean(0) / P0 - 1) * 100
                out["dPET"][i, j] = (PET.mean(0) / E0 - 1) * 100
            del D12, P, PET, z
        del Dall, Pall, Eall, D12all
    res = {k: to1deg(v, lat, lon) for k, v in out.items()}
    res.update(ref_f15=to1deg(f0, lat, lon), ref_y15=to1deg(y0, lat, lon), ref_mean=to1deg(m0, lat, lon),
               fit_ok=to1deg(ok.mean(0).astype("float32"), lat, lon))
    return res, mem, (len(lat), len(lon)), notes


def run_sm(fs, cat, src, mem):
    """表层土壤水：基准期每个日历月 10% 分位为阈，未来低于阈值的月份比例 f10 与均值变化（%）。"""
    h = open_var(fs, cat, "Lmon", src, mem, "historical", "mrsos")
    lat, lon = h.lat.values, h.lon.values
    x, _, mo = years(h, *REF)
    thr = np.stack([np.nanpercentile(x[mo == m + 1], 10, axis=0) for m in range(12)])
    m0 = np.nanmean(x, 0)
    sh = (len(SCEN), len(PERIODS)) + m0.shape
    f10, dsm = np.full(sh, np.nan, "float32"), np.full(sh, np.nan, "float32")
    for i, s in enumerate(SCEN):
        hs = open_var(fs, cat, "Lmon", src, mem, s, "mrsos")
        for j, (a0, a1) in enumerate(PERIODS.values()):
            try:
                y, _, mo = years(hs, a0, a1)
            except ValueError:
                y, _, mo = years(hs, a0, a1 - 1)
            f10[i, j] = np.mean(y < thr[mo - 1], axis=0)
            with np.errstate(all="ignore"):
                dsm[i, j] = (np.nanmean(y, 0) / m0 - 1) * 100
    return dict(f10=to1deg(f10, lat, lon), dSM=to1deg(dsm, lat, lon)), mem


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def fetch():
    os.makedirs(DIR, exist_ok=True)
    cat = pd.read_csv(CAT)
    fs = gcsfs.GCSFileSystem(token="anon", session_kwargs={"trust_env": True})
    pm, sm = pick(cat, "Amon", VARS), pick(cat, "Lmon", ["mrsos"])
    log(f"Penman–Monteith 变量齐全 {len(pm)} 个模式；mrsos 齐全 {len(sm)} 个")
    for k, (src, mem) in enumerate(pm.items(), 1):
        f = f"{DIR}/{src}.npz"
        if os.path.exists(f):
            continue
        t = time.time()
        try:
            res, mem, shp, notes = run_model(fs, cat, src, mem)
            np.savez_compressed(f, member=mem, grid=np.array(shp), notes="；".join(notes), **res)
            log(f"{k:2d}/{len(pm)} {src} {mem} 网格 {shp} 用时 {(time.time() - t) / 60:.1f} 分钟"
                f"{'；' + '；'.join(notes) if notes else ''}")
        except Exception as e:
            log(f"{k:2d}/{len(pm)} {src} 失败：{str(e)[:200]}")
    for k, (src, mem) in enumerate(sm.items(), 1):
        f = f"{DIR}/sm_{src}.npz"
        if os.path.exists(f):
            continue
        t = time.time()
        try:
            res, mem = run_sm(fs, cat, src, mem)
            np.savez_compressed(f, member=mem, **res)
            log(f"土壤水 {k:2d}/{len(sm)} {src} 用时 {(time.time() - t) / 60:.1f} 分钟")
        except Exception as e:
            log(f"土壤水 {k:2d}/{len(sm)} {src} 失败：{str(e)[:200]}")
    log("FETCH DONE")


def land_mask():
    sp = xr.open_dataset(SPEIBASE).spei.isel(time=-1)
    sp = sp.rename({a: b for a, b in (("latitude", "lat"), ("longitude", "lon")) if a in sp.dims}).sortby("lat").sortby("lon")
    m = np.isfinite(sp).coarsen(lat=2, lon=2).max()
    return m.reindex(lat=LAT1, lon=LON1, method="nearest").values.astype(bool)


def summarize():
    s = ilu.spec_from_file_location("m59", "59_global_correlation.py")
    m59 = ilu.module_from_spec(s)
    s.loader.exec_module(m59)
    files = sorted(f for f in os.listdir(DIR) if f.endswith(".npz") and not f.startswith("sm_"))
    sfiles = sorted(f for f in os.listdir(DIR) if f.startswith("sm_"))
    Z = {f[:-4]: np.load(f"{DIR}/{f}") for f in files}
    S = {f[3:-4]: np.load(f"{DIR}/{f}") for f in sfiles}
    st = lambda key, src: np.stack([z[key] for z in src.values()])
    f15, y15, dP, dE = st("f15", Z), st("y15", Z), st("dP", Z), st("dPET", Z)
    r15, ry15 = st("ref_f15", Z), st("ref_y15", Z)
    land = land_mask()
    la2 = np.repeat(LAT1[:, None], len(LON1), 1)
    lo2 = np.repeat(LON1[None, :], len(LAT1), 0)
    w = np.cos(np.deg2rad(la2))
    regs = {"全球": land, **{k: f(lo2, la2) & land for k, f in m59.CONTINENTS.items()}}
    rmean = lambda a, mk: np.nansum(a[..., mk] * w[mk], -1) / np.nansum(np.isfinite(a[..., mk]) * w[mk], -1)
    L = ["=" * 78, "78 — 未来干旱：CMIP6 SPEI-12（FAO-56 Penman–Monteith）与表层土壤水对照", "=" * 78,
         selftest(), f"模式 {len(Z)} 个（SPEI）、{len(S)} 个（mrsos）：" + "、".join(Z) + "；土壤水：" + "、".join(S),
         "基准期 1985–2014；各模式相对自身基准期标准化；区域值为陆地格点面积加权，「中位 [25–75%]」为模式间分布", ""]
    notes = [f"{k}（{str(z['notes'])}）" for k, z in Z.items() if str(z["notes"])]
    if notes:
        L += ["  时段注记：" + "；".join(notes), ""]
    for i, sc in enumerate(SCEN):
        for j, pn in enumerate(PERIODS):
            L += [f"{sc} {pn}（{PERIODS[pn][0]}–{PERIODS[pn][1]}）",
                  f"  {'大区':8s} {'f15 基准':>8s} {'f15 中位 [25–75%]':>20s} {'倍数':>5s} {'y15 基准→未来':>14s} "
                  f"{'变干模式占比':>10s} {'ΔP%':>6s} {'ΔPET%':>6s} │ {'土壤水 f10':>18s} {'变干占比':>8s} {'ΔSM%':>6s}"]
            for nm, mk in regs.items():
                a, a0 = rmean(f15[:, i, j], mk), rmean(r15, mk)
                y, ya = rmean(y15[:, i, j], mk), rmean(ry15, mk)
                q = np.percentile(a, [25, 50, 75])
                line = (f"  {nm:8s} {np.median(a0):8.3f} {q[1]:7.3f} [{q[0]:.3f}–{q[2]:.3f}] {q[1] / np.median(a0):5.2f}"
                        f" {np.median(ya):6.3f}→{np.median(y):.3f} {np.mean(a > a0):10.0%} {np.median(rmean(dP[:, i, j], mk)):+6.1f}"
                        f" {np.median(rmean(dE[:, i, j], mk)):+6.1f} │ ")
                if S:
                    b = rmean(st("f10", S)[:, i, j], mk)
                    qb = np.percentile(b, [25, 50, 75])
                    line += (f"{qb[1]:6.3f} [{qb[0]:.3f}–{qb[2]:.3f}] {np.mean(b > 0.10):8.0%}"
                             f" {np.median(rmean(st('dSM', S)[:, i, j], mk)):+6.1f}")
                L.append(line)
            L.append("")
    med = {k: np.nanmedian(v, 0) for k, v in (("f15", f15), ("y15", y15), ("ref_f15", r15), ("ref_y15", ry15), ("dP", dP), ("dPET", dE))}
    if S:
        med["f10"] = np.nanmedian(st("f10", S), 0)
        a = (med["f15"][1, 1] - med["ref_f15"])[land]
        b = (med["f10"][1, 1] - 0.10)[land]
        ok = np.isfinite(a) & np.isfinite(b)
        L += ["SPEI 与土壤水的一致性（SSP2-4.5 远期，模式中位图，陆地格点）",
              f"  Δf15 与 Δf10 的空间相关 {np.corrcoef(a[ok], b[ok])[0, 1]:+.2f}；变干/变湿方向一致的格点 {np.mean(np.sign(a[ok]) == np.sign(b[ok])):.0%}；"
              f"SPEI 变干的格点 {np.mean(a[ok] > 0):.0%}，土壤水变干的格点 {np.mean(b[ok] > 0):.0%}", ""]
    np.savez_compressed("out/wu/cmip6_spei_ensemble.npz", lat=LAT1, lon=LON1, land=land, scen=np.array(SCEN),
                        periods=np.array(list(PERIODS)), **med)
    L += ["读法",
          "  · f15：SPEI-12 ≤ −1.5（重旱）的月份比例；基准期按构造约 0.067。倍数 = 未来 / 基准",
          "  · y15：一年中至少一个月重旱的概率，可直接作为干旱事件的年危险率",
          "  · FAO-56 不含 CO₂ 的气孔效应，SPEI 的变干偏大；土壤水一栏来自模式的陆面过程（含植被对 CO₂ 的响应），不受这一偏差影响",
          "  · 土壤水用的是表层（约 10 cm），模式间土层定义不同，故只用各自分位数，不比绝对值"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    if arg == "test":
        print(selftest())
    if arg in ("fetch", "all"):
        fetch()
    if arg in ("summary", "all"):
        summarize()
