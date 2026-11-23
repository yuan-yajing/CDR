"""53 — 复刻 Wu et al. (bioRxiv 2026.06.19.733404) 第 2 步：未来气候的 pseudo-global-warming 增量。

原文做法（方法 2.1 第二步）：随机森林用 ERA5 年均温 MAT、年降水 MAP 训练；
未来气候 = ERA5 观测 + CMIP6「未来 − 历史」增量，22 个 ESM 多模式平均
（Table S3），SSP2-4.5 与 SSP5-8.5，2010–2100 逐十年。

原文没写清、这里自定的
----------------------
1. 基准期：取 2001–2022，与 GFC 扰动期、ERA5 训练期一致
   （historical 2001–2014 + 各情景 2015–2022 拼接）
2. 增量形式：气温为差值 ΔT（K）；降水为比值 R = 未来/基准，
   基准降水下限 0.1 mm/d，比值截断到 [0.2, 5]
3. 多模式平均：先在各模式原生网格算增量，双线性插到 0.5°，再等权平均
4. 成员替换（Pangeo 缺数据）：ACCESS-ESM1-5、MIROC-ES2L 换为三情景齐全的
   最小编号成员；NorESM2-LM 缺 ssp585 pr，该项只用 21 个模式

数据：Pangeo CMIP6 云端 zarr（gs://cmip6，匿名读取），Amon tas / pr。
输出：out/wu/cmip6_deltas.nc（多模式平均、模式间标准差、逐模式值）
"""
import os
import re
import time
import warnings
import numpy as np
import pandas as pd
import xarray as xr
import gcsfs

warnings.filterwarnings("ignore")
CAT = "out/wu/pangeo-cmip6.csv"
OUT = "out/wu/cmip6_deltas.nc"
SUMMARY = "out/summary_53.txt"

# Wu Table S3：模式与集合成员
TABLE_S3 = {
    "CESM2": "r4i1p1f1", "CESM2-WACCM": "r1i1p1f1", "CMCC-CM2-SR5": "r1i1p1f1",
    "CMCC-ESM2": "r1i1p1f1", "CNRM-ESM2-1": "r1i1p1f2", "EC-Earth3-CC": "r1i1p1f1",
    "EC-Earth3-Veg": "r12i1p1f1", "EC-Earth3-Veg-LR": "r1i1p1f1", "MPI-ESM1-2-LR": "r1i1p1f1",
    "NorESM2-LM": "r1i1p1f1", "NorESM2-MM": "r1i1p1f1", "TaiESM1": "r1i1p1f1",
    "ACCESS-ESM1-5": "r1i1p1f1", "BCC-CSM2-MR": "r1i1p1f1", "CanESM5": "r1i1p1f1",
    "CanESM5-CanOE": "r1i1p2f1", "INM-CM4-8": "r1i1p1f1", "INM-CM5-0": "r1i1p1f1",
    "IPSL-CM6A-LR": "r1i1p1f1", "KIOST-ESM": "r1i1p1f1", "MIROC-ES2L": "r1i1p1f2",
    "UKESM1-0-LL": "r1i1p1f2",
}
SCEN = ["ssp245", "ssp585"]
VARS = ["tas", "pr"]
DECADES = list(range(2010, 2100, 10))          # 2010s … 2090s
BASE = (2001, 2022)
PR_FLOOR = 0.1 / 86400                         # 0.1 mm/d，kg m-2 s-1
R_CLIP = (0.2, 5.0)
LAT = np.arange(-89.75, 90, 0.5)
LON = np.arange(-179.75, 180, 0.5)
CACHE = "out/wu/cmip6_cache"
NEED = {(e, v) for e in ["historical"] + SCEN for v in VARS}


def member_no(m):
    return tuple(int(x) for x in re.findall(r"\d+", m))


def pick_member(cat, src, mem):
    """Table S3 成员齐全则用之；否则取三情景两变量齐全的最小编号成员。"""
    d = cat[cat.source_id == src]
    have = lambda g: {(r.experiment_id, r.variable_id) for r in g.itertuples()}
    if NEED <= have(d[d.member_id == mem]):
        return mem, ""
    full = sorted((m for m, g in d.groupby("member_id") if NEED <= have(g)), key=member_no)
    if full:
        return full[0], f"Table S3 成员 {mem} 不全，换 {full[0]}"
    lack = sorted(NEED - have(d[d.member_id == mem]))
    return mem, f"无齐全成员，沿用 {mem}，缺 {lack}"


def open_one(fs, cat, src, mem, exp, var):
    d = cat[(cat.source_id == src) & (cat.member_id == mem) & (cat.experiment_id == exp)
            & (cat.variable_id == var)]
    if d.empty:
        return None
    zs = d.sort_values("version").iloc[-1].zstore
    for k in range(4):
        try:
            ds = xr.open_zarr(fs.get_mapper(zs), consolidated=True, use_cftime=True)
            break
        except Exception:
            if k == 3:
                raise
            time.sleep(10 * (k + 1))
    ren = {a: b for a, b in (("latitude", "lat"), ("longitude", "lon")) if a in ds.dims}
    ds = ds.rename(ren)
    if ds[var].ndim != 3 or "lat" not in ds[var].dims:
        raise ValueError(f"{src} {exp} {var} 非规则经纬网格：{ds[var].dims}")
    return ds[var]


def period_mean(parts, y0, y1):
    """从 [historical, ssp] 两段里取 y0–y1 的逐月值求平均（月份等权）。"""
    sl = []
    for da in parts:
        if da is None:
            continue
        yr = da.time.dt.year.values
        idx = np.where((yr >= y0) & (yr <= y1))[0]
        if len(idx):
            sl.append(da.isel(time=idx))
    if not sl:
        return None, 0
    n = sum(s.sizes["time"] for s in sl)
    for k in range(4):
        try:
            tot = sum(s.sum("time").load() for s in sl)
            return tot / n, n
        except Exception:
            if k == 3:
                raise
            time.sleep(10 * (k + 1))


def to_half_degree(da):
    """原生网格 → 0.5°，经度转 [-180,180) 并首尾环绕后双线性插值。"""
    lon = ((da.lon + 180) % 360) - 180
    da = da.assign_coords(lon=lon).sortby("lon").sortby("lat")
    da = xr.concat([da.isel(lon=[-1]).assign_coords(lon=da.lon[-1:] - 360), da,
                    da.isel(lon=[0]).assign_coords(lon=da.lon[:1] + 360)], "lon")
    return da.interp(lat=LAT, lon=LON, method="linear",
                     kwargs={"fill_value": None}).astype("float32")


def one_model(fs, cat, src, mem):
    """返回 dT(scen,decade,lat,lon) 与 R(scen,decade,lat,lon)；缺项为 NaN。"""
    out = {v: np.full((len(SCEN), len(DECADES), len(LAT), len(LON)), np.nan, "float32")
           for v in VARS}
    notes = []
    for v in VARS:
        hist = open_one(fs, cat, src, mem, "historical", v)
        for i, s in enumerate(SCEN):
            fut = open_one(fs, cat, src, mem, s, v)
            if hist is None or fut is None:
                notes.append(f"缺 {s} {v}")
                continue
            base, nb = period_mean([hist, fut], *BASE)
            if nb != 12 * (BASE[1] - BASE[0] + 1):
                notes.append(f"{s} {v} 基准期只有 {nb} 个月")
            for j, d0 in enumerate(DECADES):
                m, n = period_mean([hist, fut], d0, d0 + 9)
                if n < 120:
                    notes.append(f"{s} {v} {d0}s 只有 {n} 个月")
                if v == "tas":
                    delta = m - base
                else:
                    delta = (m / np.maximum(base, PR_FLOOR)).clip(*R_CLIP)
                out[v][i, j] = to_half_degree(delta).values
    return out, notes


def main():
    os.makedirs(CACHE, exist_ok=True)
    cat = pd.read_csv(CAT)
    cat = cat[(cat.table_id == "Amon") & cat.variable_id.isin(VARS)
              & cat.experiment_id.isin(["historical"] + SCEN)]
    fs = gcsfs.GCSFileSystem(token="anon")
    log = []
    for src, mem0 in TABLE_S3.items():
        f = os.path.join(CACHE, f"{src}.nc")
        mem, note = pick_member(cat, src, mem0)
        if os.path.exists(f):
            log.append(f"{src:18s} {mem:10s} 已缓存 {note}")
            continue
        t = time.time()
        try:
            out, notes = one_model(fs, cat, src, mem)
        except Exception as e:
            log.append(f"{src:18s} {mem:10s} 失败：{type(e).__name__}: {str(e)[:120]}")
            print(log[-1], flush=True)
            continue
        ds = xr.Dataset({"dT": (("scen", "decade", "lat", "lon"), out["tas"]),
                         "R_pr": (("scen", "decade", "lat", "lon"), out["pr"])},
                        coords={"scen": SCEN, "decade": DECADES, "lat": LAT, "lon": LON},
                        attrs={"source_id": src, "member_id": mem, "note": note,
                               "issues": "; ".join(notes)})
        ds.to_netcdf(f, encoding={k: {"zlib": True, "complevel": 4} for k in ds.data_vars})
        log.append(f"{src:18s} {mem:10s} {time.time()-t:6.0f} s  {note}  {'; '.join(notes)}")
        print(log[-1], flush=True)

    files = [os.path.join(CACHE, f"{s}.nc") for s in TABLE_S3 if os.path.exists(os.path.join(CACHE, f"{s}.nc"))]
    ens = xr.concat([xr.open_dataset(f) for f in files], "model")
    ens = ens.assign_coords(model=[os.path.basename(f)[:-3] for f in files])
    n_ok = ens.dT.notnull().any(("lat", "lon")).sum("model")
    res = xr.Dataset({
        "dT_mean": ens.dT.mean("model"), "dT_sd": ens.dT.std("model"),
        "R_pr_mean": ens.R_pr.mean("model"), "R_pr_sd": ens.R_pr.std("model"),
        "n_models_dT": n_ok, "n_models_pr": ens.R_pr.notnull().any(("lat", "lon")).sum("model"),
    })
    res.attrs.update(baseline=f"{BASE[0]}-{BASE[1]}", method="dT=future-base; R=future/max(base,0.1mm/d) clipped [0.2,5]",
                     source="Pangeo CMIP6 Amon; models per Wu et al. Table S3")
    res.to_netcdf(OUT, encoding={k: {"zlib": True} for k in res.data_vars})

    w = np.cos(np.deg2rad(res.lat))
    L = ["=" * 76, "53 — CMIP6 pseudo-global-warming 增量（Wu Table S3 的 22 个模式）", "=" * 76,
         f"基准期 {BASE[0]}–{BASE[1]}；增量格点 0.5°；输出 {OUT}", ""]
    L += log + [""]
    for s in SCEN:
        for d0 in (2050, 2090):
            sel = dict(scen=s, decade=d0)
            L.append(f"{s} {d0}s  全球面积加权 ΔT {float(res.dT_mean.sel(**sel).weighted(w).mean()):+.2f} K"
                     f"  降水比 {float(res.R_pr_mean.sel(**sel).weighted(w).mean()):.3f}"
                     f"  模式数 dT {int(res.n_models_dT.sel(**sel))} / pr {int(res.n_models_pr.sel(**sel))}")
    text = "\n".join(L)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    main()
