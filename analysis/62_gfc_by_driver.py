"""62 — 全球 GFC 逐年损失按驱动类别分组（土地利用变化的历史危险率与相关结构）。

与 58 同一套瓦片聚合（30 m → 0.01° 逐像元叠驱动图 → 1/12°），58 只存了「全部」与「自然」
两组的逐年值；这里把人为各类也逐年存下来，58 本身不改。

分组（Sims et al. 2025 v1.3 主导驱动类别）
------------------------------------------
  deforest   1 永久农业 + 2 硬商品 + 6 居民点与基础设施：转为非林地用途，即永久性逆转
  shifting   3 轮垦：清除后撂荒再生，碳会部分回来
  logging    4 采伐：经营性采伐；对造林类 CDR 项目它是经营决策而非外部风险，单列
  natural    5 野火 + 7 其他自然扰动（与 58 的 loss_nat_gfw 相同，用来核对）
方案 §4.1「土地利用变化风险」对应 deforest（主口径）与 deforest + shifting（敏感性）。

用法
----
  python 62_gfc_by_driver.py aggregate   # 逐瓦片，多进程，约 10 分钟
  python 62_gfc_by_driver.py merge       # 拼全球 → out/wu/gfc_loss_by_driver_global.nc
  python 62_gfc_by_driver.py analyze     # 危险率与相关结构（沿用 59 的 ρ̄ 口径）→ out/summary_62.txt
"""
import os
import sys
import glob
import time
import importlib.util as ilu
import numpy as np
import xarray as xr

os.environ.setdefault("WU_DOMAIN", "global")


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m58 = _load("m58", "58_wu_gfc_local.py")
GROUPS = {"deforest": (1, 2, 6), "shifting": (3,), "logging": (4,), "natural": (5, 7)}
AGG_DIR = "../raw/GFC_v110/agg_1_12_driver"
OUT = "out/wu/gfc_loss_by_driver_global.nc"
SUMMARY = "out/summary_62.txt"
NY_, BLK, RES1, Y0 = m58.NY_, m58.BLK, m58.RES1, m58.Y0


def agg_tile(path):
    """一个 10° 瓦片 → (组, 年, 120, 120) 的损失像元数与 (120, 120) 像元总数。"""
    import rasterio
    name = os.path.basename(path)
    dst = os.path.join(AGG_DIR, name.replace(".tif", ".npz"))
    if os.path.exists(dst):
        return name, "缓存"
    os.makedirs(AGG_DIR, exist_ok=True)
    n, w = m58.tile_origin(name)
    drv = m58.drivers()
    r0, c0 = round((Y0 - n) / RES1), round((w + 180) / RES1)
    dwin = np.full((1000, 1000), 255, "uint8")
    rr = slice(r0, min(r0 + 1000, drv.shape[0]))
    if rr.stop > rr.start:
        dwin[:rr.stop - rr.start] = drv[rr, c0:c0 + 1000]
    cnt = np.zeros((NY_ + 1, 1000, 1000), "uint16")
    cnt[0] = BLK * BLK
    with rasterio.open(path) as s:
        for k in range(0, 1000, 50):
            a = s.read(1, window=((k * BLK, (k + 50) * BLK), (0, 40000)))
            r, c = np.nonzero(a)
            if r.size == 0:
                continue
            v = np.minimum(a[r, c], NY_).astype(np.int64)
            b = (r // BLK) * 1000 + c // BLK
            h = np.bincount(b * (NY_ + 1) + v, minlength=50 * 1000 * (NY_ + 1))
            h = h.reshape(50, 1000, NY_ + 1).transpose(2, 0, 1)
            cnt[1:, k:k + 50, :] = h[1:]
            cnt[0, k:k + 50, :] = BLK * BLK - h[1:].sum(0)
    c12 = np.floor((np.arange(1000) + 0.5) * RES1 * 12).astype(int)
    cell = (c12[:, None] * 120 + c12[None, :]).ravel()
    loss_y = cnt[1:].reshape(NY_, -1).astype("float64")
    npix = np.bincount(cell, cnt.sum(0).ravel().astype("float64"), 14400)
    d = dwin.ravel()
    out = np.zeros((len(GROUPS), NY_, 14400), "float32")
    for gi, cls in enumerate(GROUPS.values()):
        mk = np.isin(d, cls)
        for y in range(NY_):
            out[gi, y] = np.bincount(cell, loss_y[y] * mk, 14400)
    np.savez_compressed(dst, loss=out.reshape(len(GROUPS), NY_, 120, 120),
                        npix=npix.reshape(120, 120).astype("float32"))
    return name, "完成"


def aggregate():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    m58.drivers()
    files = sorted(glob.glob(os.path.join(m58.GFC_DIR, "*.tif")))
    t = time.time()
    with ProcessPoolExecutor(m58.WORKERS) as ex:
        futs = [ex.submit(agg_tile, f) for f in files]
        for k, fu in enumerate(as_completed(futs), 1):
            name, st = fu.result()
            if k % 50 == 0 or k == len(files):
                print(f"  {k}/{len(files)}  {time.time()-t:.0f} s  {name} {st}", flush=True)


def merge():
    NY, NX = m58.NY, m58.NX
    loss = np.zeros((len(GROUPS), NY_, NY, NX), "float32")
    npix = np.zeros((NY, NX), "float32")
    files = sorted(glob.glob(os.path.join(AGG_DIR, "*.npz")))
    for f in files:
        n, w = m58.tile_origin(os.path.basename(f).replace(".npz", ".tif"))
        z = np.load(f)
        m58.place(z["loss"], loss, n, w)
        m58.place(z["npix"], npix, n, w)
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(npix > 0, loss / npix, np.nan).astype("float32")
    g = xr.open_dataset(m58.m54.OUT)
    ds = xr.Dataset({f"loss_{k}": (("year", "lat", "lon"), frac[i]) for i, k in enumerate(GROUPS)},
                    coords={"lat": g.lat, "lon": g.lon, "year": list(range(2001, 2023))},
                    attrs={"source": "GFC v1.10 lossyear x Sims et al. 2025 v1.3 drivers (script 62)",
                           "groups": str(GROUPS), "units": "fraction of grid-cell area per year"})
    ds.to_netcdf(OUT, encoding={k: {"zlib": True} for k in ds.data_vars})
    chk = float(np.nanmax(np.abs(ds.loss_natural.values - g.loss_nat_gfw.values)))
    print(f"拼入 {len(files)} 个瓦片 → {OUT}；natural 组与 58 的 loss_nat_gfw 最大差 {chk:.2e}", flush=True)


def analyze():
    """1/6°：各驱动组的危险率；毁林（deforest）的两两相关、随半径的变化与趋势。"""
    m59 = _load("m59", "59_global_correlation.py")
    ds = xr.open_dataset(OUT)
    g = xr.open_dataset(m58.m54.OUT)
    c2 = lambda da: da.coarsen(lat=2, lon=2, boundary="trim").mean()
    tc = c2(g.tc2000_mean).values / 100.0
    lat = g.lat.values[:len(g.lat) // 2 * 2].reshape(-1, 2).mean(1)
    lon = g.lon.values[:len(g.lon) // 2 * 2].reshape(-1, 2).mean(1)
    forest = tc > 0.10
    la2 = np.repeat(lat[:, None], len(lon), 1)
    lo2 = np.repeat(lon[None, :], len(lat), 0)
    w = np.cos(np.deg2rad(la2))
    loss = {k: c2(ds[f"loss_{k}"]).values for k in GROUPS}             # 格点面积分数
    yrs = np.arange(2001, 2023)
    L = ["=" * 78, "62 — 全球 GFC 损失按驱动类别（1/6°，2001–2022）：土地利用变化的危险率与相关", "=" * 78, ""]
    L.append("一　林地格点（树冠 > 10%）按格点面积计的年均损失率（%/yr，面积加权），及各组占比")
    L.append(f"{'大区':6s} " + " ".join(f"{k:>9s}" for k in GROUPS) + "   毁林占比  毁林+轮垦占比")
    for cn, cf in m59.CONTINENTS.items():
        mk = cf(lo2, la2) & forest
        r = {k: np.nansum(np.nanmean(v, 0)[mk] * w[mk]) / np.sum(w[mk]) * 100 for k, v in loss.items()}
        tot = sum(r.values())
        L.append(f"{cn:6s} " + " ".join(f"{r[k]:9.4f}" for k in GROUPS)
                 + f"   {r['deforest'] / tot:7.1%}   {(r['deforest'] + r['shifting']) / tot:9.1%}")
    L.append("")
    # 相关：毁林，冠层面积分母（与 59 同口径）
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(forest[None], loss["deforest"] / np.where(forest, tc, 1), np.nan)
        rate_ds = np.where(forest[None], (loss["deforest"] + loss["shifting"]) / np.where(forest, tc, 1), np.nan)
    x = yrs - yrs.mean()
    detr = lambda a: a - (np.tensordot(x, a, axes=(0, 0)) / (x ** 2).sum())[None] * x[:, None, None]
    L.append("二　毁林（永久农业 + 硬商品 + 居民点）的两两相关 ρ̄、地板 1/ρ̄ 与趋势（1/6°）")
    L.append(f"{'大区':6s} {'格点':>6s} {'ρ̄':>7s} {'1/ρ̄':>5s} {'ρ̄去趋势':>8s} {'1/ρ̄去趋势':>9s}"
             f" {'含轮垦ρ̄':>8s}   1/ρ̄：D=100 / 500 / 2000 km   区域年变化（线性趋势）")
    for cn, cf in m59.CONTINENTS.items():
        mk = cf(lo2, la2) & forest
        s = m59.region_stats(rate, la2, lo2, w, mk, slice(None), fit=False)
        if not s:
            continue
        sd = m59.region_stats(detr(rate), la2, lo2, w, mk, slice(None), fit=False)
        ss = m59.region_stats(rate_ds, la2, lo2, w, mk, slice(None), fit=False)
        rc = m59.radius_curve(rate, la2, lo2, mk, slice(None)) or {}
        inv = lambda D: 1 / rc[D][4] if D in rc and np.isfinite(rc[D][4]) and rc[D][4] > 0 else np.nan
        ser = np.array([np.nansum(loss["deforest"][t][mk] * w[mk]) for t in range(len(yrs))])
        slope = np.polyfit(yrs, ser / ser.mean(), 1)[0]
        L.append(f"{cn:6s} {s['M']:6d} {s['rho_bar']:7.4f} {s['inv_bar']:5.0f} {sd['rho_bar']:8.4f} {sd['inv_bar']:9.0f}"
                 f" {ss['rho_bar']:8.4f}   {inv(100):5.0f} / {inv(500):5.0f} / {inv(2000):5.0f}"
                 f"          {slope:+.1%}/yr")
    L += ["",
          "读法",
          "  · 毁林是永久性逆转；轮垦清除后会部分再生，作敏感性；采伐对造林项目是经营决策，不计入风险",
          "  · 「去趋势」先扣每个格点的线性趋势再算相关：毁林有政策驱动的区域性趋势，",
          "    不扣则趋势本身表现为同步，扣了只剩年际同步；两者都是组合要承担的相依，按用途取",
          "  · 驱动图是 2001–2025 的主导驱动，逐年损失按像元所属主导驱动归类"]
    text = "\n".join(L)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")


if __name__ == "__main__":
    mode = sys.argv[1]
    {"aggregate": aggregate, "merge": merge, "analyze": lambda: analyze()}[mode]()
