"""58 — 全球 GFC 逐年损失的本地聚合，与 GFW 驱动因子图逐像元叠加（替代脚本 54/56 的 GEE 损失导出）。

为什么改本地：非商业 GEE 配额每月 150 EECU 时（serviceusage 查得 540 000 EECU 秒），
美国本土的 static + loss_all 两组就用了 42.5 EECU 时，全球按面积外推要几百。
GFC lossyear 瓦片可直接下载（504 个，约 9 GB）；树冠覆盖用 GEE 金字塔层导出 0.01°，
几乎不耗配额（美国本土测试：与两级 reduceResolution 的 1/12° 均值相关 0.999）。

步骤
----
  fetch       下载 GFC v1.10 lossyear 瓦片到 GFC_DIR（断点续传、按 Content-Length 核对）
  export_tc   GEE：treecover2000 在 0.01° 网格（与驱动图对齐）上导出 UInt8，按经度带分条
  aggregate   逐瓦片：30 m lossyear → 0.01° 逐年计数（40×40 像元块）→ 乘驱动图自然类掩膜
              → 按 0.01° 像元中心归入 1/12° 格点；多进程
  merge       拼全球 1/12°：loss_all / loss_nat（逐年）、各驱动类累计份额、树冠；
              并入脚本 54 的 other 组 → gee_global_8km.nc，另写 natural_share_global.nc

格点上的损失分数以格点内全部 30 m 像元为分母（含水体），与脚本 54 / 原文一致。
自然类 = 驱动 5（野火）+ 7（其他自然扰动）；驱动图南界 −56°，以南视为无驱动、不计自然损失。
"""
import os
import sys
import json
import time
import glob
import importlib.util
import numpy as np
import xarray as xr

os.environ.setdefault("WU_DOMAIN", "global")
_spec = importlib.util.spec_from_file_location("m54", "54_wu_gee_export.py")
m54 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m54)

GFC_URL = "https://storage.googleapis.com/earthenginepartners-hansen/GFC-2022-v1.10"
GFC_DIR = "../raw/GFC_v110/lossyear"
AGG_DIR = "../raw/GFC_v110/agg_1_12"
DRV_LOCAL = "../gfw_drivers/drivers_forest_loss_1km_2001_2025_v1_3.tif"
DRV_NPY = "../raw/GFC_v110/drivers_band1.npy"
TC_NAME = "tc01"
TC_TASKS = "out/wu/gee_task58_tc.json"
SHARE = "out/wu/natural_share_global.nc"
SUMMARY = "out/summary_58_global.txt"
BOX, RES = m54.BOX, m54.RES                      # (−180, −56, 180, 80)，1/12°
RES1, Y0 = 0.01, 84.0                            # 驱动图网格
NATURAL = (5, 7)
NY_ = 22                                         # 2001–2022
BLK = 40                                         # 0.01° = 40 个 0.00025° 像元
NX, NY = round((BOX[2] - BOX[0]) / RES), round((BOX[3] - BOX[1]) / RES)
WORKERS = 8


def tile_origin(name):
    """'..._lossyear_30N_100E.tif' → (北界纬度, 西界经度)。"""
    lat, lon = name[:-4].split("_")[-2:]
    return (int(lat[:-1]) * (1 if lat[-1] == "N" else -1),
            int(lon[:-1]) * (1 if lon[-1] == "E" else -1))


def fetch():
    """下载 lossyear 瓦片；requests 走 HTTPS_PROXY 环境变量；已完整的跳过。"""
    import requests
    from concurrent.futures import ThreadPoolExecutor
    os.makedirs(GFC_DIR, exist_ok=True)
    urls = m54.retry(lambda: requests.get(f"{GFC_URL}/lossyear.txt", timeout=60).text.split(), n=8)
    assert len(urls) == 504, len(urls)
    def one(u):
        dst = os.path.join(GFC_DIR, u.rsplit("/", 1)[1])
        for k in range(6):
            try:
                size = int(requests.head(u, timeout=60).headers["Content-Length"])
                if os.path.exists(dst) and os.path.getsize(dst) == size:
                    return 0
                with requests.get(u, stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with open(dst + ".part", "wb") as fh:
                        for c in r.iter_content(1 << 22):
                            fh.write(c)
                if os.path.getsize(dst + ".part") != size:
                    raise IOError("大小不符")
                os.replace(dst + ".part", dst)
                return size
            except Exception as e:
                if k == 5:
                    print(f"失败 {u}: {e}", flush=True)
                    return -1
                time.sleep(20 * (k + 1))
    t, got, bad = time.time(), 0, 0
    with ThreadPoolExecutor(6) as ex:
        for k, s in enumerate(ex.map(one, urls), 1):
            got += max(s, 0)
            bad += s < 0
            if k % 50 == 0:
                print(f"  {k}/{len(urls)}  本次下载 {got/1e9:.2f} GB  {time.time()-t:.0f} s", flush=True)
    print(f"瓦片 {len(urls)} 个，失败 {bad} 个", flush=True)


def export_tc(ee):
    """GEE 交互式 computePixels：treecover2000 金字塔层（MEAN）在 0.01° 网格上逐 10° 瓦片取回。

    金字塔均值只在有数据像元上平均（水体不计），与脚本 54 以格点面积为分母略有差别，
    只影响海岸格点；美国本土测试 1/12° 相关 0.999、均值 46.6 对 46.1。
    """
    from concurrent.futures import ThreadPoolExecutor
    out = os.path.join(os.path.dirname(GFC_DIR), "tc01")
    os.makedirs(out, exist_ok=True)
    img = ee.Image(m54.GFC).select("treecover2000").unmask(0).toUint8()
    names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(GFC_DIR, "*.tif")))
    def one(name):
        n, w = tile_origin(name)
        dst = os.path.join(out, name.replace("lossyear", "tc01").replace(".tif", ".npy"))
        if os.path.exists(dst):
            return 0
        req = {"expression": img, "fileFormat": "NUMPY_NDARRAY",
               "grid": {"dimensions": {"width": 1000, "height": 1000},
                        "affineTransform": {"scaleX": RES1, "shearX": 0, "translateX": w,
                                            "shearY": 0, "scaleY": -RES1, "translateY": n},
                        "crsCode": "EPSG:4326"}}
        a = m54.retry(lambda: ee.data.computePixels(req))
        np.save(dst, np.asarray(a["treecover2000"], "uint8"))
        return 1
    with ThreadPoolExecutor(8) as ex:
        done = sum(ex.map(one, names))
    print(f"树冠瓦片新取回 {done} 个", flush=True)


def drivers():
    """驱动图波段 1 全图（14000×36000 uint8），首次读后存 npy 供多进程 mmap。"""
    if not os.path.exists(DRV_NPY):
        import rasterio
        with rasterio.open(DRV_LOCAL) as s:
            np.save(DRV_NPY, s.read(1))
    return np.load(DRV_NPY, mmap_mode="r")


def agg_tile(path):
    """一个 10° 瓦片 → 120×120 个 1/12° 格点的逐年全部 / 自然损失像元数、各驱动类累计、像元总数。"""
    import rasterio
    name = os.path.basename(path)
    dst = os.path.join(AGG_DIR, name.replace(".tif", ".npz"))
    if os.path.exists(dst):
        return name, "缓存"
    os.makedirs(AGG_DIR, exist_ok=True)
    n, w = tile_origin(name)
    drv = drivers()
    r0, c0 = round((Y0 - n) / RES1), round((w + 180) / RES1)
    dwin = np.full((1000, 1000), 255, "uint8")              # 驱动图南界 −56° 以南为无类别
    rr = slice(r0, min(r0 + 1000, drv.shape[0]))
    if rr.stop > rr.start:
        dwin[:rr.stop - rr.start] = drv[rr, c0:c0 + 1000]
    nat01 = np.isin(dwin, NATURAL)
    cnt = np.zeros((NY_ + 1, 1000, 1000), "uint16")         # 0.01° 像元内各 lossyear 值的计数
    cnt[0] = BLK * BLK
    with rasterio.open(path) as s:
        assert s.width == 40000 and abs(s.transform.a - 0.00025) < 1e-12, (name, s.transform)
        for k in range(0, 1000, 50):                         # 每次 50 行 0.01° = 2000 行 30 m
            a = s.read(1, window=((k * BLK, (k + 50) * BLK), (0, 40000)))
            r, c = np.nonzero(a)                             # 只数有损失的像元（通常 < 5%）
            if r.size == 0:
                continue
            v = np.minimum(a[r, c], NY_).astype(np.int64)    # 防御：超出 22 的值并入 22
            b = (r // BLK) * 1000 + c // BLK
            h = np.bincount(b * (NY_ + 1) + v, minlength=50 * 1000 * (NY_ + 1))
            h = h.reshape(50, 1000, NY_ + 1).transpose(2, 0, 1)
            cnt[1:, k:k + 50, :] = h[1:]
            cnt[0, k:k + 50, :] = BLK * BLK - h[1:].sum(0)
    # 0.01° → 1/12°（按像元中心），瓦片边界与 1/12° 网格对齐，恰为 120×120
    c12 = np.floor((np.arange(1000) + 0.5) * RES1 * 12).astype(int)
    cell = (c12[:, None] * 120 + c12[None, :]).ravel()
    loss_y = cnt[1:].reshape(NY_, -1).astype("float64")
    npix = np.bincount(cell, cnt.sum(0).ravel().astype("float64"), 14400)
    la = np.stack([np.bincount(cell, v, 14400) for v in loss_y])
    ln = np.stack([np.bincount(cell, v * nat01.ravel(), 14400) for v in loss_y])
    tot = loss_y.sum(0)
    bycls = np.stack([np.bincount(cell, tot * (dwin.ravel() == c), 14400) for c in range(1, 9)])
    np.savez_compressed(dst, la=la.reshape(NY_, 120, 120).astype("float32"),
                        ln=ln.reshape(NY_, 120, 120).astype("float32"),
                        bycls=bycls.reshape(8, 120, 120).astype("float32"),
                        npix=npix.reshape(120, 120).astype("float32"))
    return name, "完成"


def aggregate():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    os.makedirs(AGG_DIR, exist_ok=True)
    drivers()
    files = sorted(glob.glob(os.path.join(GFC_DIR, "*.tif")))
    t = time.time()
    with ProcessPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(agg_tile, f) for f in files]
        for k, fu in enumerate(as_completed(futs), 1):
            name, st = fu.result()
            if k % 25 == 0 or k == len(files):
                print(f"  {k}/{len(files)}  {time.time()-t:.0f} s  最近 {name} {st}", flush=True)


def place(arr_tile, out, n, w):
    """把一个 10° 瓦片的 (…, 120, 120) 块放进全球 1/12° 数组（裁掉 BOX 南界以外）。"""
    r0, c0 = round((BOX[3] - n) * 12), round((w - BOX[0]) * 12)
    r1 = min(r0 + 120, NY)
    if r1 <= r0 or r0 < 0:
        return
    out[..., r0:r1, c0:c0 + 120] = arr_tile[..., :r1 - r0, :]


def merge():
    files = sorted(glob.glob(os.path.join(AGG_DIR, "*.npz")))
    la = np.zeros((NY_, NY, NX), "float32")
    ln = np.zeros((NY_, NY, NX), "float32")
    bc = np.zeros((8, NY, NX), "float32")
    npix = np.zeros((NY, NX), "float32")
    tc = np.full((NY, NX), np.nan, "float32")
    c12 = np.floor((np.arange(1000) + 0.5) * RES1 * 12).astype(int)
    cell = (c12[:, None] * 120 + c12[None, :]).ravel()
    ntc = 0
    for f in files:
        name = os.path.basename(f)
        n, w = tile_origin(name.replace(".npz", ".tif"))
        z = np.load(f)
        for src, dst in ((z["la"], la), (z["ln"], ln), (z["bycls"], bc), (z["npix"], npix)):
            place(src, dst, n, w)
        ft = os.path.join(os.path.dirname(GFC_DIR), "tc01", name.replace("lossyear", "tc01").replace(".npz", ".npy"))
        if os.path.exists(ft):
            t01 = np.load(ft).astype("float64").ravel()
            m = np.bincount(cell, t01, 14400) / np.bincount(cell, None, 14400)
            place(m.reshape(120, 120).astype("float32"), tc, n, w)
            ntc += 1
    pos = npix > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        loss_all = np.where(pos, la / npix, np.nan)
        loss_nat = np.where(pos, ln / npix, np.nan)
        tot = la.sum(0)
        s_nat = np.where(tot > 0, ln.sum(0) / tot, np.nan)
        shares = np.where(tot > 0, bc / tot, np.nan)

    # other 组：全球统一用 export_other 的低配额瓦片（批处理只跑完了两条经度带，不混用）
    bands = ["managed_frac", "agb_mean", "biome", "mat", "map"]
    oth = np.full((len(bands), NY, NX), np.nan, "float32")
    ofiles = sorted(glob.glob(os.path.join(os.path.dirname(GFC_DIR), "other_cheap", "*.npz")))
    for f in ofiles:
        n, w = tile_origin(os.path.basename(f).replace(".npz", ".tif"))
        z = np.load(f)
        place(np.stack([z[b] for b in bands]), oth, n, w)
    nf = len(ofiles)
    lat = BOX[3] - RES * (np.arange(NY) + 0.5)
    lon = BOX[0] + RES * (np.arange(NX) + 0.5)
    ds = xr.Dataset({"tc2000_mean": (("lat", "lon"), tc),
                     "loss_all": (("year", "lat", "lon"), loss_all.astype("float32")),
                     "loss_nat_gfw": (("year", "lat", "lon"), loss_nat.astype("float32")),
                     **{b: (("lat", "lon"), oth[k]) for k, b in enumerate(bands)}},
                    coords={"lat": lat, "lon": lon, "year": list(range(2001, 2023))},
                    attrs={"loss": "GFC v1.10 lossyear tiles aggregated locally (58)",
                           "tc2000": "GEE treecover2000 pyramid (MEAN) at 0.01 deg, then 1/12 deg",
                           "other": "GEE export (54), " + str(bands)})
    ds.to_netcdf(m54.OUT, encoding={k: {"zlib": True} for k in ds.data_vars})
    cls = xr.Dataset({"natural_share": (("lat", "lon"), s_nat.astype("float32")),
                      **{f"share_c{k + 1}": (("lat", "lon"), shares[k].astype("float32")) for k in range(8)}},
                     coords={"lat": lat, "lon": lon},
                     attrs={"drivers": "Sims et al. 2025 v1.3 (Zenodo 19485190)", "natural": str(NATURAL)})
    cls.to_netcdf(SHARE, encoding={k: {"zlib": True} for k in cls.data_vars})

    forest = tc > 10
    names = {1: "永久农业", 2: "硬商品", 3: "轮垦", 4: "采伐", 5: "野火", 6: "居民点与基础设施",
             7: "其他自然扰动", 8: "噪声/非林地"}
    T = ["=" * 76, "58 — 全球 GFC 本地聚合 + GFW 驱动因子（1/12°）", "=" * 76,
         f"损失瓦片 {len(files)} 个，树冠瓦片 {ntc} 个，other 组文件 {nf} 个；输出 {m54.OUT}、{SHARE}",
         f"林地格点（树冠 > 10%）{int(forest.sum())} 个；重度经营 {int((ds.managed_frac.values[forest] > 0.15).sum())} 个",
         f"缺测（林地内）：AGB {int(np.isnan(ds.agb_mean.values[forest]).sum())}，"
         f"MAT {int(np.isnan(ds['mat'].values[forest]).sum())}，biome {int(np.isnan(ds.biome.values[forest]).sum())}", "",
         "全球 GFC 损失按驱动类别的份额（驱动图覆盖范围内）："]
    T += [f"  {k} {nm:10s} {bc[k - 1].sum() / bc.sum():6.1%}" for k, nm in names.items()]
    ra = np.nanmean(loss_all, 0)
    rn = np.nanmean(loss_nat, 0)
    T += ["", f"林地格点年均损失率中位：全部 {np.nanmedian(ra[forest]) * 100:.3f} %/yr，"
          f"自然 {np.nanmedian(rn[forest]) * 100:.3f} %/yr；总量上自然占 {np.nansum(rn[forest]) / np.nansum(ra[forest]):.1%}"]
    text = "\n".join(T)
    print(text)
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write(text + "\n")




def export_other(ee):
    """GEE 交互式：other 组的低配额版本，逐 10° 瓦片取回（只取 GFC 有瓦片的地方）。

      AGB      ESA CCI 2017 的金字塔层（MEAN）直接在 1/12° 取样
      managed  Lesiv GFM 金字塔层（MODE）在 1/480°（约 230 m）取样，本地数 40×40 中
               属 31/32/40/53 类的比例。美国本土 5 个瓦片对两级 reduceResolution：
               取样 1/120° 相关 0.981、> 15% 判定一致 93%；1/480° 相关 0.999、一致 98.5%
      biome、MAT、MAP  与脚本 54 相同的表达式，在 1/12° 取样，与批处理结果完全一致
               AGB 金字塔取样相关 0.975、均值相同
    批处理版（54 的 other 组）全球每条经度带约 5 EECU 时；配额不够时用这个。
    """
    SUB = 40                                          # 1/12° 内 40×40 个取样点
    from concurrent.futures import ThreadPoolExecutor
    out = os.path.join(os.path.dirname(GFC_DIR), "other_cheap")
    os.makedirs(out, exist_ok=True)
    agb = (ee.ImageCollection(m54.AGB).filter(ee.Filter.stringContains("system:index", m54.AGB_YEAR))
           .mosaic().select(m54.AGB_BAND).toFloat())
    gfm = ee.Image(m54.GFM).select("b1").unmask(0).toUint8()
    biome = (ee.FeatureCollection(m54.ECO).filter(ee.Filter.notNull(["BIOME_NUM"]))
             .reduceToImage(["BIOME_NUM"], ee.Reducer.first()).rename("biome").toFloat())
    era = ee.ImageCollection(m54.ERA).filterDate("2001-01-01", "2023-01-01")
    clim = ee.Image.cat(era.select("temperature_2m").mean().subtract(273.15).rename("mat"),
                        era.select("total_precipitation_sum").sum().multiply(1000 / 22).rename("map"))
    clim = clim.setDefaultProjection(ee.ImageCollection(m54.ERA).first().projection()).resample("bilinear")
    img12 = ee.Image.cat(agb.rename("agb_mean"), biome, clim.toFloat())
    names = sorted(os.path.basename(f) for f in glob.glob(os.path.join(GFC_DIR, "*.tif")))

    def req(img, n, w, res, size):
        return {"expression": img, "fileFormat": "NUMPY_NDARRAY",
                "grid": {"dimensions": {"width": size, "height": size},
                         "affineTransform": {"scaleX": res, "shearX": 0, "translateX": w,
                                             "shearY": 0, "scaleY": -res, "translateY": n},
                         "crsCode": "EPSG:4326"}}

    def one(name):
        n, w = tile_origin(name)
        dst = os.path.join(out, name.replace("lossyear", "other").replace(".tif", ".npz"))
        if os.path.exists(dst):
            return 0
        t0 = time.time()
        a = m54.retry(lambda: ee.data.computePixels(req(img12, n, w, RES, 120)))
        if not np.isfinite(np.asarray(a["mat"], "float32")).any():   # 全海洋：经营比例记 0，不取 GFM
            np.savez_compressed(dst, managed_frac=np.zeros((120, 120), "float32"),
                                **{b: np.asarray(a[b], "float32") for b in ("agb_mean", "biome", "mat", "map")})
            return 1
        h = 120 * SUB // 2                            # 分 2×2 块取，每块 2400×2400
        g = np.vstack([np.hstack([m54.retry(lambda: ee.data.computePixels(
                req(gfm, n - qy * 5, w + qx * 5, RES / SUB, h)))["b1"] for qx in range(2)])
            for qy in range(2)])
        man = np.isin(g, m54.GFM_MANAGED).reshape(120, SUB, 120, SUB).mean((1, 3))
        np.savez_compressed(dst, managed_frac=man.astype("float32"),
                            **{b: np.asarray(a[b], "float32") for b in ("agb_mean", "biome", "mat", "map")})
        print(f"  {name[-12:-4]}  {time.time() - t0:5.0f} s", flush=True)
        return 1
    done = 0
    with ThreadPoolExecutor(8) as ex:              # GEE 端限流约每 4 s 一个请求，线程多了不更快
        for k, d in enumerate(ex.map(one, names), 1):
            done += d
            if k % 50 == 0:
                print(f"{k}/{len(names)}", flush=True)
    print(f"other 瓦片新取回 {done} 个", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "fetch":
        fetch()
    elif mode == "aggregate":
        aggregate()
    else:
        ee = m54.init()
        {"export_tc": export_tc, "export_other": export_other, "merge": lambda e: merge()}[mode](ee)
