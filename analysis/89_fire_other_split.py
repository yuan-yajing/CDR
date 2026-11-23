"""89 — 美国太平洋三州：GFC 林地损失按驱动分成「野火」（Sims 类 5）与「其他自然扰动」（类 7），逐年，1/6°。

方案按扰动机制分别给危险率与气候响应（火：ISIMIP3b；其他：CMIP6 土壤水干旱频率），58/62 只存了二者之和。
这里用 62 的瓦片聚合函数，只换分组，只算覆盖 30–50°N、130–110°W 的 4 个 GFC 瓦片。
输出：out/wu/pacific_fire_other_16km.npz（fire、other：(22, ny, nx) 占树冠比例；lat、lon），与 59 load(2) 同网格
"""
import os
import glob
import importlib.util as ilu
import numpy as np
import xarray as xr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m62 = _load("m62", "62_gfc_by_driver.py")
m58 = m62.m58
m62.GROUPS = {"fire": (5,), "other": (7,)}
m62.AGG_DIR = "../raw/GFC_v110/agg_1_12_fire_other"
TILES = ("50N_130W", "50N_120W", "40N_130W", "40N_120W")
OUT = "out/wu/pacific_fire_other_16km.npz"
BOX = (30.0, 50.0, -130.0, -110.0)


def main():
    files = [f for f in sorted(glob.glob(os.path.join(m58.GFC_DIR, "*.tif"))) if any(t in os.path.basename(f) for t in TILES)]
    assert len(files) == 4, files
    m58.drivers()
    for f in files:
        print(m62.agg_tile(f), flush=True)
    NY, NX = m58.NY, m58.NX
    loss = np.zeros((2, m62.NY_, NY, NX), "float32")
    npix = np.zeros((NY, NX), "float32")
    for f in files:
        n, w = m58.tile_origin(os.path.basename(f))
        z = np.load(os.path.join(m62.AGG_DIR, os.path.basename(f).replace(".tif", ".npz")))
        m58.place(z["loss"], loss, n, w)
        m58.place(z["npix"], npix, n, w)
    g = xr.open_dataset(m58.m54.OUT)
    lat, lon = g.lat.values, g.lon.values
    rs = np.where((lat > BOX[0]) & (lat < BOX[1]))[0]
    cs = np.where((lon > BOX[2]) & (lon < BOX[3]))[0]
    even = lambda i0, i1: (i0 - i0 % 2, i0 - i0 % 2 + 2 * int(np.ceil((i1 + 1 - (i0 - i0 % 2)) / 2)))
    r0, r1 = even(rs[0], rs[-1])                                  # 与 59 load(2) 的 2×2 块对齐（从全球第 0 行起）
    c0, c1 = even(cs[0], cs[-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(npix > 0, loss / npix, np.nan)[:, :, r0:r1, c0:c1]
    tc = g.tc2000_mean.values[r0:r1, c0:c1].astype("float64") / 100.0
    blk = lambda a: np.nanmean(a.reshape(a.shape[:-2] + (a.shape[-2] // 2, 2, a.shape[-1] // 2, 2)), axis=(-3, -1))
    fr, tcb = blk(frac), blk(tc)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(tcb > 0.10, fr / np.where(tcb > 0, tcb, 1), np.nan)
    la, lo = lat[r0:r1].reshape(-1, 2).mean(1), lon[c0:c1].reshape(-1, 2).mean(1)
    np.savez_compressed(OUT, fire=rate[0].astype("float32"), other=rate[1].astype("float32"), lat=la, lon=lo, years=np.arange(2001, 2023))
    print(f"写出 {OUT}：网格 {rate.shape[2:]}，林地格点 {int(np.isfinite(rate[0, 0]).sum())}；"
          f"年均占树冠比例 火 {np.nanmean(rate[0]) * 100:.3f}%，其他 {np.nanmean(rate[1]) * 100:.3f}%")
    m59 = _load("m59", "59_global_correlation.py")
    rr, lat2, lon2, *_ = m59.load(2)
    i0 = int(np.argmin(abs(lat2 - la[0])))
    j0 = int(np.argmin(abs(lon2 - lo[0])))
    sub = rr[:, i0:i0 + len(la), j0:j0 + len(lo)]
    d = np.nanmax(np.abs(sub - (rate[0] + rate[1])))
    print(f"核对：火 + 其他 与 59 的自然扰动率最大差 {d:.2e}（网格起点 {lat2[i0]:.3f}/{la[0]:.3f}, {lon2[j0]:.3f}/{lo[0]:.3f}）")


if __name__ == "__main__":
    main()
