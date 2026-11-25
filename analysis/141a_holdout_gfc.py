"""141a - Locked holdout test, data step for tests C and D: wildfire and other natural loss on the pilot grid,
2001-2025, from Global Forest Change 2025 v1.13.

Downloads the four lossyear tiles of script 89 from the GFC 2025 v1.13 release and aggregates them exactly as
script 89 (driver classes 5 and 7 of the Sims et al. v1.3 map, 1/12 degree counts, canopy share at 1/6 degree with
tree cover in 2000 above 10%), with 25 loss years instead of 22.
Usage: python 141a_holdout_gfc.py   (HTTPS_PROXY is honoured)
Output: out/holdout/obs/pacific_fire_other_16km_holdout.npz (fire, other: (25, ny, nx); lat, lon, years)
"""
import importlib.util as ilu
import os
import numpy as np
import requests
import xarray as xr


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


VERSION = "GFC-2025-v1.13"
URL = f"https://storage.googleapis.com/earthenginepartners-hansen/{VERSION}"
TILE_DIR = "../raw/GFC_v113/lossyear"
AGG_DIR = "../raw/GFC_v113/agg_1_12_fire_other"
TILES = ("50N_130W", "50N_120W", "40N_130W", "40N_120W")
NYEARS = 25
OUT = "out/holdout/obs/pacific_fire_other_16km_holdout.npz"


def fetch():
    os.makedirs(TILE_DIR, exist_ok=True)
    files = []
    for t in TILES:
        name = f"Hansen_{VERSION}_lossyear_{t}.tif"
        dst = os.path.join(TILE_DIR, name)
        if not os.path.exists(dst):
            with requests.get(f"{URL}/{name}", stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(dst + ".part", "wb") as fh:
                    for b in r.iter_content(1 << 20):
                        fh.write(b)
            os.replace(dst + ".part", dst)
        files.append(dst)
    return files


def main():
    files = fetch()
    m89 = _load("m89", "89_fire_other_split.py")
    m62, m58 = m89.m62, m89.m58
    m62.NY_ = NYEARS
    m62.AGG_DIR = AGG_DIR
    m58.drivers()
    for f in files:
        print(m62.agg_tile(f), flush=True)
    NY, NX = m58.NY, m58.NX
    loss = np.zeros((2, NYEARS, NY, NX), "float32")
    npix = np.zeros((NY, NX), "float32")
    for f in files:
        n, w = m58.tile_origin(os.path.basename(f))
        z = np.load(os.path.join(AGG_DIR, os.path.basename(f).replace(".tif", ".npz")))
        m58.place(z["loss"], loss, n, w)
        m58.place(z["npix"], npix, n, w)
    g = xr.open_dataset(m58.m54.OUT)
    lat, lon = g.lat.values, g.lon.values
    B = m89.BOX
    rs = np.where((lat > B[0]) & (lat < B[1]))[0]
    cs = np.where((lon > B[2]) & (lon < B[3]))[0]
    even = lambda i0, i1: (i0 - i0 % 2, i0 - i0 % 2 + 2 * int(np.ceil((i1 + 1 - (i0 - i0 % 2)) / 2)))
    r0, r1 = even(rs[0], rs[-1])
    c0, c1 = even(cs[0], cs[-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(npix > 0, loss / npix, np.nan)[:, :, r0:r1, c0:c1]
    tc = g.tc2000_mean.values[r0:r1, c0:c1].astype("float64") / 100.0
    blk = lambda a: np.nanmean(a.reshape(a.shape[:-2] + (a.shape[-2] // 2, 2, a.shape[-1] // 2, 2)), axis=(-3, -1))
    fr, tcb = blk(frac), blk(tc)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(tcb > 0.10, fr / np.where(tcb > 0, tcb, 1), np.nan)
    la, lo = lat[r0:r1].reshape(-1, 2).mean(1), lon[c0:c1].reshape(-1, 2).mean(1)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, fire=rate[0].astype("float32"), other=rate[1].astype("float32"), lat=la, lon=lo,
                        years=np.arange(2001, 2001 + NYEARS), source=np.array(VERSION))
    print(f"wrote {OUT}: grid {rate.shape[2:]}, years 2001-{2000 + NYEARS}")


if __name__ == "__main__":
    main()
