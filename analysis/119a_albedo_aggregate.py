"""119a — Hasler et al. 2024 反照率与净气候效应（0.005°）汇总到全球 1/6° 网格（与 116 的格点对齐：边界 90°N − k/6、−180° + k/6）。

数据（../albedo_hasler，Harvard Dataverse doi:10.7910/DVN/G17RXL，2026-03-16 版）：
  AlbedoRadiativeForcing[_MinimumValue|_MaximumValue].tif：恢复林木覆盖引起的反照率变化，折合 Mg CO2e/ha（负 = 变暖），
      中位 / 最小 / 最大为六个辐射核的统计量
  NetClimateImpact.tif：Walker et al. 2022 潜在碳储量 + 反照率，Mg CO2e/ha
  范围 90°N–60°S；像元按中心落入的 1/6° 格点求平均（只用有限值，|值| < 1e4）
输出：out/wu/albedo_hasler_16.npz（A_med、A_min、A_max、NCI 的格点平均与像元数，形状 (900, 2160)，行 0 = 90°N）
"""
import os
import time
import numpy as np
import rasterio

D = "../albedo_hasler"
FILES = dict(A_med="AlbedoRadiativeForcing.tif", A_min="AlbedoRadiativeForcing_MinimumValue.tif",
             A_max="AlbedoRadiativeForcing_MaximumValue.tif", NCI="NetClimateImpact.tif")
NY, NX = 900, 2160
OUT = "out/wu/albedo_hasler_16.npz"


def aggregate(path):
    s = np.zeros(NY * NX)
    n = np.zeros(NY * NX)
    with rasterio.open(path) as r:
        T = r.transform
        for _, w in r.block_windows(1):
            a = r.read(1, window=w).astype("float64")
            rows = w.row_off + np.arange(w.height)
            cols = w.col_off + np.arange(w.width)
            lat = T.f + (rows + 0.5) * T.e
            lon = T.c + (cols + 0.5) * T.a
            ii = np.clip(np.floor((90.0 - lat) * 6).astype(int), 0, NY - 1)
            jj = np.clip(np.floor((lon + 180.0) * 6).astype(int), 0, NX - 1)
            idx = (ii[:, None] * NX + jj[None, :]).ravel()
            v = a.ravel()
            ok = np.isfinite(v) & (np.abs(v) < 1e4)
            s += np.bincount(idx[ok], weights=v[ok], minlength=NY * NX)
            n += np.bincount(idx[ok], minlength=NY * NX)
    with np.errstate(invalid="ignore"):
        return (s / n).reshape(NY, NX), n.reshape(NY, NX)


def main():
    out = {}
    for k, f in FILES.items():
        p = os.path.join(D, f)
        if not os.path.exists(p):
            print("缺文件", p)
            continue
        t = time.time()
        out[k], out[f"n_{k}"] = aggregate(p)
        v = out[k][np.isfinite(out[k])]
        print(f"{k}: {time.time() - t:.0f} s，有效格点 {v.size}，分位 5/50/95 = {np.percentile(v, [5, 50, 95]).round(1)}", flush=True)
    np.savez_compressed(OUT, lat_edge_top=90.0, step=1 / 6, **out)


if __name__ == "__main__":
    main()
