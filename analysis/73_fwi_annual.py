"""73 — CEMS 火险指数 FWI（ERA5 驱动，GEFF v4.1）逐日 → 逐年指标，放到 GFED5 的 0.25° 格点上。

输入   ../raw/CEMS_FWI/fwi_<年>.grib，1997–2022，逐日，0.25° 规则网格
       纬度 90 → −90（721 行，格点在 0.25° 的整数倍上），经度 0 → 359.75；只有陆地有值
指标   每个格点每年：日 FWI 的均值、95% 分位数（火季极端）、FWI > 30 的天数
       日历年；南半球火季跨年（如澳洲 12–2 月），此处不另做火年
网格   GFED5 / LUH2 的 0.25° 格点中心（纬度 89.875 → −89.875，经度 −179.875 → 179.875）恰在
       FWI 四个相邻格点的正中，取四点的平均（缺测不计）
输出   out/wu/fwi_annual_025.npz：years、mean、p95、ndays30，形状 (年, 720, 1440)，float32
"""
import os
import numpy as np
import eccodes

SRC = "../raw/CEMS_FWI"
OUT = "out/wu/fwi_annual_025.npz"
Y0, Y1 = 1997, 2022
NI, NJ = 1440, 721


def read_year(y):
    """返回 (天, 陆地点) 的 float32 与陆地点的扁平索引。"""
    vals, idx = [], None
    with open(f"{SRC}/fwi_{y}.grib", "rb") as f:
        while (h := eccodes.codes_grib_new_from_file(f)) is not None:
            assert eccodes.codes_get(h, "Ni") == NI and eccodes.codes_get(h, "Nj") == NJ
            miss = eccodes.codes_get(h, "missingValue")
            v = eccodes.codes_get_values(h)
            eccodes.codes_release(h)
            if idx is None:
                idx = np.flatnonzero(v != miss)
            vals.append(v[idx].astype("float32"))
    return np.stack(vals), idx


def to025(a_flat, idx):
    """FWI 网格上的年指标（陆地点）→ 0.25° 格点中心，四点平均。"""
    F = np.full(NI * NJ, np.nan, "float32")
    F[idx] = a_flat
    F = F.reshape(NJ, NI)
    k = (720 + np.arange(1440)) % NI                     # GFED 第 c 列西侧的 FWI 列
    k1 = (k + 1) % NI
    st = np.stack([F[:-1][:, k], F[1:][:, k], F[:-1][:, k1], F[1:][:, k1]])
    with np.errstate(all="ignore"):
        return np.nanmean(st, axis=0)


def main():
    years = np.arange(Y0, Y1 + 1)
    out = {k: np.full((len(years), 720, 1440), np.nan, "float32") for k in ("mean", "p95", "ndays30")}
    for t, y in enumerate(years):
        v, idx = read_year(y)
        out["mean"][t] = to025(v.mean(0), idx)
        out["p95"][t] = to025(np.percentile(v, 95, axis=0), idx)
        out["ndays30"][t] = to025((v > 30).sum(0).astype("float32"), idx)
        print(f"{y}: {v.shape[0]} 天，陆地点 {v.shape[1]}，全球陆地均值 {np.nanmean(out['mean'][t]):.2f}，"
              f"p95 均值 {np.nanmean(out['p95'][t]):.2f}", flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, years=years, **out)
    print("saved", OUT)


if __name__ == "__main__":
    main()
