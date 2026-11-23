"""91 — 方案 §4.2 的正式估计（INLA 联合估计边际与潜在场）：数据准备。R 端为 91_inla_fit.R。

方案：边际危险率用带空间随机效应与气候协变量的 Cox 模型；潜在场的 Matérn 参数与边际一起在一次 INLA 拟合中估计，
从超参数后验读出；成对复合似然（即我们的四分相关反解，脚本 67）作检验。
本实现（美国太平洋三州，1/6°，2001–2022）
  事件   E_it = 1{当年自然扰动 ≥ 树冠 1%}（与 67 主口径相同）
  模型   probit(P(E_it = 1)) = β0 + β1·FWI_it + β2·SM_it + y_t + u_i + v_it
         y_t   年份 iid（共同年效应，相当于 Cox 的基线危险率逐年值）
         u_i   SPDE Matérn 空间场（持续的空间危险率差异，即边际危险率的空间随机效应 f_i(s)）
         v_it  每年独立重复的 SPDE Matérn 场（年度潜在场：同一年内的空间相关）
         probit 而非 cloglog：潜在变量 = 线性预测 + N(0,1)，可直接与高斯 copula 下的四分相关比较
  协变量 FWI_it：当年日 FWI 95% 分位（脚本 73）在格点内标准化；SM_it：当年 6–9 月 ERA5 根区土壤水距平在格点内标准化（负 = 干）
输出：out/wu/inla_pacific.csv（每行一个格点 × 年），out/wu/inla_pacific_cells.csv（格点坐标，km，Albers 等积）
"""
import glob
import importlib.util as ilu
import numpy as np
import pandas as pd
import eccodes
from rasterio.warp import transform


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m88 = _load("m88", "88_real_portfolio_west.py")
THR = 0.01


def era5_summer_sm(lat, lon):
    """2001–2022 每年 6–9 月根区（0–100 cm 层厚加权）土壤水均值，取最近的 0.25° 格点。"""
    il = np.rint((90.0 - lat) / 0.25).astype(int)
    io = np.rint((lon % 360) / 0.25).astype(int) % 1440
    wt = {"swvl1": 0.07, "swvl2": 0.21, "swvl3": 0.72}
    acc = np.zeros((22, len(lat)))
    n = np.zeros(22)
    for f in sorted(glob.glob("../raw/ERA5_SM/swvl_*.grib")):
        with open(f, "rb") as fh:
            while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
                dd = eccodes.codes_get(h, "dataDate")
                y, mo = dd // 10000, dd // 100 % 100
                if 2001 <= y <= 2022 and 6 <= mo <= 9:
                    sn = eccodes.codes_get(h, "shortName")
                    v = eccodes.codes_get_values(h).reshape(721, 1440)
                    acc[y - 2001] += wt[sn] * v[il, io]
                    if sn == "swvl1":
                        n[y - 2001] += 1
                eccodes.codes_release(h)
    return acc / n[:, None]


def main():
    c = m88.cells()
    m59 = m88.m59
    rate, lat, lon, *_ = m59.load(2)
    i = np.array([np.argmin(abs(lat - a)) for a in c["lat"]])
    j = np.array([np.argmin(abs(lon - b)) for b in c["lon"]])
    r = rate[:, i, j]
    E = (np.nan_to_num(r) > THR).astype(int)                          # (22, M)
    f = np.load("out/wu/fwi_annual_025.npz")
    fy = f["years"]
    fi = np.clip(np.rint((89.875 - c["lat"]) / 0.25).astype(int), 0, 719)
    fj = np.clip(np.rint((c["lon"] + 179.875) / 0.25).astype(int), 0, 1439)
    fwi = f["p95"][(fy >= 2001) & (fy <= 2022)][:, fi, fj].astype("float64")
    sm = era5_summer_sm(c["lat"], c["lon"])
    z = lambda a: (a - np.nanmean(a, 0)) / np.where(np.nanstd(a, 0) > 0, np.nanstd(a, 0), 1)
    fwi_z, sm_z = np.nan_to_num(z(fwi)), np.nan_to_num(z(sm))
    x, y = transform("EPSG:4326", "EPSG:5070", c["lon"].tolist(), c["lat"].tolist())
    cells = pd.DataFrame(dict(cell=np.arange(c["M"]) + 1, x_km=np.array(x) / 1000, y_km=np.array(y) / 1000,
                              lat=c["lat"], lon=c["lon"], state=np.array(m88.STATES)[c["state"]]))
    cells.to_csv("out/wu/inla_pacific_cells.csv", index=False)
    T, M = E.shape
    df = pd.DataFrame(dict(cell=np.tile(np.arange(M) + 1, T), year=np.repeat(np.arange(2001, 2023), M),
                           event=E.ravel(), fwi=fwi_z.ravel(), sm=sm_z.ravel()))
    df.to_csv("out/wu/inla_pacific.csv", index=False)
    print(f"写出 {len(df)} 行（{M} 格点 × {T} 年）；事件比例 {E.mean():.3f}；"
          f"事件与 FWI 的相关 {np.corrcoef(E.ravel(), fwi_z.ravel())[0, 1]:+.3f}，与 SM {np.corrcoef(E.ravel(), sm_z.ravel())[0, 1]:+.3f}")


if __name__ == "__main__":
    main()
