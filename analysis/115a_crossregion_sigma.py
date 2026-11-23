"""115a — 多区域组合的输入一：各大区气候响应倍增因子在模型之间的相关（共同倍增因子的跨区相关 κ）。

火：ISIMIP3b 27 组（火模型 × 气候模式），各大区林地格点面积加权的过火比例，SSP3-7.0 远期（2071–2100）/ 基准（1985–2014）的对数比
其他扰动：CMIP6 14 个模式，各大区林地格点的土壤水干旱频率倍增因子对数（SSP2-4.5 与 SSP5-8.5 远期的平均，即 SSP3-7.0 的代理）
对每个机制：各大区的 σ（模型间对数比的标准差）与跨大区的相关矩阵 κ（按组合 / 模式计算的皮尔逊相关）
大区：北美、欧洲、北亚、南美、大洋洲（脚本 59 的经纬度框，与 67 的潜在相关拟合一致）
输出：out/wu/crossregion_sigma.npz，out/summary_115a.txt
"""
import os
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


REG = ("北美", "欧洲", "北亚", "南美", "大洋洲")
OUT = "out/wu/crossregion_sigma.npz"
SUMMARY = "out/summary_115a.txt"


def fire():
    m86 = _load("m86", "86_isimip_fire_response.py")
    m59 = _load("m59", "59_global_correlation.py")
    G = m86.grids()
    A, fm = G["A"], G["forest"]
    la2 = np.repeat(G["lat"][:, None], 720, 1)
    lo2 = np.repeat(G["lon"][None, :], 360, 0)
    masks = {r: m59.CONTINENTS[r](lo2, la2) & fm for r in REG}
    rmean = lambda a, mk: np.nansum(a[mk] * A[mk]) / np.sum(A[mk] * np.isfinite(a[mk]))
    C = m86.combos()
    rows = []
    for k, files in C.items():
        ref, _ = m86.annual_mean(files["historical"], 1850, *m86.REF)
        fut, _ = m86.annual_mean(files["ssp370"], 2015, 2071, 2100)
        rows.append([np.log(rmean(fut, masks[r]) / rmean(ref, masks[r])) for r in REG])
        print("fire", k, np.round(rows[-1], 2), flush=True)
    return np.array(rows), [f"{a}|{b}" for a, b in C]


def other():
    m78 = _load("m78", "78_cmip6_spei.py")
    m59 = _load("m59", "59_global_correlation.py")
    m85 = _load("m85", "85_anderegg2022_check.py")
    S = [np.load(f"{m78.DIR}/{f}") for f in sorted(os.listdir(m78.DIR)) if f.startswith("sm_")]
    f10 = np.stack([z["f10"] for z in S])
    lat, lon = m78.LAT1, m78.LON1
    la2, lo2 = np.repeat(lat[:, None], 360, 1), np.repeat(lon[None, :], 180, 0)
    fmask = np.isfinite(m85.read_grd("forestmask10perc")[0])[::-1]
    w = np.cos(np.deg2rad(la2))
    rm = lambda a, mk: np.nansum(a[..., mk] * w[mk], -1) / np.nansum(np.isfinite(a[..., mk]) * w[mk], -1)
    i245, i585 = list(m78.SCEN).index("ssp245"), list(m78.SCEN).index("ssp585")
    rows = []
    for r in REG:
        mk = m59.CONTINENTS[r](lo2, la2) & fmask
        a = np.log(rm(f10[:, i245, 1], mk) / 0.10)
        b = np.log(rm(f10[:, i585, 1], mk) / 0.10)
        rows.append((a + b) / 2)
    return np.array(rows).T


def main():
    fo = other()
    fi, combos = fire()
    L = ["=" * 78, "115a — 共同倍增因子的跨大区相关（模型间）", "=" * 78, ""]
    out = {}
    for nm, X, n in (("火（ISIMIP3b，27 组）", fi, "fire"), ("其他扰动（CMIP6 土壤水，14 个模式）", fo, "other")):
        ok = np.isfinite(X).all(1)
        X = X[ok]
        sig = X.std(0, ddof=1)
        K = np.corrcoef(X.T)
        out[f"{n}_sigma"], out[f"{n}_kappa"], out[f"{n}_logmult"] = sig, K, X
        L += [f"{nm}：有效组合 {ok.sum()}", "  σ（对数倍增因子的模型间标准差）：" + "，".join(f"{r} {s:.2f}" for r, s in zip(REG, sig)),
              "  跨大区相关 κ：", "        " + " ".join(f"{r:>6s}" for r in REG)]
        for i, r in enumerate(REG):
            L.append(f"  {r:6s} " + " ".join(f"{K[i, j]:6.2f}" for j in range(len(REG))))
        off = K[~np.eye(len(REG), dtype=bool)]
        L += [f"  非对角平均 {off.mean():+.2f}，范围 [{off.min():+.2f}, {off.max():+.2f}]", ""]
    np.savez(OUT, regions=np.array(REG), combos=np.array(combos), **out)
    L += ["读法",
          "  · κ 高表示一个模型在各大区同时偏高或偏低：气候响应的不确定性跨大陆共享，全球分散化消不掉它",
          "  · 27 组 / 14 个模式的样本相关误差约 ±0.2–0.3"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
