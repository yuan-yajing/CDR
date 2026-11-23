"""68 — LUH2 v2h 历史土地利用转换与 GFC × GFW 驱动因子的交叉核对（2001–2014，0.25°）。

方案 §4.1「土地利用变化风险」：情景用 LUH2（Riahi 2017 的 SSP），相关长度由「观测到的土地利用转换的
空间自相关」估计。LUH2 v2h 是历史重建（HYDE 的国家/州统计按规则降尺度到 0.25°），GFC × GFW
（脚本 62）是 30 m 卫星观测的林地损失归因。两者重叠的年份是 2001–2014。

口径
----
  LUH2 毁林   林地（primf、secdf）→ 农地（c3ann、c4ann、c3per、c4per、c3nfx）、牧场 pastr、
              草场 range、城市 urban 的毛转换（LUH2 说明：林地转草场即视为清除）
  LUH2 采伐   林地木材采伐面积 primf_harv + secmf_harv + secyf_harv
  LUH2 林→非林次生  primf_to_secdn + secdf_to_secdn，单列
  GFC  毁林   驱动 1 永久农业 + 2 硬商品 + 6 居民点；轮垦（3）与采伐（4）单列
  单位都是「占格点面积的比例/年」；时间对齐：LUH2 的第 t 个转换是 t → t+1 年，记为 t+1 年
  （GFC lossyear = Y 表示 Y 年内的损失）

核对内容
--------
  1 全球与各大区年均面积（km²/年）
  2 大区年序列的相关（2001–2014）
  3 格点多年均值的空间相关（林地格点）
  4 年际相关结构：两两相关 ρ̄ 与随覆盖半径的变化（方案要用它估相关长度）
"""
import os
import importlib.util as ilu
import numpy as np
import netCDF4 as nc
import xarray as xr
from scipy.stats import spearmanr

LUH = "../luh2"
SUMMARY = "out/summary_68.txt"
CACHE = "out/wu/luh2_2001_2014.npz"
Y0, Y1 = 2001, 2014
FOREST = ("primf", "secdf")
TARGET = ("urban", "c3ann", "c4ann", "c3per", "c4per", "c3nfx", "pastr", "range")
HARV = ("primf_harv", "secmf_harv", "secyf_harv")
TO_SECDN = ("primf_to_secdn", "secdf_to_secdn")


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m59 = _load("m59", "59_global_correlation.py")


def read_luh2():
    """返回 dict：deforest / harvest / to_secdn，形状 (14, 720, 1440)，记为 2001–2014 年。"""
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        return {k: z[k] for k in z.files}
    d = nc.Dataset(f"{LUH}/transitions.nc")
    t0 = (Y0 - 1) - 850                       # 第 t0 个转换 = (Y0−1) → Y0
    sl = slice(t0, t0 + (Y1 - Y0 + 1))
    acc = lambda names: sum(np.ma.filled(d[v][sl].astype("float64"), 0.0) for v in names)
    out = {"deforest": acc([f"{a}_to_{b}" for a in FOREST for b in TARGET]),
           "harvest": acc(HARV), "to_secdn": acc(TO_SECDN)}
    s = nc.Dataset(f"{LUH}/states.nc")
    out["forest2000"] = sum(np.ma.filled(s[v][2000 - 850], 0.0) for v in FOREST)
    out["carea"] = np.ma.filled(nc.Dataset(f"{LUH}/staticData_quarterdeg.nc")["carea"][:], 0.0)
    out["land"] = ~np.ma.getmaskarray(d["primf_to_c3ann"][t0])
    np.savez_compressed(CACHE, **{k: np.asarray(v, "float32") if v.dtype != bool else v for k, v in out.items()})
    return out


def read_gfc():
    """脚本 62 的 1/12° 逐年损失（−56°…80°）→ 0.25° 全球网格（3×3 平均），2001–2014。"""
    ds = xr.open_dataset("out/wu/gfc_loss_by_driver_global.nc").sel(year=slice(Y0, Y1))
    g = xr.open_dataset("out/wu/gee_global_8km.nc")
    def to025(a):                              # (T, 1632, 4320) → (T, 544, 1440)，放进 720 行的全球网格
        T, ny, nx = a.shape
        b = np.nanmean(a.reshape(T, ny // 3, 3, nx // 3, 3), axis=(2, 4))
        out = np.full((T, 720, 1440), np.nan, "float32")
        out[:, 40:40 + ny // 3] = b                 # 0.25° 第 40 行的上沿是 80°N
        return out
    res = {k: to025(ds[f"loss_{k}"].values) for k in ("deforest", "shifting", "logging", "natural")}
    tc = g.tc2000_mean.values[None]
    res["tc2000"] = to025(tc)[0]
    return res


def detrend(a):
    T = a.shape[0]
    x = np.arange(T) - (T - 1) / 2
    return a - np.outer(x, (x @ a) / (x @ x))


def rho_curve(r, la, lo, rng, radii=(100, 500, 2000), n_center=40):
    from scipy.spatial import cKDTree
    P = m59.xyz(la, lo)
    tree = cKDTree(P)
    cen = rng.choice(len(la), min(n_center, len(la)), replace=False)
    out = {}
    for D in radii:
        rad = 2 * np.sin(D / 6371 / 2)
        v = [m59.rho_pair(r[:, nb]) for nb in tree.query_ball_point(P[cen], rad) if len(nb) >= 30]
        v = [x for x in v if np.isfinite(x)]
        out[D] = np.median(v) if len(v) >= 10 else np.nan
    return out


def border_test(rs, la, lo, cc, rng, bins=((50, 150), (150, 300)), nmax=8000):
    """同距离段内，同国点对与跨国点对的平均相关。rs：若干 (T, M) 序列，同一批格点。"""
    from scipy.spatial import cKDTree
    k = rng.choice(len(la), min(nmax, len(la)), replace=False)
    P = m59.xyz(la[k], lo[k])
    pr = cKDTree(P).query_pairs(2 * np.sin(bins[-1][1] / 6371 / 2), output_type="ndarray")
    i, j = k[pr[:, 0]], k[pr[:, 1]]
    d = 2 * 6371 * np.arcsin(np.clip(np.linalg.norm(P[pr[:, 0]] - P[pr[:, 1]], axis=1) / 2, 0, 1))
    same = cc[i] == cc[j]
    out = []
    for r in rs:
        z = (r - r.mean(0)) / r.std(0, ddof=1)
        c = (z[:, i] * z[:, j]).sum(0) / (r.shape[0] - 1)
        row = []
        for b0, b1 in bins:
            s = (d >= b0) & (d < b1)
            row += [c[s & same].mean(), c[s & ~same].mean(), int((s & ~same).sum())]
        out.append(row)
    return out


def main():
    rng = np.random.default_rng(68)
    lu = read_luh2()
    gf = read_gfc()
    lat = 89.875 - 0.25 * np.arange(720)
    lon = -179.875 + 0.25 * np.arange(1440)
    la2 = np.repeat(lat[:, None], 1440, 1)
    lo2 = np.repeat(lon[None, :], 720, 0)
    A = lu["carea"]
    forest = (gf["tc2000"] > 10) & lu["land"]
    yrs = np.arange(Y0, Y1 + 1)
    tot = lambda a, mk: np.nansum(a[:, mk] * A[mk], axis=1)       # km²/年，逐年
    L = ["=" * 78, "68 — LUH2 v2h 历史转换 × GFC × GFW 驱动因子（2001–2014，0.25°）", "=" * 78,
         f"林地格点（GFC 2000 年树冠 > 10% 且 LUH2 陆地）{int(forest.sum())} 个", ""]
    regions = {"全球": lambda lo, la: np.ones_like(la, bool), **m59.CONTINENTS}
    L.append("一　年均面积（千 km²/年），林地格点内；括号内为 2001–2014 年序列与 LUH2 的相关")
    L.append(f"{'大区':8s} {'LUH2毁林':>9s} {'GFC毁林':>14s} {'GFC毁林+轮垦':>16s} │ {'LUH2采伐':>9s} {'GFC采伐':>14s}")
    for nm, f in regions.items():
        mk = f(lo2, la2) & forest
        ld, lh = tot(lu["deforest"], mk), tot(lu["harvest"], mk)
        gd, gs, gl = tot(gf["deforest"], mk), tot(gf["shifting"], mk), tot(gf["logging"], mk)
        c = lambda a, b: np.corrcoef(a, b)[0, 1]
        L.append(f"{nm:8s} {ld.mean()/1e3:9.1f} {gd.mean()/1e3:7.1f}({c(ld, gd):+.2f}) {(gd+gs).mean()/1e3:9.1f}"
                 f"({c(ld, gd+gs):+.2f}) │ {lh.mean()/1e3:9.1f} {gl.mean()/1e3:7.1f}({c(lh, gl):+.2f})")
    L += ["  LUH2 primf/secdf_to_secdn 在 v2h 中恒为 0（林地只经采伐变次生林，不直接变次生非林），未列",
          "  LUH2 采伐面积由木材采伐量按生物量密度换算（次生幼林密度低则面积大）；GFC 只计林冠全失的像元，量级不可比，只看年序列", ""]

    L.append("二　格点多年均值（2001–2014）的空间对应：林地格点间的相关（Pearson / Spearman）")
    L.append(f"{'大区':8s} {'毁林：LUH2 vs GFC毁林':>22s} {'vs GFC毁林+轮垦':>16s} {'采伐：LUH2 vs GFC采伐':>22s}")
    for nm, f in regions.items():
        mk = f(lo2, la2) & forest
        ld, lh = lu["deforest"].mean(0)[mk], lu["harvest"].mean(0)[mk]
        gd = np.nan_to_num(gf["deforest"].mean(0)[mk])
        gs = np.nan_to_num(gf["shifting"].mean(0)[mk])
        gl = np.nan_to_num(gf["logging"].mean(0)[mk])
        pc = lambda a, b: f"{np.corrcoef(a, b)[0, 1]:+.2f}/{spearmanr(a, b)[0]:+.2f}"
        L.append(f"{nm:8s} {pc(ld, gd):>22s} {pc(ld, gd + gs):>16s} {pc(lh, gl):>22s}")
    L.append("")

    L.append("三　年际相关结构（毁林；两两相关 ρ̄、地板 1/ρ̄；同一批格点：两套数据都有变化的林地格点）")
    L.append("    — = 该半径内有 ≥ 30 个格点的中心不足 10 个")
    L.append(f"{'大区':8s} {'格点':>6s} │ {'LUH2 ρ̄':>8s} {'1/ρ̄':>5s} {'去趋势ρ̄':>8s} │ {'GFC ρ̄':>8s} {'1/ρ̄':>5s} {'去趋势ρ̄':>8s}"
             f" │ 1/ρ̄ 随半径（100/500/2000 km）LUH2 ‖ GFC")
    rob, bor = [], []
    cc = np.ma.filled(nc.Dataset(f"{LUH}/staticData_quarterdeg.nc")["ccode"][:], -1)
    keep = yrs != 2010                         # LUH2 在 2010 年有跳变（北亚为中位年的 42 倍）
    for nm, f in m59.CONTINENTS.items():
        mk = f(lo2, la2) & forest
        tl = tot(lu["deforest"], mk)
        rl, rg = lu["deforest"][:, mk], np.nan_to_num(gf["deforest"][:, mk])
        ok = (rl.std(0) > 0) & (rg.std(0) > 0)
        rl, rg, la, lo = rl[:, ok], rg[:, ok], la2[mk][ok], lo2[mk][ok]
        if rl.shape[1] < 200:
            continue
        a, b = m59.rho_pair(rl), m59.rho_pair(rg)
        ad, bd = m59.rho_pair(detrend(rl)), m59.rho_pair(detrend(rg))
        cl, cg = rho_curve(rl, la, lo, rng), rho_curve(rg, la, lo, rng)
        inv = lambda x: "    —" if not np.isfinite(x) else (f"{1/x:5.0f}" if x > 0 else "  inf")
        L.append(f"{nm:8s} {rl.shape[1]:6d} │ {a:8.3f} {inv(a)} {ad:8.3f} │ {b:8.3f} {inv(b)} {bd:8.3f} │ "
                 + "/".join(inv(cl[D]).strip() for D in cl) + " ‖ " + "/".join(inv(cg[D]).strip() for D in cg))
        print(L[-1], flush=True)
        bl, bg = border_test((rl, rg), la, lo, cc[mk][ok], rng)
        if bl[2] >= 200:
            bor.append(f"{nm:8s} " + "  ".join(f"{x[0]:+.3f}/{x[1]:+.3f}" for x in (bl, bg))
                       + "  " + "  ".join(f"{x[3]:+.3f}/{x[4]:+.3f}" for x in (bl, bg)) + f"   {bl[2]:6d}")
        k = rl[keep][:, rl[keep].std(0) > 0]
        rob.append(f"{nm:8s} LUH2 2010 年 / 中位年 {tl[9] / np.median(tl):6.2f}   去掉 2010 后 LUH2 ρ̄ {m59.rho_pair(k):.3f}（原 {a:.3f}）")
    L += ["", "稳健性：LUH2 毁林在 2010 年有跳变，去掉这一年后 ρ̄ 几乎不变，高同步不是这处接缝造成的"] + ["  " + x for x in rob]
    L += ["", "四　国界检验（毁林年序列的点对相关，同一距离段内：同国点对 / 跨国点对）",
          "    LUH2 的年际变化若来自国家统计分摊，同国点对应明显高于同距离的跨国点对；卫星观测不应有这一跳",
          f"{'大区':8s}   50–150 km：LUH2      GFC      150–300 km：LUH2     GFC    跨国点对数(50–150)"]
    L += ["  " + x for x in bor]
    L += ["",
          "读法",
          "  · LUH2 的格点年际变化来自国家统计按规则分摊：同距离下同国点对相关 0.60–0.84、跨国 0.06–0.38，",
          "    GFC 同国与跨国相近（第四节）。LUH2 能给情景下的转换量，给不了项目尺度的相关结构",
          "  · 方案「由观测转换的空间自相关估相关长度」应以 GFC × GFW（脚本 62）为准",
          "  · LUH2 毁林是林地→农牧城市的毛转换（含轮垦清除）；GFC 毁林只计主导驱动为永久转换的像元"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
