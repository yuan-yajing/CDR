"""17 — 两区域对照：美国本土 vs 欧洲，相同方法下的 rho_c 与 Meff。

为什么需要这一步
----------------
Wu et al. 的全球逆转风险图集尚未公开（预印本 Open Research 段：
"will be published when the paper is accepted"），故全球参数拿不到。
退而用两个独立区域做对照，并以区域间差异本身作为「rho_c 非普适常数」的证据。

可比性处理
----------
两套数据性质不同：
  EFDA        卫星观测，30 m，1985-2023（39 年），二值事件
  fire_terraclim  模型输出，16 km，1984-2018（35 年），月概率
时间跨度几乎重叠，可比；但空间尺度差 500 倍，而 rho_c 依赖聚合尺度。
故对 EFDA 在 990 m / 3.3 km / 9.9 km / 16.5 km 四个尺度重算，
与火灾的 16 km 在同一尺度上比较。

必须保留的限定：EFDA 是观测，火灾场是模型输出。模型的空间平滑会抬高
rho_c（共同信号占比更大），故美国侧的值预期偏高，差异不能全归因于地区。
"""
import os, numpy as np, rasterio, zarr

EX = "../extracted"
BASE = "../anderegg/forest-risks-archive-v1.0"
OUT = "out"
os.makedirs(OUT, exist_ok=True)

AGENT = 1                       # 风倒/甲虫
MIN_FRAC = 0.2                  # 块内森林像元占比下限
SCALES = [33, 110, 330, 550]    # x30 m = 990 m / 3.3 km / 9.9 km / 16.5 km
CA = dict(lat=(32.5, 42.0), lon=(-124.5, -114.0))


def block_sum(a, k):
    ny, nx = a.shape
    ny2, nx2 = (ny // k) * k, (nx // k) * k
    if ny2 == 0 or nx2 == 0:
        return None
    return a[:ny2, :nx2].reshape(ny2 // k, k, nx2 // k, k).sum(axis=(1, 3))


def rho_c_from_rates(rates):
    """rates: (nT, ny, nx) 年发生率，含 NaN。
    只扣每格的时间均值（保留共同年效应），返回 rho_c、Meff、方差分解。"""
    blk_mean = np.nanmean(rates, axis=0)
    res = rates - blk_mean[None, :, :]
    ok = np.isfinite(res).all(axis=0)
    M = int(ok.sum())
    if M < 50:
        return None
    R = res[:, ok]
    nT = R.shape[0]
    dof = nT / (nT - 1.0)
    var_cell = float(np.mean(np.var(R, axis=0, ddof=0)) * dof)
    year_mean = R.mean(axis=1)
    var_year = float(np.var(year_mean, ddof=1))
    if var_cell <= 0:
        return None
    rho_c = var_year / var_cell
    meff = var_cell / var_year if var_year > 0 else np.inf
    return dict(M=M, nT=nT, var_cell=var_cell, var_year=var_year,
                rho_c=rho_c, meff=meff)


STRIP = 1650        # 33/110/330/550 的公倍数，条带高；单条带约 54 MB


def _accum_strip(acc, fblk, hit_strip, r0, scales):
    """把一个行条带聚合进各尺度的块计数。r0 为条带起始行（各 k 的整数倍）。"""
    for k in scales:
        if k not in acc:
            continue
        hb = block_sum(hit_strip.astype(np.int32), k)
        if hb is None:
            continue
        br0 = r0 // k
        acc[k][br0:br0 + hb.shape[0], :hb.shape[1]] += hb


def efda_all_scales(country, scales=SCALES):
    """按行条带读取，避免单波段全读（捷克单波段 int32 约 753 MB，
    加 astype 的副本瞬时超 1.5 GB，此前两版都因此被杀）。
    条带高 1650 行是所有块尺寸的公倍数，故块边界不跨条带。"""
    import gc
    ag = f"{EX}/{country}/disturbance_agent_1985_2023_{country}.tif"
    fm = f"{EX}/{country}/forest_mask_{country}.tif"
    if not (os.path.exists(ag) and os.path.exists(fm)):
        return {}

    with rasterio.open(fm) as ds:
        H, W = ds.height, ds.width
        fblk = {}
        for k in scales:
            ny, nx = H // k, W // k
            if ny > 0 and nx > 0:
                fblk[k] = np.zeros((ny, nx), dtype=np.int64)
        for r0 in range(0, (H // STRIP) * STRIP, STRIP):
            strip = ds.read(1, window=rasterio.windows.Window(0, r0, W, STRIP))
            _accum_strip(fblk, None, (strip == 1), r0, [k for k in fblk])
            del strip
        gc.collect()

    out = {}
    with rasterio.open(ag) as ds:
        nb = ds.count
        rates = {k: np.full((nb,) + fblk[k].shape, np.nan, dtype=np.float32)
                 for k in fblk}
        for bi in range(1, nb + 1):
            hacc = {k: np.zeros_like(fblk[k]) for k in fblk}
            for r0 in range(0, (H // STRIP) * STRIP, STRIP):
                strip = ds.read(bi, window=rasterio.windows.Window(0, r0, W, STRIP))
                _accum_strip(hacc, None, (strip == AGENT), r0, [k for k in fblk])
                del strip
            for k in fblk:
                need = MIN_FRAC * k * k
                with np.errstate(invalid="ignore", divide="ignore"):
                    rates[k][bi - 1] = np.where(fblk[k] >= need,
                                                hacc[k] / np.maximum(fblk[k], 1), np.nan)
            del hacc
            gc.collect()

    for k in list(fblk):
        r = rho_c_from_rates(rates[k].astype(np.float64))
        if r:
            out[k * 30 / 1000.0] = r
        rates[k] = None
        gc.collect()
    return out


def fire_us_annual(region=None):
    """fire_terraclimate 月概率 -> 年概率 (35, 195, 302)。region='CA' 则裁到加州。"""
    z = zarr.open(f"{BASE}/fire_terraclimate.zarr/fire_terraclimate.zarr", mode="r")
    h = z["historical"]
    nT = h.shape[0] // 12
    out = np.full((nT,) + h.shape[1:], np.nan)
    for y in range(nT):
        blk = h[y*12:(y+1)*12, :, :]
        with np.errstate(invalid="ignore"):
            out[y] = np.nanmean(blk, axis=0) * 12.0
    if region == "CA":
        lat = z["lat"][:]; lon = z["lon"][:]
        m = ((lat >= CA["lat"][0]) & (lat <= CA["lat"][1]) &
             (lon >= CA["lon"][0]) & (lon <= CA["lon"][1]))
        out = np.where(m[None, :, :], out, np.nan)
    return out


def main():
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)

    say("=" * 78)
    say("17 — 两区域对照：欧洲（EFDA 观测）vs 美国本土（火灾模型场）")
    say("=" * 78)
    say()
    say("全球图集未公开（预印本：论文接受后发布），故用两独立区域对照。")
    say("两侧时间跨度几乎重叠：EFDA 1985-2023（39 年），火灾 1984-2018（35 年）。")
    say()

    # ---- 欧洲：多尺度 ----
    say("-" * 78)
    say("欧洲（EFDA，因子 1 = 风倒/甲虫），rho_c 随聚合尺度的变化")
    say("-" * 78)
    say()
    say(f"{'国家':<12}{'尺度':>10}{'有效格':>10}{'rho_c':>10}{'Meff':>9}")
    say("-" * 52)
    eu = {}
    for c in ("czechia", "austria", "slovakia"):
        eu[c] = efda_all_scales(c)
        for km in sorted(eu[c]):
            r = eu[c][km]
            say(f"{c:<12}{km:>8.1f}km{r['M']:>10,}{r['rho_c']:>10.4f}{r['meff']:>9.1f}")
        say()

    # ---- 美国：16 km ----
    say("-" * 78)
    say("美国本土（fire_terraclimate，16 km，1984-2018）")
    say("-" * 78)
    say()
    us = {}
    for lab, reg in (("CONUS 全域", None), ("加州", "CA")):
        ann = fire_us_annual(reg)
        r = rho_c_from_rates(ann)
        if r:
            us[lab] = r
            say(f"  {lab:<12} 有效格 {r['M']:>7,}  年数 {r['nT']}  "
                f"rho_c {r['rho_c']:.4f}  Meff {r['meff']:.1f}")
    say()

    # ---- 同尺度对照 ----
    say("=" * 78)
    say("同尺度对照（16 km 左右）")
    say("=" * 78)
    say()
    say(f"{'区域':<22}{'数据性质':<14}{'尺度':>9}{'rho_c':>10}{'Meff':>9}")
    say("-" * 66)
    for c in eu:
        if 16.5 in eu[c]:
            r = eu[c][16.5]
            say(f"{'欧洲 '+c:<22}{'卫星观测':<14}{'16.5km':>9}"
                f"{r['rho_c']:>10.4f}{r['meff']:>9.1f}")
    for lab, r in us.items():
        say(f"{'美国 '+lab:<22}{'模型输出':<14}{'16km':>9}"
            f"{r['rho_c']:>10.4f}{r['meff']:>9.1f}")
    say()

    # ---- 尺度依赖性 ----
    say("-" * 78)
    say("rho_c 的尺度依赖性（欧洲三国）")
    say("-" * 78)
    say()
    for c in eu:
        ks = sorted(eu[c])
        if len(ks) >= 2:
            lo, hi = eu[c][ks[0]], eu[c][ks[-1]]
            say(f"  {c:<12} {ks[0]:.1f}km: rho_c={lo['rho_c']:.4f}  ->  "
                f"{ks[-1]:.1f}km: rho_c={hi['rho_c']:.4f}   "
                f"比 {hi['rho_c']/lo['rho_c']:.1f} 倍")
    say()
    say("  rho_c 随聚合尺度上升是预期的：聚合平均掉格点内的独立噪声，")
    say("  共同年效应的相对份额因而上升。所以引用 rho_c 必须标明尺度，")
    say("  且项目尺度应与估计尺度一致——这一点要写进文档。")
    say()

    say("=" * 78)
    say("限定")
    say("=" * 78)
    say("1. 两侧数据性质不同：EFDA 是卫星观测的离散事件，火灾场是模型输出")
    say("   的连续概率。模型的空间平滑会抬高 rho_c，故美国侧预期偏高，")
    say("   区域差异不能全部归因于地理。")
    say("2. 灾种不同：欧洲用风倒/甲虫（中欧主导），美国用火灾。中欧火灾")
    say("   像元占比 0.00%，无法用同一灾种对照。")
    say("3. 这是两点对照，不是全球估计。rho_c 的区域离散（见上表）本身")
    say("   即是「不可当普适常数」的证据，这是本对照的主要结论。")

    with open(f"{OUT}/summary_17.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_17.txt")


if __name__ == "__main__":
    main()
