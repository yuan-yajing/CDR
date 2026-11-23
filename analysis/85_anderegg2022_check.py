"""85 — Anderegg et al. 2022（Science 377:1099）的 figshare 数据：能否作为森林危险率气候响应的来源。

数据（../anderegg2022，作者 R 代码 CodeForReview_*.R 说明了各图层）
  LSdist_final    Landsat 扰动（GFC 2002–2014，扣土地利用）随机森林，SSP2-4.5 本世纪末扰动比例的变化（%）
                  —— 与我们复现 Wu 的随机森林同一类「空间换时间」方法
  S20dist_final   Seidl et al. 2020 的过程模型（103 个温带/北方景观，SSP2-4.5 本世纪末）扰动变化（%），克里金插值
  CMIP_nmod_final 22 个 CMIP6 ESM 中预估植被碳损失的模式数（SSP5-8.5）
  CMIP_dtf_final  ESM 的树冠比例变化
  D21 / E21       气候生态区转变比例（%），M21 物种多样性效应
  1° 网格，林地掩膜 forestmask10perc
本脚本：读出各图层，按大区汇总；比较 LSdist 与 S20（统计 vs 过程）；看 LSdist 与我们 55 的 RF 结论是否一致
"""
import os
import importlib.util as ilu
import numpy as np

D = "../anderegg2022"
SUMMARY = "out/summary_85.txt"


def read_grd(name):
    """raster 包的 .grd/.gri（ENVI 风格，FLT4S，波段顺序 BSQ）。返回 (波段, 180, 360)，北 → 南。"""
    meta = {}
    for line in open(f"{D}/{name}.grd", encoding="latin-1"):
        if "=" in line:
            k, v = line.strip().split("=", 1)
            meta[k.strip().lower()] = v.strip()
    nr, nc, nb = int(meta["nrows"]), int(meta["ncols"]), int(meta.get("nbands", 1))
    dt = {"FLT4S": "<f4", "FLT8S": "<f8", "INT4S": "<i4", "INT2S": "<i2"}[meta["datatype"]]
    a = np.fromfile(f"{D}/{name}.gri", dtype=dt).reshape(nb, nr, nc).astype("float64")
    nod = meta.get("nodatavalue")
    if nod is not None:
        a[a == float(nod)] = np.nan
    a[a < -3e38] = np.nan
    return a


def main():
    s = ilu.spec_from_file_location("m59", "59_global_correlation.py")
    m59 = ilu.module_from_spec(s)
    s.loader.exec_module(m59)
    lat = 89.5 - np.arange(180)
    lon = -179.5 + np.arange(360)
    la2, lo2 = np.repeat(lat[:, None], 360, 1), np.repeat(lon[None, :], 180, 0)
    w = np.cos(np.deg2rad(la2))
    fm = np.isfinite(read_grd("forestmask10perc")[0])
    L = ["=" * 78, "85 — Anderegg et al. 2022 数据：作为森林危险率气候响应来源的检查", "=" * 78,
         f"林地格点（1°，树冠 ≥ 10%）{int(fm.sum())} 个", ""]
    lyr = {k: read_grd(k)[0] for k in ("LSdist_final", "S20dist_final", "CMIP_nmod_final", "CMIP_dtf_final", "D21_final", "E21_final")}
    L.append("一　各图层有值的林地格点数与取值范围")
    for k, a in lyr.items():
        v = a[fm & np.isfinite(a)]
        L.append(f"  {k:18s} 格点 {v.size:6d}  中位 {np.median(v):+8.1f}  5–95% [{np.quantile(v, .05):+.1f}, {np.quantile(v, .95):+.1f}]")
    L += ["", "二　扰动变化（SSP2-4.5 本世纪末，%）按大区：LS = Landsat 随机森林；S20 = Seidl 2020 过程模型插值（只有温带/北方）",
          f"  {'大区':8s} {'LS 格点':>7s} {'LS 中位':>8s} {'LS<0 占比':>9s} │ {'S20 格点':>8s} {'S20 中位':>8s} {'S20<0 占比':>10s} │ {'两者同号':>8s} {'相关':>6s}"]
    LS, S20 = lyr["LSdist_final"], lyr["S20dist_final"]
    for nm, f in {"全球": lambda lo, la: np.ones_like(la, bool), **m59.CONTINENTS}.items():
        mk = f(lo2, la2) & fm
        a, b = LS[mk & np.isfinite(LS)], S20[mk & np.isfinite(S20)]
        both = mk & np.isfinite(LS) & np.isfinite(S20)
        x, y = LS[both], S20[both]
        same = f"{np.mean(np.sign(x) == np.sign(y)):8.0%}" if x.size > 20 else f"{'—':>8s}"
        cc = f"{np.corrcoef(x, y)[0, 1]:+6.2f}" if x.size > 20 else f"{'—':>6s}"
        L.append(f"  {nm:8s} {a.size:7d} {np.median(a) if a.size else np.nan:+8.1f} {np.mean(a < 0) if a.size else np.nan:9.0%} │"
                 f" {b.size:8d} {np.median(b) if b.size else np.nan:+8.1f} {np.mean(b < 0) if b.size else np.nan:10.0%} │ {same} {cc}")
    nm = read_grd("NmodsClosses_585_allmods")
    L += ["", f"三　CMIP6 ESM：{nm.shape[0]} 个图层（各模式是否预估植被碳损失，−1 = 损失）；",
          f"  林地格点上预估损失的模式比例中位 {np.nanmedian((-nm[:, fm]).mean(0)):.2f}；"
          f"CMIP_nmod_final 中位 {np.nanmedian(lyr['CMIP_nmod_final'][fm]):.0f} / 最大 {np.nanmax(lyr['CMIP_nmod_final'][fm]):.0f}", "",
          "读法",
          "  · LS 是 GFC 扰动对气候的空间回归外推（与我们复现 Wu 的随机森林同类），不是可靠的气候响应",
          "  · S20 来自过程模型，但只有 103 个温带/北方景观点的插值，热带无值，且只有 SSP2-4.5",
          "  · ESM 图层是植被碳的变化，混合了 CO₂ 施肥与生长，不是扰动危险率；D21/E21/M21 是生态区转变，不是危险率",
          "  · 因此这份数据给不出各灾种的危险率倍增因子，只能作为方向性对照"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
