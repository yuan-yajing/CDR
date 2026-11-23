"""93 — 方案 §4.4「与现行协议比较」：同一组合（美国太平洋三州林地格点）上，ACR v2.0、Verra v5.0 规定的押金 vs 框架的押金。

协议押金（逐格点，把每个 1/6° 林地格点当作一个项目）
  ACR v2.0：野火 = WHP 2023 分级面积占比（官方文件 whp2023_cls_conus.tif，每格点统计）；生物 = NIDRM 2012 pct_tbaloss 每格点均值（含枯立木减半，下限 4%；脚本 99）；
            水文 = FEMA NFHL 县级洪水区（脚本 121，118 个县中已下载的 80 个）；未下载县的面积按 0% / 5% 两端；财务默认 5.75%；社会政治按美国 WGI 0.974；
            非法采伐按 ILAT；其他自然 2%；无保护地、无多样化减免。式 9：1 − Π(1 − r_k)
  Verra v5.0：自然风险 = 野火 + 其他自然（虫害等），显著性 = 典型单次事件损失占储量比例，频率 = 平均重现期（2001–2022 记录）；
            气候放大系数按 IPCC AR6 西北美「火险天气增加、高置信度」取 1.4（v4.2 公式的上端）；
            内部、外部风险取 0（下限，需要逐项目文件）；总分下限 12
框架押金（脚本 90 的模型，SSP3-7.0，相关 φ = 0 + σ / 0.9 + σ / 1 + σ，跨机制 ρ_x = 0）
  损失两种计量：冷却单位（方案定义 6）与碳单位（逆转时损失的储量 A(T)，即协议注销的吨数）
  报童押金 Φ* = 损失的 (1 − c) 分位，c = c_b/c_u = 0.054 / 0.10 / 0.162
  比较：押金占「无逆转交付量」的比例；协议押金在模型下百年内被耗尽的概率 P(L > 押金)
组合：全部格点均匀部署；只加州；CARB 项目所在格点（Badgley 数据库有边界的 68 个项目中落在三州的）
输出：out/summary_93.txt
"""
import os
import importlib.util as ilu
import numpy as np
import rasterio
from rasterio.mask import mask as rmask
from rasterio.warp import transform_geom
from shapely.geometry import box, mapping


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m64 = _load("m64", "64_registry_protocols.py")
m65 = _load("m65", "65_protocol_inputs.py")
m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
WHP = "../protocols/inputs/whp2023/whp2023_cls_conus.tif"
CACHE = "out/wu/pacific_whp_fractions.npy"
SUMMARY = "out/summary_93.txt"
WGI_US = 0.974
CLS = m65.WHP_CLASS


def whp_fractions(c):
    if os.path.exists(CACHE):
        return np.load(CACHE)
    out = np.zeros((c["M"], 7))
    h = 1 / 12
    with rasterio.open(WHP) as s:
        for i in range(c["M"]):
            g = transform_geom("EPSG:4326", s.crs, mapping(box(c["lon"][i] - h, c["lat"][i] - h, c["lon"][i] + h, c["lat"][i] + h)))
            a, _ = rmask(s, [g], crop=True, filled=False)
            v = a[0].compressed() if np.ma.isMaskedArray(a[0]) else a[0].ravel()
            v = v[(v >= 1) & (v <= 7)]
            if v.size:
                out[i] = np.bincount(v, minlength=8)[1:8] / v.size
    np.save(CACHE, out)
    return out


def acr_cell(frac, hydro, nidrm=None):
    wf = {CLS[k + 1]: frac[k] for k in range(7)}
    bio = dict(nidrm_mean_pct=4.0) if nidrm is None or not np.isfinite(nidrm) else dict(nidrm_mean_pct=float(nidrm), dead_wood_included=True)
    p = dict(project_type="forest", in_us=True, avg_wgi=WGI_US, wildfire=dict(whp_fractions=wf),
             biotic=bio, hydrologic=dict(nfhl_fractions={"C_or_X_unshaded": 1.0 - hydro, "no_data": hydro}))
    try:
        return m64.acr_buffer(p)[0]
    except Exception:
        p["hydrologic"] = {}
        return m64.acr_buffer(p)[0]


def verra_cell(fire, other):
    """fire、other：该格点 22 年的逐年损失占树冠比例。"""
    hz = []
    for nm, x in (("fire", fire), ("pest", other)):
        ev = x[x >= 0.01]
        if ev.size == 0:
            continue
        hz.append(dict(name=nm, significance=m64.verra_significance(float(np.median(ev))),
                       likelihood=m64.verra_likelihood(len(x) / ev.size), climate=True))
    nat, _ = m64.verra_natural(hz, climate_factor=1.4) if hz else (0.0, {})
    return m64.verra_buffer(0.0, m64.verra_external(0, 0, m64.verra_political(WGI_US)), nat)


def carb_cells(c):
    import pandas as pd
    import shapely
    carb = pd.read_csv("out/wu/carb_projects_116.csv").set_index("opr_id")
    pids = [f[:-5] for f in os.listdir(m65.SHAPES) if f.endswith(".json")]
    pids = [p for p in pids if p in carb.index and carb.loc[p, "State.x"] in m88.STATES]
    cells, P = set(), m88.m59.xyz(c["lat"], c["lon"])
    for pid in pids:
        g = m65.load_geom(pid)
        inside = np.where(shapely.contains_xy(g, c["lon"], c["lat"]))[0]
        if inside.size:
            cells.update(inside.tolist())
        else:
            q = m88.m59.xyz(np.array([g.centroid.y]), np.array([g.centroid.x]))
            cells.add(int(np.argmin(((P - q) ** 2).sum(1))))
    return np.array(sorted(cells)), len(pids)


def main():
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.9, 1.0)}
    md = m90.Model("ssp370", 1.0)
    c, M = md.c, md.M
    frac = whp_fractions(c)
    nid = np.load("out/wu/pacific_nidrm2012_pct.npy") if os.path.exists("out/wu/pacific_nidrm2012_pct.npy") else np.full(M, np.nan)
    acr_lo = np.array([acr_cell(frac[i], 0.0, nid[i]) for i in range(M)])
    acr_hi = np.array([acr_cell(frac[i], 1.0, nid[i]) for i in range(M)])
    acr_lo0, acr_hi0 = acr_lo, acr_hi
    if os.path.exists("out/wu/pacific_nfhl_hydro.npz"):                    # 脚本 121：NFHL 县级文件
        zn = np.load("out/wu/pacific_nfhl_hydro.npz")
        acr_lo, acr_hi = zn["acr_lo"], zn["acr_hi"]
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    ii = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    jj = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    fire, other = np.nan_to_num(z["fire"][:, ii, jj]), np.nan_to_num(z["other"][:, ii, jj])
    ver = np.array([verra_cell(fire[:, i], other[:, i]) for i in range(M)], dtype=object)
    vfail = np.array([v == m64.FAIL for v in ver])
    vnum = np.array([np.nan if f else float(v) for v, f in zip(ver, vfail)])
    cc, npj = carb_cells(c)
    A = lambda t: 1 - np.exp(-t / m90.TAU_G)
    Afull = A(m90.H)
    ports = {"全部格点": np.ones(M, bool), "只加州": c["state"] == 0, f"CARB 项目格点（{npj} 个项目）": np.isin(np.arange(M), cc)}
    L = ["=" * 78, "93 — 与现行协议比较（§4.4）：同一组合上 ACR v2.0、Verra v5.0 押金 vs 框架押金（太平洋三州，SSP3-7.0）", "=" * 78,
         f"格点 {M}；ACR 押金中位 {np.median(acr_lo):.1f}% / {np.median(acr_hi):.1f}%（NFHL 县级文件，未下载县两端；不用 NFHL 时 {np.median(acr_lo0):.1f} / {np.median(acr_hi0):.1f}）；"
         f"Verra 押金中位 {np.nanmedian(vnum):.0f}%（内部、外部取 0 的下限），不合格格点 {int(vfail.sum())} 个",
         f"ACR 野火分项由 WHP 2023 每格点面积占比给出；生物分项由 NIDRM 2012 pct_tbaloss 每格点均值给出（含枯立木减半，下限 4%）", ""]
    for nm, phi in (("φ=0 + σ", 0.0), ("φ=0.9 + σ", 0.9), ("φ=1 + σ", 1.0)):
        Cf, Co = md.corr(phi, True, tables)
        Zf = (m88.m66_chol(Cf) @ md.Gf).T
        Zo = (m88.m66_chol(Co) @ md.Go).T
        T = np.minimum(m90.rev_time(Zf, md.Hf), m90.rev_time(Zo, md.Ho))
        hit = T < m90.H
        Lc = np.where(hit, md.dl[np.minimum(T, m90.H - 1)], 0.0)              # 冷却单位
        Lk = np.where(hit, A(np.minimum(T, m90.H - 1) + 0.5), 0.0)           # 碳单位（逆转时的储量）
        L += [f"相关 {nm}",
              f"  {'组合':26s} {'格点':>5s} │ {'ACR %':>11s} {'Verra %':>8s} │ {'期望损失 碳/冷却 %':>17s} │ "
              f"{'框架押金 %（碳）c=.054/.10/.162':>30s} │ {'ACR 被耗尽概率':>13s} {'Verra 被耗尽':>11s}"]
        for pn, mk in ports.items():
            u = mk.astype(float)
            fk, fc = u.sum() * Afull, u.sum() * md.binf
            lk, lc = Lk @ u, Lc @ u
            a_lo, a_hi = (acr_lo * u).sum() / u.sum(), (acr_hi * u).sum() / u.sum()
            vv = np.nansum(vnum * u) / np.sum(u * np.isfinite(vnum))
            fb = [np.quantile(lk, 1 - x) / fk * 100 for x in m90.C_LIST]
            L.append(f"  {pn:26s} {int(mk.sum()):5d} │ {a_lo:5.1f}–{a_hi:4.1f} {vv:8.1f} │ {lk.mean() / fk * 100:8.1f} / {lc.mean() / fc * 100:5.1f} │ "
                     + " / ".join(f"{x:5.1f}" for x in fb) + f"{'':10s} │ {np.mean(lk > a_hi / 100 * fk):13.0%} {np.mean(lk > vv / 100 * fk):11.0%}")
        print("\n".join(L[-4:]), flush=True)
        L.append("")
    L += ["读法",
          "  · 协议押金是发证吨数的固定比例，按项目危险分级加总，不看项目之间的相关；框架押金是总损失分布的分位数",
          "  · 「被耗尽概率」= 模型下百年内注销吨数超过协议押金的概率；押金不足的部分由谁承担，协议没有规定",
          "  · 碳单位与协议同口径（注销的吨数）；冷却单位是方案的口径，早逆转比晚逆转权重大",
          "  · Verra 的内部、外部风险取 0，所以是下限；ACR 的生物风险用 NIDRM 2012，水文给出两端"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
