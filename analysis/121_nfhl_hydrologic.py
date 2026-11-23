"""121 — ACR Risk Tool v2.0 §3.6 水文风险：用 FEMA NFHL 县级文件（S_FLD_HAZ_AR）替换「未覆盖面积按 0% 或 5%」的两端。

数据：../protocols/inputs/nfhl_county/<GEOID>C_<日期>.zip（2026-11-17 下载，脚本 75 清单 118 个县中的 80 个）
      县界：cb_2023_us_county_500k（判断项目 / 格点的哪部分落在已下载的县）
ACR 表 8：A、V 区 5%；带阴影 X 区（0.2% 年概率、堤防后、1% 浅水）1%；最低风险 X 区 0%；无 NFHL 数据 5%
  分类同脚本 65 的 flood_class；D 区与已下载县内没有任何洪水区多边形的面积 = 无数据（5%）；
  FLD_ZONE = AREA NOT INCLUDED 的多边形不算（属于相邻辖区），落在其下的面积也按无数据
清单（脚本 75，118 个县）里其余 38 个县没有 NFHL 数据（2026-11-17 在 MSC 确认）：整县按无数据（5%）
清单以外的县（只与试点格点相交）的面积：下界 0%（最低风险 X）、上界 5%（无数据）；中间值 = 同州已覆盖面积的平均水文风险
栅格：0.0005°（同 65），项目边界与太平洋三州 1/6° 试点格点（±1/12°）
输出：out/wu/nfhl_hydro_projects.csv，out/wu/pacific_nfhl_hydro.npz，out/summary_121.txt
"""
import os
import re
import time
import importlib.util as ilu
import numpy as np
import pandas as pd
import pyogrio
import shapely
from shapely.strtree import STRtree
from rasterio.features import rasterize
from rasterio.transform import from_origin


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m65 = _load("m65", "65_protocol_inputs.py")
m64 = _load("m64", "64_registry_protocols.py")
NFHL_DIR = "../protocols/inputs/nfhl_county"
CNTY = "../protocols/inputs/census/cb_2023_us_county_500k.shp"
RES = m65.RES_FLOOD
RANK = {"C_or_X_unshaded": 1, "B_or_X_shaded": 2, "no_data": 3, "A_or_V": 4}
RATE = {0: 5.0, 1: 0.0, 2: 1.0, 3: 5.0, 4: 5.0}            # 0 = 已下载县内无多边形（无数据）
LIST = "../protocols/inputs/nfhl_county_list.csv"
OUT_P, OUT_C, SUMMARY = "out/wu/nfhl_hydro_projects.csv", "out/wu/pacific_nfhl_hydro.npz", "out/summary_121.txt"
T0 = time.time()


def log(s):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {s}", flush=True)


class Target:
    def __init__(self, geom, state):
        self.geom, self.state = geom, state
        self.west, self.north, self.w, self.h = m65.grid_for(geom, RES)
        self.tr = from_origin(self.west, self.north, RES, RES)
        self.code = self.dl = None

    def ensure(self):
        if self.code is None:
            self.code = np.zeros((self.h, self.w), "uint8")
            self.dl = np.zeros((self.h, self.w), bool)

    def result(self):
        m = m65.mask_of(self.geom, self.west, self.north, self.w, self.h, RES)
        n = m.sum()
        if self.code is None:
            return dict(p_dl=0.0, A_or_V=0.0, B_or_X_shaded=0.0, C_or_X_unshaded=0.0, no_data=0.0, rate_dl=np.nan)
        d = self.dl & m
        c = self.code[d]
        f = {k: (c == v).sum() / n for k, v in RANK.items()}
        f["no_data"] += (c == 0).sum() / n
        p = d.sum() / n
        rate = sum(RATE[v] * (c == v).sum() for v in RATE) / max(d.sum(), 1)
        return dict(p_dl=p, **f, rate_dl=rate if d.any() else np.nan)


def process(targets):
    meta, _, wkb, fields = pyogrio.raw.read(CNTY, columns=["GEOID", "STUSPS"])
    gid = np.array(fields[0])
    cg = shapely.from_wkb(wkb)
    files = {m.group(1): os.path.join(NFHL_DIR, f) for f in sorted(os.listdir(NFHL_DIR)) if (m := re.fullmatch(r"(\d{5})C_\d{8}\.zip", f))}
    ttree = STRtree([t.geom for t in targets])
    used = 0
    for n_c, (geoid, path) in enumerate(files.items(), 1):
        k = np.flatnonzero(gid == geoid)
        if not len(k):
            log(f"县界里没有 {geoid}")
            continue
        cgeom = cg[k[0]]
        idx = ttree.query(cgeom, predicate="intersects")
        if not len(idx):
            continue
        used += 1
        _, _, fw, ff = pyogrio.raw.read(f"/vsizip/{os.path.abspath(path)}/S_FLD_HAZ_AR.shp", columns=["FLD_ZONE", "ZONE_SUBTY"])
        fg = shapely.from_wkb(fw)
        codes = np.array([0 if (z or "").strip().upper() == "AREA NOT INCLUDED" else RANK[m65.flood_class(z, s)]
                          for z, s in zip(ff[0], ff[1])], "uint8")
        ok = (codes > 0) & ~shapely.is_missing(fg) & ~shapely.is_empty(fg)
        fg, codes = fg[ok], codes[ok]
        ftree = STRtree(fg)
        for ti in idx:
            t = targets[ti]
            t.ensure()
            t.dl |= rasterize([(cgeom, 1)], out_shape=(t.h, t.w), transform=t.tr, fill=0, dtype="uint8").astype(bool)
            j = ftree.query(shapely.box(t.west, t.north - t.h * RES, t.west + t.w * RES, t.north), predicate="intersects")
            if len(j):
                j = j[np.argsort(codes[j], kind="stable")]               # 高等级后画，覆盖低等级
                lay = rasterize(list(zip(fg[j], codes[j].tolist())), out_shape=(t.h, t.w), transform=t.tr, fill=0, dtype="uint8")
                np.maximum(t.code, lay, out=t.code)
        if n_c % 10 == 0:
            log(f"{n_c}/{len(files)} 个县文件")
    lst = pd.read_csv(LIST, dtype={"geoid": str})
    nonfhl = sorted(set(lst.geoid.str.zfill(5)) - set(files))
    for geoid in nonfhl:                                         # 没有 NFHL 的县：整县已知为「无数据」，洪水区编码保持 0
        k = np.flatnonzero(gid == geoid)
        if not len(k):
            continue
        for ti in ttree.query(cg[k[0]], predicate="intersects"):
            t = targets[ti]
            t.ensure()
            t.dl |= rasterize([(cg[k[0]], 1)], out_shape=(t.h, t.w), transform=t.tr, fill=0, dtype="uint8").astype(bool)
    log(f"没有 NFHL 的县 {len(nonfhl)} 个，按无数据（5%）")
    return used, len(files)


def bounds_and_mid(r, state_rate, prior=(0.0, 0.0, 0.0)):
    """ACR 水文输入的三组面积占比。未下载部分 u：已知的 A/V、阴影 X、D 占比 prior（项目取 65 的 Reduced set，格点为 0）照计，
    其余 rem：下界 = 最低风险 X，上界 = 无数据，中间 = 按同州已覆盖面积的平均风险折成无数据的份额。"""
    av, xs, dd = prior
    u = 1 - r["p_dl"]
    rem = max(1 - av - xs - dd, 0.0)
    s = state_rate / 5.0 if np.isfinite(state_rate) else 0.5
    out = []
    for share_nodata in (0.0, 1.0, s):
        d = {k: float(r[k]) for k in RANK}
        d["A_or_V"] += u * av
        d["B_or_X_shaded"] += u * xs
        d["no_data"] += u * (dd + rem * share_nodata)
        d["C_or_X_unshaded"] += u * rem * (1 - share_nodata)
        out.append(d)
    return out


def hydro(fr):
    return m64.acr_hydrologic("forest", True, nfhl_fractions=fr)


def states_of(geoms):
    meta, _, wkb, fields = pyogrio.raw.read(CNTY, columns=["STUSPS"])
    cg = shapely.from_wkb(wkb)
    tree = STRtree(cg)
    out = []
    for g in geoms:
        k = tree.query(g.representative_point(), predicate="intersects")
        out.append(fields[0][k[0]] if len(k) else "")
    return out


def main():
    off = pd.read_csv("../protocols/inputs/acr_inputs_official.csv").set_index("opr_id")
    old = pd.read_csv(m65.OUT).set_index("opr_id")
    bio = pd.read_csv("../protocols/inputs/acr_biotic_nidrm2012.csv").set_index("opr_id")
    m99 = _load("m99", "99_acr_biotic_nidrm2012.py")
    m88 = _load("m88", "88_real_portfolio_west.py")
    m93 = _load("m93", "93_protocol_vs_framework.py")
    pids = list(off.index)
    pg = [m65.load_geom(p) for p in pids]
    pst = states_of(pg)
    c = m88.cells()
    h = 1 / 12
    cgeo = [shapely.box(c["lon"][i] - h, c["lat"][i] - h, c["lon"][i] + h, c["lat"][i] + h) for i in range(c["M"])]
    cst = [("CA", "OR", "WA")[k] for k in c["state"]]
    T = [Target(g, s) for g, s in zip(pg + cgeo, pst + cst)]
    used, nf = process(T)
    log(f"用到的县文件 {used} / {nf}")
    R = []
    for t in T:
        r = t.result()
        r["n"] = int(m65.mask_of(t.geom, t.west, t.north, t.w, t.h, RES).sum())
        r["state"] = t.state
        R.append(r)
        t.code = t.dl = None
    df = pd.DataFrame(R)
    cov = df[df.p_dl > 0]
    srate = {s: float(np.average(g.rate_dl, weights=g.p_dl * g.n)) for s, g in cov.groupby("state")}
    P, C = df.iloc[:len(pids)].copy(), df.iloc[len(pids):].copy()
    P.index = pids
    # 项目：未下载部分沿用 65 的 Reduced set 占比（A/V、阴影 X、D），其余按两端 / 同州平均
    rows = []
    for pid in pids:
        r = P.loc[pid]
        prior = tuple(float(old.loc[pid, f"nfhl_{k}"]) for k in ("A_or_V", "B_or_X_shaded", "no_data"))
        lo, hi, mid = bounds_and_mid(r, srate.get(r.state, np.nan), prior)
        wf = {cc: float(off.loc[pid, f"whp_{cc}"]) for cc in m65.WHP_CLASS.values()}
        b = float(bio.loc[pid, "pct_tbaloss_mean"]) if np.isfinite(bio.loc[pid, "pct_tbaloss_mean"]) else 0.0
        tot = {nm: m99.acr_total(wf, b, d)[0] for nm, d in (("lo", lo), ("hi", hi), ("mid", mid))}
        rows.append(dict(opr_id=pid, state=r.state, region=off.loc[pid, "region"], p_dl=r.p_dl, rate_dl=r.rate_dl,
                         hydro_lo=hydro(lo), hydro_hi=hydro(hi), hydro_mid=hydro(mid),
                         acr_lo=tot["lo"], acr_hi=tot["hi"], acr_mid=tot["mid"],
                         acr_lo_old=bio.loc[pid, "acr_lo"], acr_hi_old=bio.loc[pid, "acr_hi"],
                         **{f"f_{k}": r[k] for k in RANK}))
    PP = pd.DataFrame(rows)
    PP.to_csv(OUT_P, index=False)
    # 试点格点：ACR 押金（WHP、NIDRM 同脚本 93）在新的水文上下界与中间值下
    frac = m93.whp_fractions(c)
    nid = np.load("out/wu/pacific_nidrm2012_pct.npy")
    hc = {nm: [] for nm in ("lo", "hi", "mid")}
    for i in range(c["M"]):
        r = C.iloc[i]
        for nm, d in zip(("lo", "hi", "mid"), bounds_and_mid(r, srate.get(r.state, np.nan))):
            hc[nm].append(hydro(d))
    hc = {k: np.array(v) for k, v in hc.items()}
    acr = {k: np.array([m93.acr_cell(frac[i], hc[k][i] / 5.0, nid[i]) for i in range(c["M"])]) for k in hc}
    acr_old = {k: np.array([m93.acr_cell(frac[i], v, nid[i]) for i in range(c["M"])]) for k, v in (("lo", 0.0), ("hi", 1.0))}
    cc = np.zeros(c["M"], bool)
    cc[m93.carb_cells(c)[0]] = True
    np.savez(OUT_C, p_dl=C.p_dl.values, rate_dl=C.rate_dl.values, hydro_lo=hc["lo"], hydro_hi=hc["hi"], hydro_mid=hc["mid"],
             acr_lo=acr["lo"], acr_hi=acr["hi"], acr_mid=acr["mid"], state_rate=np.array([srate.get(s, np.nan) for s in ("CA", "OR", "WA")]))
    q = lambda x: f"中位 {np.nanmedian(x):.1f}，均值 {np.nanmean(x):.1f}"
    L = ["=" * 78, "121 — ACR v2.0 水文风险：FEMA NFHL 县级洪水区（S_FLD_HAZ_AR）", "=" * 78,
         f"县文件 {nf} 个，与项目或格点相交的 {used} 个；栅格 {RES}°", "",
         "  已覆盖面积的平均水文风险（%）：" + "，".join(f"{s} {v:.2f}" for s, v in sorted(srate.items())), "",
         f"一、{len(PP)} 个登记项目（有边界）",
         f"  已定水文风险的面积占比（有 NFHL 文件或确认没有 NFHL 的县）：中位 {PP.p_dl.median():.3f}；全部确定的 {int((PP.p_dl > 0.999).sum())} 个，完全未定的 {int((PP.p_dl < 0.001).sum())} 个",
         "  已覆盖部分的分类构成（各项目已覆盖面积占比之和 / 覆盖占比之和）：" + "，".join(
             f"{k} {PP[f'f_{k}'].sum() / max(PP.p_dl.sum(), 1e-12):.3f}" for k in ("A_or_V", "B_or_X_shaded", "C_or_X_unshaded", "no_data")),
         f"  水文风险（%）：下界 {q(PP.hydro_lo)}；上界 {q(PP.hydro_hi)}；中间 {q(PP.hydro_mid)}（原来 0 / 5 两端）",
         f"  ACR 押金（%）：新 {q(PP.acr_lo)} – {q(PP.acr_hi)}，中间 {q(PP.acr_mid)}",
         f"               原 {q(PP.acr_lo_old)} – {q(PP.acr_hi_old)}",
         f"  上下界之差：新 中位 {np.median(PP.acr_hi - PP.acr_lo):.2f} 个百分点，原 {np.median(PP.acr_hi_old - PP.acr_lo_old):.2f}", "",
         f"二、太平洋三州 {c['M']} 个 1/6° 试点格点（每格点当作一个项目，同脚本 93）",
         f"  已定水文风险的面积占比：均值 {C.p_dl.mean():.2f}；有覆盖的格点 {int((C.p_dl > 0).sum())}，全部确定 {int((C.p_dl > 0.999).sum())}"]
    for nm, mk in (("全部格点", np.ones(c["M"], bool)), ("加州", c["state"] == 0), ("登记项目所在格点", cc)):
        L.append(f"  {nm:10s}（{int(mk.sum())}）：ACR 均值 新 {acr['lo'][mk].mean():.1f} – {acr['hi'][mk].mean():.1f}，中间 {acr['mid'][mk].mean():.1f}；"
                 f"原 {acr_old['lo'][mk].mean():.1f} – {acr_old['hi'][mk].mean():.1f}；水文风险均值 {hc['lo'][mk].mean():.2f} – {hc['hi'][mk].mean():.2f}")
    L += ["", "读法",
          "  · 已下载县内没有任何洪水区多边形的面积按 ACR「无 NFHL 数据」计 5%；这在山区林地很常见（未制图）",
          "  · 清单里没有 NFHL 的 38 个县整县按无数据（5%）；清单以外的县（只有试点格点涉及）仍取两端；项目在未定部分沿用 65 的 Reduced set",
          "  · 中间值把未知面积按同州已覆盖面积的平均风险计，只作参考"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
