"""116 — 多区域组合（方案 §4.3 的跨大陆情形，B）：北美、欧洲、北亚、南美、大洋洲各随机抽 1000 个 1/6° 林地格点，六种措施。

危险率：GFC × GFW 2001–2022 的野火 / 其他自然扰动拆分（脚本 113，聚合到 1/6°），逐格点年均损失率向「大区 × 生物群区」均值收缩
        （5 个伪年，同试点的收缩口径）；野火另加下限 FLOOR × 大区 × 生物群区均值（美国以外没有 LANDFIRE；
        试点三州的 LANDFIRE 下限 / 州均值的中位数为 0.31–0.77，输出里重算），FLOOR = 0.5（主）
气候倍增因子：火 ISIMIP3b（脚本 86），其他 CMIP6 土壤水干旱频率（脚本 87），SSP3-7.0；缺测按大区中位数填补
相关（按机制分开，跨机制 ρ_x = 0）：
  区内：ρ_H = ρ_σ,r + (1 − ρ_σ,r)·g(ρ_a,r(d); φ)，ρ_a,r 用该大区的两尺度拟合（脚本 67），σ_r 用脚本 115a 的模型间标准差
  跨区：年度潜在相关取 0（脚本 115b，平均 +0.02），只剩共同倍增因子：ξ_r 与 ξ_s 相关 κ_rs（脚本 115a），
        等价潜在相关由二元 Gauss–Hermite 积分得到（m83.common_factor 的推广）
敏感性：κ = 0 / 1，σ = 0，跨区年度相关取 115b 的点估计，φ = 0 / 1，下限 0 / 1
问题：同脚本 112（成本 IPCC 中点、幂函数 γ = 1.6、中性目标 0.25 × 全部造林 b∞、CVaR ≤ 1.2 × 只造林最小值），列生成求解；
      所有大区单位成本相同（地区成本差异不在这里）
输出：out/summary_116.txt，out/wu/multi_region.npz
"""
import csv
import os
import time
import importlib.util as ilu
import numpy as np
import xarray as xr
from scipy.cluster.vq import kmeans2
from scipy.interpolate import RegularGridInterpolator


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m112 = _load("m112", "112_six_measures.py")
m90, m88 = m112.m90, m112.m88
m83, m59 = m88.m83, m88.m59
REG = ("北美", "欧洲", "北亚", "南美", "大洋洲")
NR = len(REG)
N_PER, FLOOR, SCEN, SHRINK = int(os.environ.get("N116", 1000)), 0.5, "ssp370", 5
CAPF = 0.10           # CVaR 上限 = 中性目标的 10%（各问题同一绝对容忍度，合并与单独可比）；试点规则 1.2 × 最小值随组合内生
PG, RA = m88.PG, m88.RA
SUMMARY, OUT = "out/summary_116.txt", "out/wu/multi_region.npz"
SIG = dict(np.load("out/wu/crossregion_sigma.npz"))
CROSS = np.load("out/wu/crossregion_annual.npz")["latent"]
rng = np.random.default_rng(116)
T0 = time.time()


def log(s):
    print(f"[{(time.time() - T0) / 60:5.1f} min] {s}", flush=True)


def annual_fits():
    rows = {r["continent"]: r for r in csv.DictReader(open("out/wu/latent_two_scale.csv", encoding="utf-8-sig"))}
    return {r: {k: float(rows[r][k]) for k in ("a1", "l1", "a2", "l2")} for r in REG}


ANN = annual_fits()


def two_scale(d, f):
    return f["a1"] * np.exp(-d / f["l1"]) + f["a2"] * np.exp(-d / f["l2"])


def blk2(a):
    """1/12° → 1/6°（2 × 2 块平均，同 m59.load(2)）。"""
    ny, nx = a.shape[-2] // 2 * 2, a.shape[-1] // 2 * 2
    return np.nanmean(a[..., :ny, :nx].reshape(a.shape[:-2] + (ny // 2, 2, nx // 2, 2)), axis=(-3, -1))


def cells(floor=FLOOR):
    """各大区随机抽 N_PER 个林地格点；返回坐标、大区、生物群区与两个机制的年均损失率（收缩、下限后）。"""
    rate, lat, lon, bio, forest, area = m59.load(2)
    del rate
    g = xr.open_dataset(m59.SRC)
    d = xr.open_dataset("out/wu/gfc_fire_other_global.nc")
    assert np.allclose(d.lat.values, g.lat.values) and np.allclose(d.lon.values, g.lon.values)
    tc = blk2(g.tc2000_mean.values.astype("float64") / 100.0)
    den = np.where(forest, tc, 1.0)
    T = d.sizes["year"]
    R = {}
    for key in ("fire", "other"):
        a = np.empty((T,) + forest.shape, "float32")
        for t in range(T):
            with np.errstate(invalid="ignore"):
                a[t] = np.where(forest, blk2(d[f"loss_{key}"].isel(year=t).values.astype("float64")) / den, np.nan)
        R[key] = a
    la2, lo2 = np.meshgrid(lat, lon, indexing="ij")
    ok = forest & np.isfinite(R["fire"]).all(0) & np.isfinite(R["other"]).all(0)
    out = {k: [] for k in ("lat", "lon", "reg", "bio", "r_fire", "r_other", "raw_fire", "raw_other", "bm_fire", "sh_fire", "floor_bind")}
    npool = []
    for k, r in enumerate(REG):
        mk = m59.CONTINENTS[r](lo2, la2) & ok
        npool.append(int(mk.sum()))
        B = bio[mk]
        rm = {key: R[key][:, mk].mean(0).astype("float64") for key in R}
        s = np.sort(rng.choice(mk.sum(), N_PER, replace=False))
        out["lat"].append(la2[mk][s]), out["lon"].append(lo2[mk][s]), out["reg"].append(np.full(N_PER, k)), out["bio"].append(B[s])
        for key in R:
            bm = {b: (rm[key][B == b].mean() if (B == b).sum() >= 30 else rm[key].mean()) for b in np.unique(B)}
            bms = np.array([bm[b] for b in B[s]])
            sh = (T * rm[key][s] + SHRINK * bms) / (T + SHRINK)
            if key == "fire":
                out["sh_fire"].append(sh)
                out["floor_bind"].append(floor * bms > sh)
                sh = np.maximum(sh, floor * bms)
                out["bm_fire"].append(bms)
            out[f"r_{key}"].append(sh)
            out[f"raw_{key}"].append(rm[key][s])
    c = {k: np.concatenate(v) for k, v in out.items()}
    c.update(M=len(c["lat"]), state=c["reg"], npool=np.array(npool), T=T)
    return c


def multipliers(c, kind, scen):
    """逐格点（近期、远期）倍增因子中位数，同 m88.multipliers，缺测按大区中位数填补。"""
    if kind == "fire":
        z = np.load("out/wu/isimip_fire_multiplier.npz")
        i = np.clip(np.rint((89.75 - c["lat"]) / 0.5).astype(int), 0, 359)
        j = np.clip(np.rint((c["lon"] + 179.75) / 0.5).astype(int), 0, 719)
    else:
        z = np.load("out/wu/drought_disturbance_multiplier.npz")
        i = np.clip(np.rint((c["lat"] + 89.5) / 1.0).astype(int), 0, 179)
        j = np.clip(np.rint((c["lon"] + 179.5) / 1.0).astype(int), 0, 359)
    out = []
    for per in ("near", "far"):
        v = z[f"{scen}_{per}_median"][i, j].astype("float64")
        for k in range(NR):
            mk = c["reg"] == k
            v[mk & ~np.isfinite(v)] = np.nanmedian(v[mk]) if np.isfinite(v[mk]).any() else 1.0
        out.append(v)
    return out


def mult_other(c, scen):
    if scen == "ssp126":
        return multipliers(c, "drought", "ssp126")
    a, b = multipliers(c, "drought", "ssp245"), multipliers(c, "drought", "ssp585")
    return [np.sqrt(x * y) for x, y in zip(a, b)]


class MultiModel:
    def __init__(self, c, scen=SCEN, floor=None, equal_risk=False):
        self.c, self.M = c, c["M"]
        rf = c["r_fire"] if floor is None else np.maximum(c["sh_fire"], floor * c["bm_fire"])
        ro = c["r_other"].copy()
        self.idx = [np.flatnonzero(c["reg"] == k) for k in range(NR)]
        if equal_risk:                       # 各大区危险率整体缩放到五区合并的平均值（期望损失相近），只留离散程度与相关
            rf, tgt = rf.copy(), np.mean(rf + ro)
            for i in self.idx:
                f = tgt / np.mean(rf[i] + ro[i])
                rf[i] *= f
                ro[i] *= f
        self.binf, self.dl = m90.forest_cooling()
        fn, ff = multipliers(c, "fire", scen)
        on, of = mult_other(c, scen)
        self.Hf, self.pf, _ = m90.path(rf, fn, ff)
        self.Ho, self.po, md = m90.path(ro, on, of)
        self.p = 1 - (1 - self.pf) * (1 - self.po)
        self.bs = m90.soil_cooling(md, 1.0)
        self.mult = dict(fire=ff, other=of)
        g = np.random.default_rng(1160)
        self.Gf = g.standard_normal((self.M, m90.K))
        self.Go = g.standard_normal((self.M, m90.K))


_RC = {}


def rc_interp(s1, s2, kap):
    """共同倍增因子的等价潜在相关（PG × PG）：m_r = exp(σ_r ξ_r − σ_r²/2)，corr(ξ_r, ξ_s) = κ。
    区内（κ = 1、σ 相同）时等于 m83.common_factor。"""
    key = (round(float(s1), 5), round(float(s2), 5), round(float(kap), 5))
    if key not in _RC:
        T = np.zeros((len(PG), len(PG)))
        if s1 > 0 and s2 > 0 and kap != 0:
            x, w = m83.GH
            w = w / w.sum()
            W = w[:, None] * w[None, :]
            m1 = np.exp(s1 * x[:, None] - s1 * s1 / 2) * np.ones((1, len(x)))
            m2 = np.exp(s2 * (kap * x[:, None] + np.sqrt(max(1 - kap * kap, 0.0)) * x[None, :]) - s2 * s2 / 2)
            for a, pa in enumerate(PG):
                A = 1 - (1 - pa) ** m1
                for b, pb in enumerate(PG):
                    Bm = 1 - (1 - pb) ** m2
                    T[a, b] = m83.latent_from_joint((W * A * Bm).sum(), (W * A).sum(), (W * Bm).sum())
        _RC[key] = RegularGridInterpolator((PG, PG), T)
    return _RC[key]


def g_annual(ra, pp, Tb):
    """g(ρ_a; φ)，同 m88.horizon_corr。"""
    j = np.clip(np.searchsorted(PG, pp) - 1, 0, len(PG) - 2)
    w = (pp - PG[j]) / (PG[j + 1] - PG[j])
    g0 = np.empty_like(ra)
    for jj in range(len(PG) - 1):
        mk = j == jj
        if mk.any():
            a = np.interp(ra[mk], RA, Tb[:, jj])
            b = np.interp(ra[mk], RA, Tb[:, jj + 1])
            g0[mk] = (1 - w[mk]) * a + w[mk] * b
    return g0


def corr(md, mech, phi, tables, kappa="est", sig_on=True, cross_annual=False):
    """百年尺度潜在相关矩阵（M × M），按大区分块组装。kappa = "est"（115a）、0 或 1。"""
    p = md.pf if mech == "fire" else np.clip(md.po, 0.03, None)
    p = np.clip(p, PG[0], PG[-1])
    sig = SIG[f"{mech}_sigma"] if sig_on else np.zeros(NR)
    Kp = SIG[f"{mech}_kappa"] if kappa == "est" else np.where(np.eye(NR, dtype=bool), 1.0, float(kappa))
    C = np.empty((md.M, md.M))
    for a, ia in enumerate(md.idx):
        for b in range(a, NR):
            ib = md.idx[b]
            pi, pj = p[ia], p[ib]
            if a == b:
                ra = two_scale(m88.gc_dist(md.c["lat"][ia], md.c["lon"][ia]), ANN[REG[a]])
            else:
                ra = np.full((len(ia), len(ib)), max(CROSS[a, b], 0.0) if cross_annual else 0.0)
            g0 = g_annual(ra, (pi[:, None] + pj[None, :]) / 2, tables[phi])
            f = rc_interp(sig[a], sig[b], 1.0 if a == b else Kp[a, b])
            RC = f(np.stack(np.meshgrid(pi, pj, indexing="ij"), -1).reshape(-1, 2)).reshape(len(pi), len(pj))
            Bk = RC + (1 - RC) * g0
            C[np.ix_(ia, ib)] = Bk
            C[np.ix_(ib, ia)] = Bk.T
    np.fill_diagonal(C, 1.0)
    return C


def losses(md, phi, tables, **kw):
    Cf = corr(md, "fire", phi, tables, **kw)
    Co = corr(md, "other", phi, tables, **kw)
    L = m90.losses(Cf, Co, 0.0, md.Hf, md.Ho, md.Gf, md.Go, md.dl)
    return L, Cf


def uniform(md, L, Cf, idx):
    """在 idx 的格点上各造林一单位：E[L]/全额、CV、α 比、押金 Φ*（c = 0.10）、M_eff。"""
    n = len(idx)
    mt = m90.metrics(L[:, idx], np.ones(n), np.zeros(n), md.binf, md.bs[idx], md.p[idx], Cf[np.ix_(idx, idx)])
    La = L[:, idx].sum(1)
    mt.update(EL_abs=La.mean(), q90=np.quantile(La, 0.90))
    return mt


class Sub:
    """m112.solve 需要的属性（格点子集）。"""
    def __init__(self, md, idx):
        self.M, self.binf, self.bs = len(idx), md.binf, md.bs[idx]
        self.c = dict(state=md.c["reg"][idx], lat=md.c["lat"][idx], lon=md.c["lon"][idx])


def labels_for(md, idx, per):
    lab = np.empty(len(idx), int)
    reg = md.c["reg"][idx]
    for n, k in enumerate(np.unique(reg)):
        s = reg == k
        la, lo = md.c["lat"][idx][s], md.c["lon"][idx][s]
        _, l = kmeans2(np.c_[la, lo * np.cos(np.deg2rad(la))], per, minit="++", seed=96)
        lab[s] = l + n * per
    return lab


def optimum(md, L, idx, extra, per, **kw):
    kw.setdefault("cap_frac", CAPF)
    if kw["cap_frac"] == "pilot":
        kw["cap_frac"] = None
    sub = Sub(md, idx)
    r = m112.solve(sub, L[:, idx], kw.pop("cost", m112.COST_IPCC), labels=labels_for(md, idx, per), extra=extra, **kw)
    if r is None:
        return None
    reg = md.c["reg"][idx]
    bf = md.binf - L[:, idx].mean(0)
    r["reg_units"] = np.array([r["uf"][reg == k].sum() for k in range(NR)]) / max(r["uf"].sum(), 1e-12)
    r["reg_cool"] = np.array([(r["uf"] * bf)[reg == k].sum() + (r["us"] * md.bs[idx])[reg == k].sum() for k in range(NR)])
    La = L[:, idx] @ r["uf"]
    r.update(cost_cell=r["cost"] / len(idx), EL_abs=La.mean(), q90=np.quantile(La, 0.90), cvar=r["cvar_cap"])
    return r


def driver_shares():
    """各大区林地（1/12°，树冠 > 10%）2001–2022 GFC 损失按驱动的构成（脚本 62 与 113）。"""
    g = xr.open_dataset(m59.SRC)
    la2, lo2 = np.meshgrid(g.lat.values, g.lon.values, indexing="ij")
    fo = g.tc2000_mean.values > 10
    d = xr.open_dataset("out/wu/gfc_loss_by_driver_global.nc")
    f = xr.open_dataset("out/wu/gfc_fire_other_global.nc")
    S = {k: np.nansum(d[f"loss_{k}"].values, 0) for k in ("deforest", "shifting", "logging")}
    S.update(fire=np.nansum(f.loss_fire.values, 0), other=np.nansum(f.loss_other.values, 0))
    tot = np.nansum(g.loss_all.values, 0)
    out = {}
    for r in REG:
        mk = m59.CONTINENTS[r](lo2, la2) & fo
        out[r] = {k: float(v[mk].sum() / tot[mk].sum()) for k, v in S.items()}
    return out


def floor_calibration():
    """试点三州：LANDFIRE 下限相对州均值（收缩频率）的倍数，作为美国以外下限倍数的依据。"""
    c = m90.cells_split()
    lf = np.load("out/wu/cox_hazard.npz")["LF_fire"]
    sh = c["r_fire_shrunk"]
    return [float(np.median(lf[c["state"] == k] / sh[c["state"] == k].mean())) for k in range(3)]


def diversification(md, L, Cf):
    U = {REG[k]: uniform(md, L, Cf, md.idx[k]) for k in range(NR)}
    U["五区"] = uniform(md, L, Cf, np.arange(md.M))
    s_q = sum(U[r]["q90"] for r in REG)
    s_el = sum(U[r]["EL_abs"] for r in REG)
    a = U["五区"]
    return U, a["q90"] / s_q, (a["q90"] - a["EL_abs"]) / (s_q - s_el)


def urow(nm, mt):
    return (f"  {nm:10s} │ {mt['EL']:7.3f} {mt['cv']:6.3f} {mt['meff']:7.1f} │ {mt['r0.95']:6.2f} {mt['phi1']:7.2f} "
            f"{mt['q90'] / (mt['EL_abs'] / mt['EL']):8.1%}")


UHDR = (f"  {'':10s} │ {'E[L]/全额':>7s} {'CV':>6s} {'M_eff':>7s} │ {'α比.95':>6s} {'Φ*/E[L]':>7s} {'押金/全额':>8s}")


def orow(nm, r):
    if r is None:
        return f"  {nm:22s} 求解失败"
    sh = " ".join(f"{r['share'].get(k, 0):5.0%}" for k in ("forest", "soil") + m112.EXTRA)
    ru = " ".join(f"{v:5.0%}" for v in r["reg_units"])
    return (f"  {nm:22s} │ {r['cost_cell']:7.2f} │ {sh} │ {r['EL']:6.3f} {r['r95']:6.2f} {r['buf']:6.2f} {r['buf_full']:7.1%} │ {ru}")


OHDR = (f"  {'':22s} │ {'成本/格点':>7s} │ " + " ".join(f"{m112.LAB[k]:>5s}" for k in ("forest", "soil") + m112.EXTRA)
        + f" │ {'E[L]/全额':>6s} {'α比.95':>6s} {'Φ*/E[L]':>6s} {'押金/全额':>7s} │ " + " ".join(f"{r:>5s}" for r in REG))


def main():
    cal = floor_calibration()
    c = cells()
    log(f"格点 {c['M']}；各大区林地格点池 {dict(zip(REG, c['npool']))}")
    md = MultiModel(c)
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.9, 1.0)}
    log("模型与换算表")
    L = ["=" * 78, f"116 — 多区域组合：五个大区各 {N_PER} 个 1/6° 林地格点（SSP3-7.0，φ = 0.9 + σ，K = {m90.K}），六种措施", "=" * 78,
         f"野火下限：{FLOOR} × 大区 × 生物群区均值；试点三州 LANDFIRE 下限 / 州均值的中位数：CA {cal[0]:.2f}，OR {cal[1]:.2f}，WA {cal[2]:.2f}", "",
         f"  {'大区':6s} │ {'林地格点池':>8s} │ {'野火率中位':>8s} {'下限起作用':>8s} {'其他率中位':>8s} │ {'百年 p 中位：火':>12s} {'其他':>5s} {'合计':>5s} │ "
         f"{'远期倍增 火':>9s} {'其他':>5s} │ {'σ 火':>5s} {'其他':>5s}"]
    for k, r in enumerate(REG):
        i = md.idx[k]
        L.append(f"  {r:6s} │ {c['npool'][k]:10,d} │ {np.median(c['r_fire'][i]):9.3%} {c['floor_bind'][i].mean():10.0%} {np.median(c['r_other'][i]):10.3%} │ "
                 f"{np.median(md.pf[i]):15.2f} {np.median(md.po[i]):5.2f} {np.median(md.p[i]):5.2f} │ {np.median(md.mult['fire'][i]):11.2f} "
                 f"{np.median(md.mult['other'][i]):5.2f} │ {SIG['fire_sigma'][k]:5.2f} {SIG['other_sigma'][k]:5.2f}")
    dr = driver_shares()
    L += ["", "  林地 GFC 损失（2001–2022）按驱动的构成：只有野火与其他自然扰动进入危险率",
          f"  {'大区':6s} │ {'野火':>6s} {'其他自然':>6s} │ {'毁林':>6s} {'轮垦':>6s} {'采伐':>6s}"]
    L += [f"  {r:6s} │ {dr[r]['fire']:6.1%} {dr[r]['other']:8.1%} │ {dr[r]['deforest']:6.1%} {dr[r]['shifting']:6.1%} {dr[r]['logging']:6.1%}" for r in REG]
    print("\n".join(L), flush=True)
    Lm, Cf = losses(md, 0.9, tables)
    log("主口径情景损失")
    U, d_tot, d_ul = diversification(md, Lm, Cf)
    L += ["", "一、各大区内均匀造林（每格点一单位，只有造林）与五区合并", UHDR]
    L += [urow(nm, mt) for nm, mt in U.items()]
    L += [f"  五区合并的押金 / 各大区押金之和 = {d_tot:.3f}；只算非预期部分（Φ* − E[L]）= {d_ul:.3f}"]
    print("\n".join(L[-9:]), flush=True)
    L += ["", f"二、最优组合（CVaR ≤ {CAPF:.0%} × 中性目标；每行：成本/格点、各措施占期望交付冷却的份额、风险指标、造林单位按大区的分布）", OHDR]
    opt = {}
    for ex, tag in ((False, "两措施"), (True, "六措施")):
        for k, r in enumerate(REG):
            opt[(tag, r)] = optimum(md, Lm, md.idx[k], ex, 12)
            L.append(orow(f"{tag}，只在{r}", opt[(tag, r)]))
            print(L[-1], flush=True)
        opt[(tag, "五区")] = optimum(md, Lm, np.arange(md.M), ex, 4)
        L.append(orow(f"{tag}，五区合并", opt[(tag, "五区")]))
        print(L[-1], flush=True)
        opt[(tag, "试点规则")] = optimum(md, Lm, np.arange(md.M), ex, 4, cap_frac="pilot")
        L.append(orow(f"{tag}，五区，试点 CVaR 规则", opt[(tag, "试点规则")]))
        print(L[-1], flush=True)
        ok = [opt[(tag, r)] for r in REG]
        if all(o is not None for o in ok) and opt[(tag, "五区")] is not None:
            sc = sum(o["cost"] for o in ok)
            sq = sum(o["q90"] for o in ok)
            pool = np.quantile(sum(Lm[:, md.idx[k]] @ o["uf"] for k, o in enumerate(ok)), 0.90)
            L.append(f"  {tag}：五区合并成本 / 各区单独最优成本之和 = {opt[(tag, '五区')]['cost'] / sc:.3f}；"
                     f"押金 / 各区押金之和 = {opt[(tag, '五区')]['q90'] / sq:.3f}（含造林在大区之间的重新分配）；"
                     f"各区单独最优不变、只共用一个押金池 = {pool / sq:.3f}")
    log("主口径最优")
    L += ["", "三、敏感性（五区合并；均匀造林的风险指标与分散比，两措施最优的成本与造林分区）",
          f"  {'情形':26s} │ {'E[L]/全额':>7s} {'α比.95':>6s} {'Φ*/E[L]':>7s} {'押金/全额':>8s} │ {'分散比 总':>8s} {'非预期':>6s} │ "
          f"{'成本/格点':>7s} {'Φ*/E[L]':>7s} │ " + " ".join(f"{r:>5s}" for r in REG)]

    def vrow(nm, mdx, Lx, Cx):
        U2, dt, du = diversification(mdx, Lx, Cx)
        a = U2["五区"]
        o = optimum(mdx, Lx, np.arange(mdx.M), False, 4)
        tail = (f"{o['cost_cell']:7.2f} {o['buf']:7.2f} │ " + " ".join(f"{v:5.0%}" for v in o["reg_units"])) if o else "求解失败"
        return (f"  {nm:26s} │ {a['EL']:7.3f} {a['r0.95']:6.2f} {a['phi1']:7.2f} {a['q90'] / (a['EL_abs'] / a['EL']):8.1%} │ "
                f"{dt:8.3f} {du:6.3f} │ " + tail), U2

    rows = {}
    L.append(vrow("主口径（κ 取 115a）", md, Lm, Cf)[0])
    print(L[-1], flush=True)
    del Lm, Cf
    for nm, phi, kw in (("κ = 0（共同倍增因子跨区独立）", 0.9, dict(kappa=0)), ("κ = 1（跨区完全共享）", 0.9, dict(kappa=1)),
                        ("σ = 0（没有气候响应不确定性）", 0.9, dict(sig_on=False)), ("跨区年度相关取 115b 点估计", 0.9, dict(cross_annual=True)),
                        ("φ = 0", 0.0, {}), ("φ = 1", 1.0, {})):
        Lx, Cx = losses(md, phi, tables, **kw)
        s, rows[nm] = vrow(nm, md, Lx, Cx)
        L.append(s)
        print(L[-1], flush=True)
        log(nm)
    for nm, kw in (("野火下限 0（只收缩）", dict(floor=0.0)), ("野火下限 1 × 群区均值", dict(floor=1.0)),
                   ("各区危险率缩放到同一均值", dict(equal_risk=True))):
        mdx = MultiModel(c, **kw)
        Lx, Cx = losses(mdx, 0.9, tables)
        s, rows[nm] = vrow(nm, mdx, Lx, Cx)
        L.append(s)
        print(L[-1], flush=True)
        log(nm)
    L += ["", "  「各区危险率缩放到同一均值」时的各大区均匀造林：", UHDR] + [urow(nm, mt) for nm, mt in rows["各区危险率缩放到同一均值"].items()]
    L += ["", "读法",
          "  · 分散比 = 五区合并的押金 / 各大区单独押金之和（c = 0.10，押金 = 损失 90% 分位）；「非预期」只比较押金超出期望损失的部分。",
          "    期望损失可加、分散不掉，所以总分散比受期望损失占押金的比例限制",
          f"  · 最优组合的 CVaR 上限对所有问题都是 {CAPF:.0%} × 中性目标，所以各区单独最优的并集对合并问题可行，合并成本不高于单独之和；",
          "    试点规则（1.2 × 只造林最小 CVaR）随组合变化，合并后上限相对更紧，单列一行作对照",
          "  · 跨区相关只来自共同倍增因子（115b 显示年度遥相关接近零）：κ 越高，各大区的气候响应偏差越同向，分散越少",
          "  · 只有自然扰动（野火与其他）进入危险率：南美林地损失的约四分之三归为毁林，欧洲的约九成归为采伐（风倒、虫害后的清理采伐多归此类），",
          "    所以这两个大区的逆转风险是下限；「各区危险率缩放到同一均值」一行去掉风险水平的差别，只看离散程度与相关结构",
          "  · 各大区单位成本相同、每格点容量一单位、造林冷却 b∞ 不随地点变（没有反照率与生长速率差异），所以分区差别只来自风险"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    o6, o2 = opt[("六措施", "五区")], opt[("两措施", "五区")]
    np.savez(OUT, regions=np.array(REG), lat=c["lat"], lon=c["lon"], reg=c["reg"], p=md.p, pf=md.pf, po=md.po,
             r_fire=c["r_fire"], r_other=c["r_other"], uf6=o6["uf"] if o6 else np.nan, uf2=o2["uf"] if o2 else np.nan,
             uni_q90=np.array([U[r]["q90"] for r in REG + ("五区",)]), uni_el=np.array([U[r]["EL_abs"] for r in REG + ("五区",)]),
             uni_full=np.array([U[r]["EL_abs"] / U[r]["EL"] for r in REG + ("五区",)]), div=np.array([d_tot, d_ul]))
    log("完成")


if __name__ == "__main__":
    main()
