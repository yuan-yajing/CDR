"""102 — 用真实登记记录做回溯押金检验（方案 §4.6、H7、第六级检验；替代「历史均值 × 1.18」的代理）。

项目：Badgley 数据库中有边界的 74 个 CARB 林业项目（其中太平洋三州 29 个），实际发证 ARBOC 与实际缴纳押金（数据库截至约 2021 年）
起始：第一报告期的开始日期（2012–2018）
观测损失：项目边界内、按林冠面积加权的年自然扰动损失占林冠比例（GFC × GFW 野火 + 其他自然，1/12°，2001–2022），
          从起始日期累计到 2022 年；注销量近似为 发证量 × 累计损失比例（逆转按储量计时实际注销会更多，所以这是下限）
比较
  (1) 押金池被消耗的比例：Σ 注销近似 / Σ 实缴押金；对照已过去的承诺期比例（百年承诺）
  (2) 协议隐含的期望损失：押金率 × 已过年数 / 100（把评级当作百年逆转概率、均匀分布在百年内）
  (3) 框架的事前预测（只用起始年以前的数据）：项目自身起始前的损失率向州均值收缩（k = 5），乘近期火倍增路径；
      项目间相关用潜在尺度两尺度年度相关（北美拟合），逐年模拟，φ = 0 / 0.9，σ = 0 / 0.31；项目逆转时损失全部发证碳
      报告观测值在预测分布中的位置（PIT）与 90% 区间
  (4) 框架押金：太平洋三州的 29 个项目，用脚本 93 的同一组合押金率（碳单位，φ = 0.9 + σ）
输出：out/summary_102.txt，out/wu/registry_pool_retro.npz（逐年累计序列，供作图）
"""
import ast
import importlib.util as ilu
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from shapely.geometry import box
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m65 = _load("m65", "65_protocol_inputs.py")
SUMMARY = "out/summary_102.txt"
OUT = "out/wu/registry_pool_retro.npz"
SRC = "out/wu/gee_global_8km.nc"
END = 2022
K_SHRINK = 5
ANNUAL = dict(a1=0.740, l1=11.6, a2=0.260, l2=385.0)       # 北美潜在尺度两尺度年度相关（脚本 67，偏差校正）
PACIFIC = ("CA", "OR", "WA")
rng = np.random.default_rng(102)


def start_of(x):
    try:
        s = ast.literal_eval(x)["start_date"]
        y, mth, d = (int(v) for v in s.split("-"))
        return y + (mth - 1) / 12 + (d - 1) / 365
    except Exception:
        return np.nan


def project_series(geom, g):
    """项目边界内按林冠面积加权的年损失占林冠比例 (T,)；g：子网格 (loss, tc, lat, lon)。"""
    loss, tc, lat, lon = g
    h = abs(lat[1] - lat[0]) / 2
    x0, y0, x1, y1 = geom.bounds
    ii = np.where((lat >= y0 - h) & (lat <= y1 + h))[0]
    jj = np.where((lon >= x0 - h) & (lon <= x1 + h))[0]
    num, den = np.zeros(loss.shape[0]), 0.0
    for i in ii:
        for j in jj:
            a = geom.intersection(box(lon[j] - h, lat[i] - h, lon[j] + h, lat[i] + h)).area * np.cos(np.deg2rad(lat[i]))
            if a <= 0 or not np.isfinite(tc[i, j]) or tc[i, j] <= 0.10:
                continue
            num += a * np.nan_to_num(loss[:, i, j])
            den += a * tc[i, j]
    return num / den if den > 0 else np.full(loss.shape[0], np.nan), den


def exposure(years, start, end=END):
    """各年在 [start, end] 内的时间占比。"""
    lo = np.clip(start - years, 0, 1)
    return np.where(years + 1 <= start, 0.0, np.where(years >= start, 1.0, 1 - lo)) * (years <= end)


def exante_buffer(last_year=2014):
    """框架的事前百年押金：试点模型（脚本 90），格点危险率只用 2001–last_year，组合为 CARB 项目所在格点（脚本 93），碳单位。"""
    m90 = _load("m90x", "90_plan_portfolio_west.py")
    m88 = m90.m88
    def cells_split():
        c = m88.cells()
        z = np.load("out/wu/pacific_fire_other_16km.npz")
        keep = z["years"] <= last_year
        i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
        j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
        T = keep.sum()
        for key in ("fire", "other"):
            r = np.nan_to_num(z[key][keep][:, i, j]).mean(0)
            sm = np.array([r[c["state"] == k].mean() for k in range(3)])
            c[f"r_{key}"] = (T * r + 5 * sm[c["state"]]) / (T + 5)
        m105 = _load("m105x", "105_cox_pilot.py")                    # 2026-11-15：事前危险率改用 2001–2014 拟合的 Cox 模型
        lfh = np.load("out/wu/landfire_hazard.npy")
        lfh = np.where(np.isfinite(lfh), lfh, np.nanmedian(lfh))
        c["r_fire"] = np.maximum(m105.rate("fire", last_year, "clim"), lfh)          # 2026-11-16：加 LANDFIRE 历史下限
        c["r_other"] = m105.rate("other", last_year, "clim")
        return c
    m90.cells_split = cells_split
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}
    md = m90.Model("ssp370", 1.0)
    Cf, Co = md.corr(0.9, True, tables)
    Zf = (m88.m66_chol(Cf) @ md.Gf).T
    Zo = (m88.m66_chol(Co) @ md.Go).T
    Tm = np.minimum(m90.rev_time(Zf, md.Hf), m90.rev_time(Zo, md.Ho))
    A = lambda t: 1 - np.exp(-t / m90.TAU_G)
    Lk = np.where(Tm < m90.H, A(np.minimum(Tm, m90.H - 1) + 0.5), 0.0)
    m93 = _load("m93x", "93_protocol_vs_framework.py")
    cc, _ = m93.carb_cells(md.c)
    u = np.isin(np.arange(md.M), cc).astype(float)
    lk = Lk @ u
    full = u.sum() * A(m90.H)
    return dict(buf=[np.quantile(lk, 1 - x) / full for x in m90.C_LIST], el=lk.mean() / full)


def main():
    db = pd.read_csv("../protocols/inputs/badgley_db/forest-offsets-database-v1.0.csv")
    carb = pd.read_csv("out/wu/carb_projects_116.csv").set_index("opr_id")
    db["start"] = [start_of(x) for x in db.rp_1]
    db["state"] = [carb.loc[p, "State.x"] if p in carb.index else "?" for p in db.opr_id]
    db = db[np.isfinite(db.start) & (db.arbocs_issuance > 0)].reset_index(drop=True)
    ds = xr.open_dataset(SRC)
    sub = ds.sel(lat=slice(50, 24), lon=slice(-125, -66)) if ds.lat.values[0] > ds.lat.values[-1] else ds.sel(lat=slice(24, 50), lon=slice(-125, -66))
    loss = sub.loss_nat_gfw.values.astype("float64")
    tc = sub.tc2000_mean.values.astype("float64") / 100.0
    lat, lon = sub.lat.values, sub.lon.values
    years = 2001 + np.arange(loss.shape[0])
    g = (loss, tc, lat, lon)
    S, cen = [], []
    for pid in db.opr_id:
        geom = m65.load_geom(pid)
        s, _ = project_series(geom, g)
        S.append(s)
        cen.append((geom.centroid.y, geom.centroid.x))
    S = np.array(S)                                           # (项目, 年)
    ok = np.isfinite(S).all(1)
    db, S, cen = db[ok].reset_index(drop=True), S[ok], np.array(cen)[ok]
    n = len(db)
    E = np.array([exposure(years, s0) for s0 in db.start])     # (项目, 年)
    I, Bf = db.arbocs_issuance.values, db.buffer_contribution.values
    rate_buf = Bf / I
    lost = I * (S * E).sum(1)                                   # 注销量近似
    elapsed = E.sum(1)
    cum = (I[:, None] * np.cumsum(S * E, 1))                    # (项目, 年) 累计

    # 事前危险率：起始年以前的项目自身损失率，向周围 200 km 林地均值收缩（同期）
    la2, lo2 = np.meshgrid(lat, lon, indexing="ij")
    with np.errstate(invalid="ignore", divide="ignore"):
        cell_rate = np.where(tc[None] > 0.10, loss / np.where(tc > 0, tc, 1), np.nan)
    p_pre = np.empty(n)
    for k in range(n):
        y0 = int(np.floor(db.start[k]))
        pre = years < y0
        own = S[k, pre].mean()
        d = 6371 * np.arccos(np.clip(np.sin(np.deg2rad(cen[k, 0])) * np.sin(np.deg2rad(la2)) + np.cos(np.deg2rad(cen[k, 0]))
                                     * np.cos(np.deg2rad(la2)) * np.cos(np.deg2rad(lo2 - cen[k, 1])), -1, 1))
        nb = (d <= 200) & (tc > 0.10)
        reg = np.nanmean(cell_rate[:, nb][pre])
        p_pre[k] = (pre.sum() * own + K_SHRINK * reg) / (pre.sum() + K_SHRINK)
    zf = np.load("out/wu/isimip_fire_multiplier.npz")
    fi = np.clip(np.rint((89.75 - cen[:, 0]) / 0.5).astype(int), 0, 359)
    fj = np.clip(np.rint((cen[:, 1] + 179.75) / 0.5).astype(int), 0, 719)
    mnear = np.nan_to_num(zf["ssp370_near_median"][fi, fj], nan=1.0)
    mpath = 1 + (mnear[:, None] - 1) * np.clip((years[None] + 0.5 - 2011) / (2035 - 2011), 0, None)

    # 逐年模拟（项目间年度潜在相关，时间上 AR(1)）
    P = np.stack([np.sin(np.deg2rad(cen[:, 0])) * np.cos(np.deg2rad(cen[:, 1])),
                  np.sin(np.deg2rad(cen[:, 0])) * np.sin(np.deg2rad(cen[:, 1])) * 0 + np.cos(np.deg2rad(cen[:, 0])) * np.sin(np.deg2rad(cen[:, 1])),
                  np.sin(np.deg2rad(cen[:, 0]))], 1)
    la, lo = np.deg2rad(cen[:, 0]), np.deg2rad(cen[:, 1])
    D = 6371 * np.arccos(np.clip(np.sin(la)[:, None] * np.sin(la)[None] + np.cos(la)[:, None] * np.cos(la)[None]
                                 * np.cos(lo[:, None] - lo[None]), -1, 1))
    C = ANNUAL["a1"] * np.exp(-D / ANNUAL["l1"]) + ANNUAL["a2"] * np.exp(-D / ANNUAL["l2"])
    np.fill_diagonal(C, 1.0)
    w, V = np.linalg.eigh(C)
    Lc = V * np.sqrt(np.clip(w, 1e-10, None))
    K = 20000
    T = len(years)

    def simulate(phi, sigma, mult, groups):
        p = np.clip(p_pre[:, None] * (mpath if mult else 1.0), 0, 0.99) * E           # (项目, 年)
        Hc = -np.log1p(-p)
        xi = rng.standard_normal(K)
        scale = np.exp(sigma * xi - sigma ** 2 / 2)
        alive = np.ones((K, n), bool)
        Y = np.zeros((K, n))
        cumL = {g: np.zeros((K, T)) for g in groups}
        for t in range(T):
            eps = (Lc @ rng.standard_normal((n, K))).T
            Y = phi * Y + np.sqrt(1 - phi ** 2) * eps if t else eps
            pt = 1 - np.exp(-Hc[None, :, t] * scale[:, None])
            hit = alive & (norm.cdf(Y) < pt)
            alive &= ~hit
            for gname, gm in groups.items():
                cumL[gname][:, t] = ((~alive) * (I * gm)).sum(1)
        return cumL, (p_pre[:, None] * (mpath if mult else 1.0) * E)

    pac = db.state.isin(PACIFIC).values
    groups = {"全部": np.ones(n, bool), "太平洋三州": pac, "其他州": ~pac}
    L = ["=" * 78, "102 — 用真实登记记录做回溯押金检验：CARB 林业项目的实缴押金 vs 项目内观测到的自然扰动损失", "=" * 78,
         f"项目 {n} 个（太平洋三州 {pac.sum()} 个）；起始 {db.start.min():.0f}–{db.start.max():.0f}，到 {END} 年末平均已过 {elapsed.mean():.1f} 年"
         f"（加权 {np.sum(elapsed * I) / I.sum():.1f} 年）", ""]
    L += [f"  {'组合':10s} {'项目':>4s} │ {'发证 Mt':>8s} {'实缴押金 %':>9s} │ {'观测注销 % 发证':>13s} {'押金池已消耗':>10s} {'承诺期已过':>9s} │ "
          f"{'协议隐含期望 %':>12s} {'观测 / 协议隐含':>13s}"]
    for gname, gm in groups.items():
        Ig, Bg, Xg = I[gm].sum(), Bf[gm].sum(), lost[gm].sum()
        imp = np.sum(Bf[gm] * elapsed[gm] / 100)
        L.append(f"  {gname:10s} {gm.sum():4d} │ {Ig / 1e6:8.1f} {Bg / Ig:9.1%} │ {Xg / Ig:13.2%} {Xg / Bg:10.1%} {np.sum(elapsed[gm] * I[gm]) / Ig / 100:9.1%} │ "
                 f"{imp / Ig:12.2%} {Xg / imp:13.2f}")
    L.append("")
    sims = {}
    L += ["  框架的事前预测（起始年以前的数据；逐年模拟 20000 次；项目逆转时损失全部发证碳）",
          f"  {'设定':26s} │ " + " │ ".join(f"{g}: 期望 %  90% 区间  观测 PIT" for g in groups)]
    for nm, phi, sg, mult in (("φ=0，σ=0，无倍增", 0.0, 0.0, False), ("φ=0，σ=0.31，近期倍增", 0.0, 0.31, True),
                              ("φ=0.9，σ=0.31，近期倍增", 0.9, 0.31, True)):
        cumL, pexp = simulate(phi, sg, mult, groups)
        sims[nm] = cumL
        parts = []
        for gname, gm in groups.items():
            fin = cumL[gname][:, -1] / I[gm].sum()
            obs = lost[gm].sum() / I[gm].sum()
            parts.append(f"{gname}: {fin.mean():6.2%} [{np.quantile(fin, .05):.2%}, {np.quantile(fin, .95):.2%}] {np.mean(fin <= obs):.2f}")
        L.append(f"  {nm:26s} │ " + " │ ".join(parts))
    import re
    _t = open("out/summary_93.txt", encoding="utf-8").read()
    _blk = _t[_t.index("相关 φ=0.9 + σ"):]
    fb = float(re.search(r"CARB 项目格点.*?│.*?│.*?│\s*([\d.]+)\s*/\s*([\d.]+)", _blk).group(2)) / 100      # 脚本 93 的 c = 0.10 押金
    Xp, Ip, Bp = lost[pac].sum(), I[pac].sum(), Bf[pac].sum()
    fbx = exante_buffer()
    L += ["", f"  太平洋三州 {pac.sum()} 个项目：实缴押金 {Bp / Ip:.1%} 的发证量，到 {END} 年已被观测注销消耗 {Xp / Bp:.0%}",
          f"    框架押金（同一组 CARB 格点，碳单位，φ = 0.9 + σ，SSP3-7.0）：用 2001–2022 全部记录（脚本 93）c = 0.10 时 {fb:.1%}，消耗 {Xp / (fb * Ip):.0%}；",
          "    事前版本（危险率只用 2001–2014）c = 0.054 / 0.10 / 0.162 时 " + " / ".join(f"{x:.1%}" for x in fbx["buf"])
          + f"，期望损失 {fbx['el']:.1%}；c = 0.10 时消耗 {Xp / (fbx['buf'][1] * Ip):.0%}"]
    top = np.argsort(-lost)[:6]
    L.append("  注销量最大的项目：" + "；".join(f"{db.opr_id[k]}（{db.state[k]}，起始 {db.start[k]:.0f}，累计损失 {lost[k] / I[k]:.1%}，"
                                           f"实缴 {rate_buf[k]:.1%}）" for k in top))
    L += ["", "读法",
          "  · 注销近似 = 发证量 × 项目内林冠的累计损失比例，是下限：CARB 的逆转按储量损失计，注销量可超过发证碳的同比例",
          "  · 协议隐含期望 = 押金率 × 已过年数 / 100，即把押金率当作百年逆转概率、均匀分布；观测 / 协议隐含 > 1 表示押金消耗快于协议的设定",
          "  · PIT = 框架预测分布中不超过观测值的比例；接近 0 或 1 表示预测偏离",
          "  · 1/12° 格点与项目边界按面积加权，项目中位面积约 150 km²，相当于 2–3 个格点；GFC 2015 年起检测算法变化"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    GK = {"全部": "all", "太平洋三州": "pac"}
    np.savez(OUT, years=years, I=I, B=Bf, lost=lost, cum=cum, pac=pac, state=db.state.values, start=db.start.values,
             **{f"sim_{k}_{GK[g]}": np.quantile(v[g], [0.05, 0.5, 0.95], 0) for k, v in
                (("a", sims["φ=0，σ=0，无倍增"]), ("c", sims["φ=0.9，σ=0.31，近期倍增"])) for g in ("全部", "太平洋三州")},
             **{f"simmean_{k}_{GK[g]}": v[g].mean(0) for k, v in (("a", sims["φ=0，σ=0，无倍增"]), ("c", sims["φ=0.9，σ=0.31，近期倍增"]))
                for g in ("全部", "太平洋三州")})


if __name__ == "__main__":
    main()
