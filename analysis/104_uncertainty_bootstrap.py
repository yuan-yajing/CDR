"""104 — 方案 §4.2 Uncertainty propagation：参数不确定性经 bootstrap 传播到最优组合（替代脚本 90 第五节的人为扰动）。

每次重复 b（b = 0 为原样本）
  年份重抽样：从 2001–2022 的 22 年中有放回地抽 22 年，同一组年份同时用于
    (1) 北美潜在尺度两尺度年度相关：脚本 67 的估计全过程（四分相关反解、模拟偏差校正、两尺度拟合），即试点所用 ANNUAL 的来源
    (2) 试点 1803 格点的火、其他扰动边际危险率（格点频率向州均值收缩，同脚本 90）
  共同倍增因子 σ：抽样误差按 σ·√(χ²_ν/ν)，火 ν = 5（6 个火模型），其他 ν = 13（14 个气候模式）
  持续性 φ：数据不能识别，取 {0, 0.5, 0.8, 0.9} 等概率（结构参数）；b = 0 取 0.9
  每次重解两措施最优（SSP3-7.0，IPCC 中点成本，同 90）；情景抽样固定（共同随机数），差别只来自参数
可续跑：逐次追加到 out/wu/uncertainty_draws.csv
输出：out/summary_104.txt
"""
import os
import sys
import time
import importlib.util as ilu
import numpy as np
import pandas as pd


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
m67 = _load("m67", "67_latent_two_scale.py")
CSV = "out/wu/uncertainty_draws.csv"
SUMMARY = "out/summary_104.txt"
NB = int(sys.argv[1]) if len(sys.argv) > 1 else 60
PHIS = (0.0, 0.5, 0.8, 0.9)
t0 = time.time()


def log(*a):
    print(f"[{(time.time() - t0) / 60:6.1f} min]", *a, flush=True)


def estimate_annual(E, la, lo, rng):
    lg, rl, se, n, ri = m67.binned_latent(E, la, lo)
    f0, _ = m67.fit_ts(lg, rl, se)
    blg, bias = m67.sim_bias(f0, la, lo, E.mean(0), E.shape[0], rng, reps=2)
    rlc = rl - np.interp(np.log(lg), np.log(blg), bias)
    f1, _ = m67.fit_ts(lg, rlc, se)
    return f1


def shrunk(r, st, T):
    sm = np.array([r[st == k].mean() for k in range(3)])
    return (T * r + 5 * sm[st]) / (T + 5)


def run():
    rate, lat, lon, bio, forest, area = m67.m59.load(2)
    E_na, la_na, lo_na = m67.region_data("北美", rate, lat, lon, forest, m67.THR_MAIN)
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}
    md = m90.Model("ssp370", 1.0)
    c, M, st = md.c, md.M, md.c["state"]
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    F, O = np.nan_to_num(z["fire"][:, i, j]), np.nan_to_num(z["other"][:, i, j])
    fn, ff = m88.multipliers(c, "fire", "ssp370")
    on, of = m90.mult_other(c, "ssp370")
    done = set(pd.read_csv(CSV).b) if os.path.exists(CSV) else set()
    HZ = pd.read_csv("out/wu/boot_cox_hazard.csv") if os.environ.get("PILOT_HAZARD", "cox_floor") != "shrunk" else None
    LFH = np.load("out/wu/landfire_hazard.npy")
    LFH = np.where(np.isfinite(LFH), LFH, np.nanmedian(LFH))
    log(f"开始；已有 {len(done)} 次")
    for b in range(NB):
        if b in done:
            continue
        rng = np.random.default_rng(1000 + b)
        m67.m60.rng = np.random.default_rng(2000 + b)
        idx = np.arange(22) if b == 0 else rng.integers(0, 22, 22)
        try:
            f1 = estimate_annual(E_na[idx], la_na, lo_na, rng)
        except Exception as e:
            log(f"b={b} 相关估计失败：{e}")
            continue
        sf = m90.SIG_FIRE["ssp370"] * (1.0 if b == 0 else np.sqrt(rng.chisquare(5) / 5))
        so = m90.SIG_OTHER["ssp370"] * (1.0 if b == 0 else np.sqrt(rng.chisquare(13) / 13))
        phi = 0.9 if b == 0 else float(rng.choice(PHIS))
        if HZ is not None:                                               # 2026-11-15：每次重复的 Cox 危险率（104_cox_boot.R）
            hb = HZ[HZ.b == b].sort_values("cell")
            c["r_fire"], c["r_other"] = np.maximum(hb.r_fire.values, LFH), hb.r_other.values      # LANDFIRE 历史下限
        else:
            c["r_fire"], c["r_other"] = shrunk(F[idx].mean(0), st, 22), shrunk(O[idx].mean(0), st, 22)
        md.Hf, md.pf, _ = m90.path(c["r_fire"], fn, ff)
        md.Ho, md.po, _ = m90.path(c["r_other"], on, of)
        md.p = 1 - (1 - md.pf) * (1 - md.po)
        md.sig_f, md.sig_o = sf, so
        m88.ANNUAL = dict(a1=min(f1["a1"], 0.97), l1=f1["l1"], a2=max(min(f1["a2"], 0.98 - min(f1["a1"], 0.97)), 0.0), l2=f1["l2"])
        Cf, Co = md.corr(phi, True, tables)
        Ls = md.loss(Cf, Co)
        mu = m90.metrics(Ls, np.ones(M), np.zeros(M), md.binf, md.bs, md.p, Cf)
        r, cap = m90.optimise(md, Ls, m90.COST_IPCC, True)
        rec = dict(b=b, phi=phi, sig_f=sf, sig_o=so, **{k: m88.ANNUAL[k] for k in ("a1", "l1", "a2", "l2")},
                   rho20=m67.two_scale(np.array(20.0), m88.ANNUAL), rho100=m67.two_scale(np.array(100.0), m88.ANNUAL),
                   rho500=m67.two_scale(np.array(500.0), m88.ANNUAL), p_med=float(np.median(md.p)),
                   uni_r95=mu["r0.95"], uni_phi=mu["phi1"], uni_meff=mu["meff"], ok=bool(r["ok"]))
        if r["ok"]:
            mt = m90.metrics(Ls, r["uf"], r["us"], md.binf, md.bs, md.p, Cf)
            rec.update(opt_r95=mt["r0.95"], opt_phi=mt["phi1"], opt_meff=mt["meff"], fshare=mt["fshare"], cost=r["cost"],
                       ca_share=r["uf"][st == 0].sum() / r["uf"].sum(), opt_EL=mt["EL"])
        pd.DataFrame([rec]).to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
        log(f"b={b} φ={phi} a1={rec['a1']:.2f} l1={rec['l1']:.0f} a2={rec['a2']:.2f} l2={rec['l2']:.0f} σ={sf:.2f}/{so:.2f} "
            f"均匀 α比 {mu['r0.95']:.3f}，最优 α比 {rec.get('opt_r95', np.nan):.3f} 成本 {rec.get('cost', np.nan):.0f}")


def summarise():
    d = pd.read_csv(CSV).sort_values("b")
    d = d[d.ok]
    base = d[d.b == 0].iloc[0]
    q = lambda x: f"{np.median(x):.3g} [{np.percentile(x, 10):.3g}, {np.percentile(x, 90):.3g}]"
    L = ["=" * 78, f"104 — 参数不确定性的 bootstrap 传播（{len(d)} 次，b = 0 为原样本；SSP3-7.0，两措施最优）", "=" * 78, "",
         "一　参数：中位 [10–90%]（原样本值）"]
    for k, nm in (("a1", "a1"), ("l1", "ℓ1 km"), ("a2", "a2"), ("l2", "ℓ2 km"), ("rho20", "ρ(20 km)"), ("rho100", "ρ(100 km)"),
                  ("rho500", "ρ(500 km)"), ("sig_f", "σ 火"), ("sig_o", "σ 其他"), ("p_med", "百年逆转概率中位")):
        L.append(f"  {nm:16s} {q(d[k]):28s} （{base[k]:.3g}）")
    L += ["", "二　输出：全部重复 / 只取 φ = 0.9 的重复 / φ 组间方差占总方差", f"  {'量':26s} {'全部':>28s} {'φ = 0.9':>28s} {'φ 组间':>7s}"]
    for k, nm in (("uni_r95", "均匀造林 α比 β=0.95"), ("uni_phi", "均匀造林 Φ*/E[L] c=.10"), ("uni_meff", "均匀造林 M_eff"),
                  ("opt_r95", "最优 α比 β=0.95"), ("opt_phi", "最优 Φ*/E[L] c=.10"), ("opt_meff", "最优 M_eff"),
                  ("fshare", "最优 造林占冷却"), ("ca_share", "最优 加州占造林"), ("cost", "最优 成本"), ("opt_EL", "最优 E[L]/全额")):
        g = d.groupby("phi")[k]
        between = np.sum(g.count() * (g.mean() - d[k].mean()) ** 2) / np.sum((d[k] - d[k].mean()) ** 2)
        d9 = d[d.phi == 0.9][k]
        L.append(f"  {nm:26s} {q(d[k]):>28s} {q(d9) if len(d9) > 2 else '—':>28s} {between:7.0%}")
    L += ["", "  按 φ 分组的最优 α比 β=0.95 中位：" + "，".join(f"φ={p}: {d[d.phi == p].opt_r95.median():.3f}（{(d.phi == p).sum()} 次）"
                                                    for p in sorted(d.phi.unique())),
          "", "读法",
          "  · 年份重抽样同时扰动相关参数与边际危险率；σ 的抽样误差按模型数的 χ² 分布；φ 不能识别，按等概率取值",
          "  · 「φ 组间」= 按 φ 分组后组均值的方差占总方差的比例，即结构参数 φ 在总不确定性中的份额",
          "  · 22 年记录的年份重抽样把 2017–2021 等极端年份的权重放大或缩小，所以危险率与相关一起变"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


def write_years():
    rows = []
    for b in range(NB):
        rng = np.random.default_rng(1000 + b)
        idx = np.arange(22) if b == 0 else rng.integers(0, 22, 22)
        rows += [dict(b=b, pos=k + 1, year=2001 + int(y)) for k, y in enumerate(idx)]
    pd.DataFrame(rows).to_csv("out/wu/boot_years.csv", index=False)


if __name__ == "__main__":
    if "--years" in sys.argv:
        write_years()
        sys.exit(0)
    if "--summary" not in sys.argv:
        run()
    summarise()
