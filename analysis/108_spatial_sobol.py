"""108 — 方案 §5.4「Uncertainty attribution」：Sobol 方差归因推广到空间组合（太平洋三州试点，SSP3-7.0，两措施最优）。

参数（均匀分布；范围取自本方案的估计或评估区间）
  phi     年度共同冲击的持续性 φ ∈ [0, 0.9]（不可识别，结构参数；换算表在 0 / 0.5 / 0.8 / 0.9 之间线性插值）
  a1, a2  年度潜在相关的两尺度幅度（bootstrap 10–90%：0.67–0.77、0.21–0.30）
  l2      长尺度 ℓ2（bootstrap 10–90%：174–480 km）
  sig_f   火的共同倍增因子离散度 σ（bootstrap 10–90%：0.18–0.42）
  sig_o   其他扰动的 σ（0.33–0.54）
  floor   LANDFIRE 历史下限的权重 λ ∈ [0.5, 1]：火危险率 = max(Cox, λ·LF)
  rho_x   跨机制相关 ∈ [0, 1]（不可识别，结构参数）
  theta   干旱对土壤碳释放的加速 θ ∈ [0, 1]
  c_f     造林单位成本 60–180 USD/t（IPCC 区间中段）；c_s 土壤碳 5–50 USD/t
输出：最优成本、最优组合 α比（β = 0.95）、押金 Φ*/E[L]（c = 0.10）、加州占造林、造林占冷却、最优组合 E[L]/全额
估计：Saltelli 的一阶与总效应指数（同 cipo.uncertainty.sobol_indices，中心化），N 个基样本、N(d + 2) 次评估；
     情景抽样固定（共同随机数），K = 2000；逐次评估缓存到 out/wu/sobol_evals.csv，可续跑
输出：out/summary_108.txt
"""
import os
import sys
import time
import importlib.util as ilu
import numpy as np
import pandas as pd
from scipy.stats import qmc


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
CSV = "out/wu/sobol_evals.csv"
SUMMARY = "out/summary_108.txt"
P = [("phi", 0.0, 0.9), ("a1", 0.67, 0.77), ("a2", 0.21, 0.30), ("l2", 174.0, 480.0), ("sig_f", 0.18, 0.42), ("sig_o", 0.33, 0.54),
     ("floor", 0.5, 1.0), ("rho_x", 0.0, 1.0), ("theta", 0.0, 1.0), ("c_f", 60.0, 180.0), ("c_s", 5.0, 50.0)]
OUTS = ["cost", "r95", "buf", "ca_share", "fshare", "EL"]
NAMES = {"phi": "持续性 φ", "a1": "年度相关 a1", "a2": "年度相关 a2", "l2": "长尺度 ℓ2", "sig_f": "σ 火", "sig_o": "σ 其他",
         "floor": "历史下限权重", "rho_x": "跨机制相关", "theta": "干旱加速 θ", "c_f": "造林成本", "c_s": "土壤碳成本"}
ONAMES = {"cost": "最优成本", "r95": "α比 β=.95", "buf": "Φ*/E[L] c=.10", "ca_share": "加州占造林", "fshare": "造林占冷却", "EL": "E[L]/全额"}
PHIS = (0.0, 0.5, 0.8, 0.9)


class Evaluator:
    def __init__(self):
        self.tab = {phi: m88.transfer_table(phi) for phi in PHIS}
        m90.K = 2000
        self.md = m90.Model("ssp370", 1.0)
        c = self.md.c
        self.hz = np.load("out/wu/cox_hazard.npz")
        lf = np.load("out/wu/landfire_hazard.npy")
        self.lf = np.where(np.isfinite(lf), lf, np.nanmedian(lf))
        self.fn, self.ff = m88.multipliers(c, "fire", "ssp370")
        self.on, self.of = m90.mult_other(c, "ssp370")
        _, _, self.mdd = m90.path(self.hz["Cox_clim_other"], self.on, self.of)

    def table(self, phi):
        k = np.searchsorted(PHIS, phi) - 1
        k = int(np.clip(k, 0, len(PHIS) - 2))
        w = (phi - PHIS[k]) / (PHIS[k + 1] - PHIS[k])
        return (1 - w) * self.tab[PHIS[k]] + w * self.tab[PHIS[k + 1]]

    def __call__(self, v):
        x = dict(zip([p[0] for p in P], v))
        md, c = self.md, self.md.c
        c["r_fire"] = np.maximum(self.hz["Cox_clim_fire"], x["floor"] * self.lf)
        c["r_other"] = self.hz["Cox_clim_other"]
        md.Hf, md.pf, _ = m90.path(c["r_fire"], self.fn, self.ff)
        md.Ho, md.po, _ = m90.path(c["r_other"], self.on, self.of)
        md.p = 1 - (1 - md.pf) * (1 - md.po)
        md.bs = m90.soil_cooling(self.mdd, x["theta"])
        md.sig_f, md.sig_o = x["sig_f"], x["sig_o"]
        m88.ANNUAL = dict(a1=x["a1"], l1=11.6, a2=min(x["a2"], 0.98 - x["a1"]), l2=x["l2"])
        tables = {"x": self.table(x["phi"])}
        Cf = m88.horizon_corr(md.D, md.pf, "x", md.sig_f, tables)
        Co = m88.horizon_corr(md.D, np.clip(md.po, 0.03, None), "x", md.sig_o, tables)
        Ls = md.loss(Cf, Co, rho_x=x["rho_x"])
        r, cap = m90.optimise(md, Ls, {"forest": x["c_f"], "soil": x["c_s"]}, True)
        if not r["ok"]:
            return [np.nan] * len(OUTS)
        mt = m90.metrics(Ls, r["uf"], r["us"], md.binf, md.bs, md.p, Cf)
        st = c["state"]
        return [r["cost"], mt["r0.95"], mt["phi1"], r["uf"][st == 0].sum() / max(r["uf"].sum(), 1e-9), mt["fshare"], mt["EL"]]


def design(N, seed=108):
    d = len(P)
    u = qmc.Sobol(d=2 * d, scramble=True, seed=seed).random(N)
    lo, hi = np.array([p[1] for p in P]), np.array([p[2] for p in P])
    A, Bm = lo + u[:, :d] * (hi - lo), lo + u[:, d:] * (hi - lo)
    rows = [("A", i, -1, A[i]) for i in range(N)] + [("B", i, -1, Bm[i]) for i in range(N)]
    for j in range(d):
        for i in range(N):
            v = A[i].copy()
            v[j] = Bm[i, j]
            rows.append(("AB", i, j, v))
    return rows


def run(N):
    ev = None
    done = set()
    if os.path.exists(CSV):
        old = pd.read_csv(CSV)
        done = set(zip(old.mat, old.i, old.j))
    t0 = time.time()
    rows = design(N)
    for k, (mat, i, j, v) in enumerate(rows):
        if (mat, i, j) in done:
            continue
        if ev is None:
            ev = Evaluator()
        y = ev(v)
        rec = dict(mat=mat, i=i, j=j, **{p[0]: v[q] for q, p in enumerate(P)}, **dict(zip(OUTS, y)))
        pd.DataFrame([rec]).to_csv(CSV, mode="a", header=not os.path.exists(CSV), index=False)
        print(f"[{(time.time() - t0) / 60:6.1f} min] {k + 1}/{len(rows)} {mat} {i} {j}", flush=True)


def summarise(N):
    e = pd.read_csv(CSV)
    d = len(P)
    get = lambda mat, j=-1: e[(e.mat == mat) & (e.j == j)].sort_values("i").set_index("i")
    A, Bm = get("A"), get("B")
    L = ["=" * 78, f"108 — 空间组合的 Sobol 方差归因（Saltelli，N = {N}，{d} 个参数，{len(e)} 次两措施最优求解）", "=" * 78, ""]
    L.append("  输出的分布（A、B 两组）：" + "；".join(f"{ONAMES[o]} 中位 {np.nanmedian(pd.concat([A[o], Bm[o]])):.3g}"
                                                 f" [{np.nanpercentile(pd.concat([A[o], Bm[o]]), 10):.3g}, {np.nanpercentile(pd.concat([A[o], Bm[o]]), 90):.3g}]" for o in OUTS))
    L += ["", "  总效应指数 ST（一阶 S1 在括号内）；按对押金 Φ*/E[L] 的总效应排序",
          f"  {'参数':12s} " + " ".join(f"{ONAMES[o]:>14s}" for o in OUTS)]
    tab = {}
    for o in OUTS:
        ya, yb = A[o].values, Bm[o].values
        var = np.nanvar(np.r_[ya, yb], ddof=1)
        mu = np.nanmean(np.r_[ya, yb])
        for j in range(d):
            yab = get("AB", j)[o].values
            s1 = np.nanmean((yb - mu) * (yab - ya)) / var
            stt = np.nanmean((ya - yab) ** 2) / (2 * var)
            tab[(P[j][0], o)] = (s1, stt)
    order = sorted(range(d), key=lambda j: -tab[(P[j][0], "buf")][1])
    for j in order:
        nm = P[j][0]
        L.append(f"  {NAMES[nm]:12s} " + " ".join(f"{tab[(nm, o)][1]:7.2f} ({tab[(nm, o)][0]:+.2f})" for o in OUTS))
    L += ["", "读法",
          "  · ST = 该参数（含与其他参数的交互）解释的输出方差份额；S1 为单独的份额；ΣS1 < 1 的部分来自交互",
          f"  · N = {N} 的估计误差约 ±0.1，只作排序用；范围取自本方案的估计区间，换一套范围指数会变",
          "  · 成本参数主导成本与组成，风险参数（φ、σ、相关幅度、下限）主导 α比与押金，这是空间扩展相对基础论文新增的部分"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    if "--time" in sys.argv:
        ev = Evaluator()
        t = time.time()
        print(ev([0.45, 0.72, 0.255, 306, 0.30, 0.43, 1.0, 0.0, 1.0, 120.0, 27.5]), f"{time.time() - t:.1f} s")
        sys.exit(0)
    if "--summary" not in sys.argv:
        run(N)
    summarise(N)
