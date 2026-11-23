"""88 — 真实数据上的组合算例：美国太平洋三州（加州、俄勒冈、华盛顿）林地，百年核算期。

回答 H1（相关使总风险高于独立假设）、H2（分散化有地板，取决于覆盖范围）、H4（风险调整补偿比）、
H5（押金依组合的空间结构而定）。替换 rem:beta-floor 等处的合成算例。

设定（选择记入待定清单）
  候选格点   1/6°（约 16 km）林地格点（GFC 2000 树冠 > 10%），格点中心在三州内：1,803 个
  当前危险率 GFC × GFW 自然扰动（野火 + 其他自然），2001–2022 年均占树冠比例（脚本 58/59）；
             向本州均值收缩：r' = (22 r + 5 r̄_州) / 27，避免记录内恰好未受灾的格点被当作零风险
  气候响应   危险率 h(t) = r'·m(t)，m 取 ISIMIP3b 火灾倍增因子（脚本 86，林地格点 27 组中位）：
             2021–2050 年取近期值，2085 年取远期值，其间线性，之后保持；敏感性：换成干旱倍增因子（脚本 87）
             情景 SSP3-7.0（主）、SSP1-2.6（低）；核算期 2021–2120 共 100 年
  逆转时间   百年逆转概率 p = 1 − exp(−Σ h)；高斯 copula 作用在逆转时间上（方案定义 2）：
             V = Φ(−Z)，T = 首个使累积危险率 ≥ −ln(1 − V) 的年份
  冷却损失   Δ(T) = Ψ(T_H − T)（脚本 28 的 delta_cool），每单位部署无逆转时交付 Ψ(T_H)
  相关       年度潜在相关：北美潜在两尺度拟合（67：a1 0.740，ℓ1 11.6 km，a2 0.260，ℓ2 385 km）
             百年尺度 ρ_H = ρ_C(σ) + (1 − ρ_C)·g(ρ_a; φ)（rem:horizon-scale，脚本 83 的构造，表在本脚本内按更宽的 p 重算）
             五档：独立；φ = 0；φ = 0 + σ；φ = 0.9 + σ；φ = 1（年度相关直接当百年相关，方案此前的做法）
             σ = 北美林地火灾倍增因子的 log 标准差（脚本 86，SSP3-7.0 远期 0.31；SSP1-2.6 远期 0.16）
  组合       与 66 相同：min Σ u²/2 s.t. 中性 Σ u·Ψ(T_H) ≥ B_E = 0.25·M·Ψ(T_H)，CVaR_0.95 ≤ 1.2 × 最小可达值，0 ≤ u ≤ 1；K = 3000 情景
输出：out/summary_88.txt
"""
import importlib.util as ilu
import numpy as np
import pyogrio
import shapely
from scipy.stats import norm


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m59 = _load("m59", "59_global_correlation.py")
m66 = _load("m66", "66_two_scale_portfolio.py")

if __import__("os").environ.get("PSI_FEEDBACK", "1") != "0":    # 与基础论文默认气候模型同口径（含碳—气候反馈）
    __import__("psi_feedback").patch(m66)
m83 = _load("m83", "83_horizon_transfer.py")
SUMMARY = "out/summary_88.txt"
STATES = ("CA", "OR", "WA")
H, K, BETA = 100, 3000, 0.95
ANNUAL = dict(a1=0.740, l1=11.6, a2=0.260, l2=385.0)
SIGMA = {"ssp370": 0.31, "ssp126": 0.16, "ssp245": 0.43}
PG = np.array([0.03, 0.06, 0.1, 0.2, 0.3, 0.45, 0.6, 0.75, 0.88, 0.95])
RA = np.array([0.0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.45, 0.6, 0.8, 0.95, 1.0])
rng = np.random.default_rng(88)


def cells():
    rate, lat, lon, bio, forest, area = m59.load(2)
    meta, _, wkb, fields = pyogrio.raw.read("../protocols/inputs/census/cb_2023_us_county_500k.shp", columns=["STUSPS"])
    st, geoms = fields[0], shapely.from_wkb(wkb)
    la2, lo2 = np.repeat(lat[:, None], len(lon), 1), np.repeat(lon[None, :], len(lat), 0)
    box = (lo2 > -125) & (lo2 < -114) & (la2 > 32) & (la2 < 49.5)
    state = np.full(la2.shape, -1)
    for k, s in enumerate(STATES):
        u = shapely.union_all(geoms[st == s])
        mk = np.zeros_like(box)
        mk[box] = shapely.contains_xy(u, lo2[box], la2[box])
        state[mk] = k
    sel = forest & (state >= 0)
    r = rate[:, sel]
    ok = np.isfinite(r).all(0)
    r, la, lo, stc = r[:, ok], la2[sel][ok], lo2[sel][ok], state[sel][ok]
    rm = r.mean(0)
    sm = np.array([rm[stc == k].mean() for k in range(len(STATES))])
    T = r.shape[0]
    rs = (T * rm + 5 * sm[stc]) / (T + 5)
    return dict(lat=la, lon=lo, state=stc, r=rs, r_raw=rm, M=len(la))


def multipliers(c, kind, scen):
    """逐格点 (近期, 远期) 倍增因子与 log 标准差。kind = fire（脚本 86，0.5°）或 drought（脚本 87，1°）。"""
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
        for k in range(len(STATES)):
            mk = c["state"] == k
            v[mk & ~np.isfinite(v)] = np.nanmedian(v[mk])
        out.append(v)
    return out


def hazard_path(c, m_near, m_far):
    yrs = 2021 + np.arange(H)
    m = np.stack([np.interp(yrs, [2011, 2035, 2085], [1.0, a, b]) for a, b in zip(m_near, m_far)], 1)  # (H, M)
    h = np.minimum(c["r"][None] * m, 0.99)
    Hc = np.cumsum(-np.log1p(-h), 0)
    return Hc, 1 - np.exp(-Hc[-1])


def gc_dist(la, lo):
    P = m59.xyz(la, lo)
    return 2 * 6371 * np.arcsin(np.clip(np.sqrt(np.maximum(2 - 2 * P @ P.T, 0)) / 2, 0, 1))


def transfer_table(phi):
    """g(ρ_a; φ) 在 RA × PG 上（两格点同概率）。"""
    if phi >= 1:
        return np.repeat(RA[:, None], len(PG), 1)
    Q = m83.max_quantile_fn(phi, rng)
    T = np.empty((len(RA), len(PG)))
    for b, ra in enumerate(RA):
        if ra in (0.0, 1.0):
            T[b] = ra
            continue
        Mx = m83.ar1_max(phi, 60_000, rng, rho=ra)
        for c, p in enumerate(PG):
            z = Q(1 - p)
            T[b, c] = m83.latent_from_joint(np.mean((Mx[0] > z) & (Mx[1] > z)), p, p)
    return T


def horizon_corr(D, p, phi, sigma, tables):
    ra = ANNUAL["a1"] * np.exp(-D / ANNUAL["l1"]) + ANNUAL["a2"] * np.exp(-D / ANNUAL["l2"])
    pp = np.clip((p[:, None] + p[None, :]) / 2, PG[0], PG[-1])
    Tb = tables[phi]
    j = np.clip(np.searchsorted(PG, pp) - 1, 0, len(PG) - 2)
    w = (pp - PG[j]) / (PG[j + 1] - PG[j])
    g0 = np.empty_like(ra)
    for jj in range(len(PG) - 1):
        mk = j == jj
        if mk.any():
            a = np.interp(ra[mk], RA, Tb[:, jj])
            b = np.interp(ra[mk], RA, Tb[:, jj + 1])
            g0[mk] = (1 - w[mk]) * a + w[mk] * b
    if sigma > 0:
        rc = np.empty((len(PG), len(PG)))
        for a in range(len(PG)):
            for b in range(a, len(PG)):
                rc[a, b] = rc[b, a] = m83.common_factor(sigma, PG[a], PG[b])[0]
        from scipy.interpolate import RegularGridInterpolator
        f = RegularGridInterpolator((PG, PG), rc)
        pc = np.clip(p, PG[0], PG[-1])
        RC = f(np.stack(np.meshgrid(pc, pc, indexing="ij"), -1).reshape(-1, 2)).reshape(len(p), len(p))
    else:
        RC = 0.0
    C = RC + (1 - RC) * g0
    np.fill_diagonal(C, 1.0)
    return C


def sample_losses(C, Hc, G, psiH):
    """(K, M) 冷却损失：Z ~ N(0, C)，W = Φ(−Z)，T = 首个 Hc ≥ −ln W 的年份。"""
    Z = (m66_chol(C) @ G).T
    LW = -np.log(norm.cdf(-Z))
    loss = np.zeros_like(Z)
    for i in range(Z.shape[1]):
        T = np.searchsorted(Hc[:, i], LW[:, i])
        hit = T < H
        loss[hit, i] = m66.delta_cool(T[hit] + 0.5, float(H))
    return loss


def m66_chol(C):
    w, V = np.linalg.eigh(C)
    return V * np.sqrt(np.clip(w, 1e-10, None))


def metrics(loss, u, psiH, p, C):
    full = float(u.sum() * psiH)
    La = loss @ u
    dl = full - La
    w = u * p
    return dict(EL=La.mean() / full, cv=La.std() / La.mean(),
                **{f"r{b}": dl.mean() / np.quantile(dl, 1 - b) for b in (0.5, 0.9, 0.95, 0.99)},
                phi10=np.quantile(La, 0.90) / La.mean(), phi05=np.quantile(La, 0.95) / La.mean(),
                meff=w.sum() ** 2 / (w @ C @ w))


def euler(loss, u, c=0.10, band=0.025):
    """押金（1 − c 分位）的 Euler 分配：分位附近情景中各格点的平均损失 / 各格点的期望损失。"""
    La = loss @ u
    q = np.quantile(La, [1 - c - band, 1 - c + band])
    s = (La >= q[0]) & (La <= q[1])
    return (loss[s] * u).mean(0) / np.maximum((loss * u).mean(0), 1e-12)


def solve(loss, psiH, M):
    b = np.full(M, psiH)
    cap = np.ones(M)
    B_E = 0.25 * M * psiH
    mc = m66.min_cvar_lp(loss, b, cap, B_E, BETA)
    r = m66.solve_osqp(loss, b, np.ones(M), cap, B_E, BETA, 1.2 * mc["cvar"])
    return r


def main():
    c = cells()
    M = c["M"]
    psiH = float(m66.Psi(float(H)))
    D = gc_dist(c["lat"], c["lon"])
    G = rng.standard_normal((M, K))
    tables = {0.0: transfer_table(0.0), 0.9: transfer_table(0.9), 1.0: transfer_table(1.0)}
    print("换算表完成", flush=True)
    L = ["=" * 78, "88 — 真实数据组合：美国太平洋三州林地（1/6°），核算期 2021–2120", "=" * 78,
         f"候选格点 {M} 个（" + "，".join(f"{s} {int((c['state'] == k).sum())}" for k, s in enumerate(STATES)) + "）",
         f"当前年危险率（收缩后）中位 {np.median(c['r']) * 100:.2f}%，" + "，".join(
             f"{s} {np.median(c['r'][c['state'] == k]) * 100:.2f}%" for k, s in enumerate(STATES)), ""]
    runs = []
    for scen, kind in (("ssp370", "fire"), ("ssp126", "fire"), ("ssp245", "drought")):
        mn, mf = multipliers(c, kind, scen)
        Hc, p = hazard_path(c, mn, mf)
        sg = SIGMA.get(scen, 0.31)
        L.append(f"{scen}（{'ISIMIP3b 火灾' if kind == 'fire' else 'CMIP6 干旱'}倍增因子）：近期中位 {np.median(mn):.2f}，远期中位 {np.median(mf):.2f}；"
                 f"百年逆转概率中位 {np.median(p):.2f}（" + "，".join(f"{s} {np.median(p[c['state'] == k]):.2f}" for k, s in enumerate(STATES)) + "）")
        cases = [("独立", None, 0.0), ("φ=0", 0.0, 0.0), (f"φ=0 + σ={sg}", 0.0, sg), (f"φ=0.9 + σ={sg}", 0.9, sg),
                 ("φ=1（年度相关当百年）", 1.0, 0.0), (f"φ=1 + σ={sg}", 1.0, sg)] if scen == "ssp370" else \
                [(f"φ=0.9 + σ={sg}", 0.9, sg)]
        for nm, phi, s in cases:
            C = np.eye(M) if phi is None else horizon_corr(D, p, phi, s, tables)
            loss = sample_losses(C, Hc, G, psiH)
            uni = metrics(loss, np.ones(M), psiH, p, C)
            r = solve(loss, psiH, M)
            opt = metrics(loss, r["u"], psiH, p, C) if r["ok"] else None
            share = [r["u"][c["state"] == k].sum() / r["u"].sum() for k in range(len(STATES))] if r["ok"] else [np.nan] * 3
            eu = euler(loss, np.ones(M))
            runs.append(dict(scen=scen, kind=kind, case=nm, rho=float(C[~np.eye(M, dtype=bool)].mean()), uni=uni, opt=opt,
                             status=r["status"], share=share, euler=[np.median(eu[c["state"] == k]) for k in range(len(STATES))],
                             loss=loss if (scen == "ssp370" and nm.startswith("φ=0.9")) else None, p=p, C=C if nm.startswith("φ=0.9") and scen == "ssp370" else None))
            print(f"  {scen} {nm}: 平均ρ {runs[-1]['rho']:.3f} 均匀 β.95 {uni['r0.95']:.2f} Φ* {uni['phi10']:.2f} M_eff {uni['meff']:.1f} │ 最优 {r['status']}", flush=True)

    L += ["", "一　均匀部署（全部 1,803 个格点各 1 单位）：H1、H4、H5",
          f"  {'情景':7s} {'相关':24s} {'平均ρ_H':>7s} {'E[L]/全额':>9s} {'损失CV':>7s} {'M_eff':>6s} │ {'α比 β=.50':>9s} {'.90':>5s} {'.95':>5s} {'.99':>5s} │ {'Φ*/E[L] .10':>11s} {'.05':>5s}"]
    for x in runs:
        u = x["uni"]
        L.append(f"  {x['scen']:7s} {x['case']:24s} {x['rho']:7.3f} {u['EL']:9.3f} {u['cv']:7.3f} {u['meff']:6.1f} │ {u['r0.5']:9.2f} {u['r0.9']:5.2f}"
                 f" {u['r0.95']:5.2f} {u['r0.99']:5.2f} │ {u['phi10']:11.2f} {u['phi05']:5.2f}")
    ind = runs[0]["uni"]["cv"]
    L += [f"  H1：总损失的标准差相对独立假设的倍数 = 损失CV / {ind:.3f}（独立）："
          + "，".join(f"{x['case']} ×{x['uni']['cv'] / ind:.1f}" for x in runs if x["scen"] == "ssp370"), ""]
    L += ["二　最优部署（CVaR_0.95 ≤ 1.2 × 最小可达值，中性约束 25%）",
          f"  {'情景':7s} {'相关':24s} {'状态':>8s} {'α比 β=.95':>9s} {'Φ*/E[L]':>8s} {'M_eff':>6s} │ 部署占比 " + " / ".join(STATES)]
    for x in runs:
        o = x["opt"]
        if o is None:
            L.append(f"  {x['scen']:7s} {x['case']:24s} {x['status']:>8s}")
            continue
        L.append(f"  {x['scen']:7s} {x['case']:24s} {x['status']:>8s} {o['r0.95']:9.2f} {o['phi10']:8.2f} {o['meff']:6.1f} │ "
                 + " / ".join(f"{v:.0%}" for v in x["share"]))
    L.append(f"  （格点数占比 {' / '.join(f'{np.mean(c['state'] == k):.0%}' for k in range(len(STATES)))}）")
    L += ["", "三　H5：均匀部署下押金（90% 分位）的 Euler 分配 / 各格点期望损失，按州中位（> 1 表示该州在尾部情景中贡献更多）"]
    for x in runs:
        L.append(f"  {x['scen']:7s} {x['case']:24s} " + "  ".join(f"{s} {v:.2f}" for s, v in zip(STATES, x["euler"])))
    L.append("")

    # 四　H2：足迹地板
    x = [r for r in runs if r["loss"] is not None][0]
    loss, C, p = x["loss"], x["C"], x["p"]
    P = m59.xyz(c["lat"], c["lon"])
    L += [f"四　H2：覆盖范围（以 20 个随机格点为中心、半径 D 内均匀部署；ssp370，{x['case']}）",
          f"  {'D km':>6s} {'格点数':>6s} {'M_eff':>6s} {'1/平均ρ_H':>9s} {'α比 β=.95':>9s} {'Φ*/E[L] .10':>11s}"]
    cen = rng.choice(c["M"], 20, replace=False)
    for Dk in (50, 100, 250, 500, 1000):
        rows = []
        for i0 in cen:
            mk = D[i0] <= Dk
            if mk.sum() < 5:
                continue
            u = mk.astype(float)
            mt = metrics(loss, u, psiH, p, C)
            sub = C[np.ix_(mk, mk)]
            rows.append((mk.sum(), mt["meff"], 1 / sub[~np.eye(mk.sum(), dtype=bool)].mean(), mt["r0.95"], mt["phi10"]))
        a = np.median(np.array(rows), 0)
        L.append(f"  {Dk:6d} {a[0]:6.0f} {a[1]:6.1f} {a[2]:9.1f} {a[3]:9.2f} {a[4]:11.2f}")
    L += ["",
          "读法",
          "  · α比 = 交付冷却均值 / 其 (1−β) 分位数（方案 eq:risk-adjusted-alpha 的 α^risk/α）；Φ*/E[L] = 报童押金 / 期望损失",
          "  · 「独立」与「φ = 1」是两个极端；φ = 0 与 φ = 0.9 加 σ 是 rem:horizon-scale 的主口径",
          "  · 危险率来自 GFC × GFW（只计林冠全失）；倍增因子是火灾的（主）或干旱的（敏感性），二者未按扰动类别分开施加",
          "  · Δ(T) = Ψ(T_H − T) 沿用脚本 28 的口径（永久储存）；成本取均一，选择只由风险驱动"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
