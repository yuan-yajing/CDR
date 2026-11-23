"""112 — 基础框架的六种措施全部进入试点组合（太平洋三州，SSP3-7.0，危险率 Cox + LANDFIRE 下限，φ = 0.9 + σ 为主）。

措施与储存（基础论文 scripts/scenarios.py）
  造林      逐格点，逐步吸收 τ_g = 28 年，逆转由火与其他扰动的空间危险率决定（同脚本 90）
  土壤碳    逐格点，指数释放 τ = 25 年，干旱加速释放（θ = 1），无逆转事件（同脚本 90）
  生物炭    不分地点，指数释放 τ = 350 年
  木材产品  不分地点，延迟释放 τ = 55 年：b = Ψ(T) − Ψ(T − 55)
  BECCS     不分地点，永久：b = Ψ(T)
  DACCS     不分地点，永久：b = Ψ(T)
  后四种没有空间逆转机制（生物炭、木材产品的释放已在储存曲线里，地质封存的泄漏忽略），只交付确定的冷却，不进 CVaR
成本（USD/t，峰值储量）：IPCC AR6 第 12 章区间中点——造林 120、土壤碳 27.5、生物炭 177.5（10–345）、BECCS 207.5（15–400）、
      DACCS 200（100–300）；木材产品第 12 章无区间，用基础论文的 60。敏感性：基础论文成本 30 / 45 / 110 / 60 / 150 / 400
容量：造林、土壤碳每格点 1 单位（共 1803）；后四种按基础论文全球上限与造林上限之比换算（生物炭 0.6、木材 0.4、BECCS 0.5、DACCS 0.3
      × 1803 单位）；敏感性 × 0.5 与 × 2
成本函数同基础论文：C = c·r·(u/r)^γ/γ，r = 容量之半，γ = 1.6
约束同试点：期望交付冷却 ≥ 0.25 × 全部造林 b∞；CVaR_0.95（造林损失）≤ 1.2 × 只造林的最小可达值
对照：两措施（试点现用）；六措施；六措施但没有逆转风险（风险从问题中去掉）
输出：out/summary_112.txt
"""
import importlib.util as ilu
import numpy as np
from scipy.cluster.vq import kmeans2


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
m96 = _load("m96", "96_decomposition.py")
SUMMARY = "out/summary_112.txt"
H = m90.H
EXTRA = ("biochar", "wood", "beccs", "daccs")
LAB = {"forest": "造林", "soil": "土壤碳", "biochar": "生物炭", "wood": "木材产品", "beccs": "BECCS", "daccs": "DACCS"}
COST_IPCC = dict(forest=120.0, soil=27.5, biochar=177.5, wood=60.0, beccs=207.5, daccs=200.0)
COST_BASE = dict(forest=30.0, soil=45.0, biochar=110.0, wood=60.0, beccs=150.0, daccs=400.0)
CAPREL = dict(biochar=0.6, wood=0.4, beccs=0.5, daccs=0.3)


def cooling_extra():
    Psi = m90.Psi
    k = 1 / 350.0
    ts = np.arange(H) + 0.5
    bio = Psi(H) - sum(Psi(H - t) * k * np.exp(-k * t) for t in ts)
    return dict(biochar=bio, wood=Psi(H) - Psi(H - 55.0), beccs=Psi(H), daccs=Psi(H))


def solve(md, L, cost, capmul=1.0, extra=True, risk=True, labels=None, cap_frac=None):
    M = md.M
    bx = cooling_extra()
    caps = {k: CAPREL[k] * M * capmul for k in EXTRA}
    bf = md.binf - L.mean(0) if risk else np.full(M, md.binf)
    Lr = L if risk else np.zeros_like(L)
    cols_b = [bf, md.bs]
    cols_c = [np.full(M, cost["forest"]), np.full(M, cost["soil"])]
    labs = [labels, labels]
    if extra:
        for j, k in enumerate(EXTRA):
            cols_b.append(np.array([bx[k] * caps[k]]))
            cols_c.append(np.array([cost[k] * caps[k]]))
            labs.append(np.array([labels.max() + 1 + j]))
    b = np.concatenate(cols_b)
    cvec = np.concatenate(cols_c)
    lab = np.concatenate(labs)
    n = len(b)
    Lmat = np.zeros((L.shape[0], n))
    Lmat[:, :M] = Lr
    B_E = 0.25 * M * md.binf
    cap = 1.2 * m90.min_cvar(L, md.binf - L.mean(0), md.bs, B_E, both=False) if risk else 1e12
    if cap_frac is not None:
        cap = cap_frac * B_E                                        # 绝对上限：中性目标的一定比例
    dec = m96.decompose(Lmat, b, cvec, B_E, cap, lab)
    if not dec["ok"] or dec["slack"] > 1e-6:
        return None
    u = dec["u"]
    out = dict(cost=dec["cost"], uf=u[:M], us=u[M:2 * M])
    share = {"forest": u[:M] @ bf, "soil": u[M:2 * M] @ md.bs}
    if extra:
        for j, k in enumerate(EXTRA):
            out[k] = u[2 * M + j]
            share[k] = u[2 * M + j] * b[2 * M + j]
    tot = sum(share.values())
    out["share"] = {k: v / tot for k, v in share.items()}
    La = L @ u[:M]
    full = u[:M].sum() * md.binf + u[M:2 * M] @ md.bs + sum(out.get(k, 0) * b[2 * M + j] for j, k in enumerate(EXTRA) if extra)
    D = full - La
    out.update(EL=La.mean() / full, r95=D.mean() / np.quantile(D, 0.05), r99=D.mean() / np.quantile(D, 0.01),
               buf=np.quantile(La, 0.90) / max(La.mean(), 1e-12), buf_full=np.quantile(La, 0.90) / full,
               ca=u[:M][md.c["state"] == 0].sum() / max(u[:M].sum(), 1e-9), cvar_cap=cap)
    return out


def row(nm, r):
    if r is None:
        return f"  {nm:34s} 求解失败"
    sh = " ".join(f"{r['share'].get(k, 0):6.0%}" for k in ("forest", "soil") + EXTRA)
    return (f"  {nm:34s} │ {r['cost']:8.0f} │ {sh} │ {r['EL']:6.3f} {r['r95']:6.2f} {r['buf']:6.2f} {r['buf_full']:7.1%} │ {r['ca']:5.0%}")


def main():
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}
    md = m90.Model("ssp370", 1.0)
    xy = np.c_[md.c["lat"], md.c["lon"] * np.cos(np.deg2rad(md.c["lat"]))]
    _, lab = kmeans2(xy, 12, minit="++", seed=96)
    bx = cooling_extra()
    L = ["=" * 78, "112 — 基础框架六种措施进入试点组合（太平洋三州，SSP3-7.0，危险率 Cox + LANDFIRE 下限）", "=" * 78,
         "每单位峰值储量的百年冷却：造林 b∞ %.2f，土壤碳中位 %.2f，生物炭 %.2f，木材产品 %.2f，BECCS / DACCS %.2f"
         % (md.binf, np.median(md.bs), bx["biochar"], bx["wood"], bx["beccs"]),
         "容量（单位）：造林、土壤碳各 %d；" % md.M + "，".join(f"{LAB[k]} {CAPREL[k] * md.M:.0f}" for k in EXTRA), "",
         f"  {'情形':34s} │ {'成本':>8s} │ " + " ".join(f"{LAB[k]:>6s}" for k in ("forest", "soil") + EXTRA)
         + f" │ {'E[L]/全额':>6s} {'α比.95':>6s} {'Φ*/E[L]':>6s} {'押金/全额':>7s} │ {'加州':>5s}",
         f"  {'':34s} │ {'':8s} │ {'各措施占交付冷却':^47s} │"]
    res = {}
    for cn, phi in (("φ=0 + σ", 0.0), ("φ=0.9 + σ", 0.9), ("φ=1 + σ", 1.0)):
        Cf, Co = md.corr(phi, True, tables)
        Ls = md.loss(Cf, Co)
        res[cn] = Ls
        for nm, kw in ((f"两措施，{cn}", dict(extra=False)), (f"六措施，{cn}", dict(extra=True))):
            r = solve(md, Ls, COST_IPCC, labels=lab, **kw)
            L.append(row(nm, r))
            print(L[-1], flush=True)
    Ls = res["φ=0.9 + σ"]
    L.append("")
    for nm, kw in (("六措施，没有逆转风险", dict(risk=False)), ("六措施，基础论文成本", dict(cost=COST_BASE)),
                   ("两措施，基础论文成本", dict(cost=COST_BASE, extra=False)),
                   ("六措施，后四种容量 × 0.5", dict(capmul=0.5)), ("六措施，后四种容量 × 2", dict(capmul=2.0))):
        cost = kw.pop("cost", COST_IPCC)
        r = solve(md, Ls, cost, labels=lab, **kw)
        L.append(row(nm + "（φ=0.9 + σ）", r))
        print(L[-1], flush=True)
    L += ["", "  CVaR 上限改为中性目标的固定比例（试点的 1.2 × 只造林最小值约为目标的 60%，在六措施组合里不起作用）"]
    for q in (0.20, 0.10, 0.05, 0.02):
        for nm, ex in ((f"两措施，CVaR ≤ {q:.0%} 目标", False), (f"六措施，CVaR ≤ {q:.0%} 目标", True)):
            r = solve(md, Ls, COST_IPCC, labels=lab, extra=ex, cap_frac=q)
            L.append(row(nm, r))
            print(L[-1], flush=True)
    L += ["", "读法",
          "  · 份额 = 各措施在期望交付冷却中的份额；E[L]/全额 = 期望冷却损失占无逆转冷却；α比与押金按全组合计（只有造林有逆转损失）",
          "  · 后四种没有空间逆转机制，所以逆转风险只通过造林进入：风险越大，最优组合越多地换成耐久措施",
          "  · 「没有逆转风险」一行去掉造林的逆转损失与 CVaR 约束，是风险对组合构成影响的参照",
          "  · 六措施时试点的 CVaR 上限（1.2 × 只造林的最小可达值）不起作用，造林份额的下降来自中性约束按期望交付计：逆转概率约 0.5 的造林，每单位期望交付只有约一半"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
