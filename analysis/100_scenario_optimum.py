"""100 — 方案 §4.3 Scenario analysis：气候情景 × 相关设定下的最优部署（太平洋三州试点，脚本 90 的模型与求解）。

情景：SSP1-2.6、SSP3-7.0（主）、SSP5-8.5。火倍增因子 ISIMIP3b 三个情景都有；干旱倍增因子 SSP1-2.6、SSP5-8.5 直接用，
      SSP3-7.0 取 SSP2-4.5 与 SSP5-8.5 的几何平均（同 90）。共同倍增因子 σ（北美林地远期 log 标准差，脚本 86、87）：
      火 0.16 / 0.31 / 0.36，其他 0.25 / 0.44 / 0.45
相关：φ = 0 + σ、φ = 0.9 + σ（主）、φ = 1 + σ；跨机制 ρ_x = 0（主），最优部署另报 ρ_x = 0.49、1
抽样：三个情景用同一组标准正态（共同随机数），只换危险率与相关，差别不来自抽样
每组：均匀造林的指标；两措施最优（成本、各州份额、造林占冷却、α 比、押金）；φ = 0.9 + σ 另求只造林
稳健性：按 SSP3-7.0 设计的最优部署放到 SSP1-2.6、SSP5-8.5 下评估——中性约束是否仍满足、CVaR 相对该情景上限、成本相对该情景的最优
输出：out/summary_100.txt
"""
import time
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m90 = _load("m90", "90_plan_portfolio_west.py")
m88 = m90.m88
SUMMARY = "out/summary_100.txt"
m90.SIG_FIRE["ssp585"] = 0.36
m90.SIG_OTHER["ssp585"] = 0.45
_mo = m90.mult_other
m90.mult_other = lambda c, scen: m88.multipliers(c, "drought", "ssp585") if scen == "ssp585" else _mo(c, scen)
SCEN = (("SSP1-2.6", "ssp126"), ("SSP3-7.0", "ssp370"), ("SSP5-8.5", "ssp585"))
CORR = (("φ=0 + σ", 0.0), ("φ=0.9 + σ", 0.9), ("φ=1 + σ", 1.0))
t0 = time.time()


def log(*a):
    print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)


def cvar(La, b=m90.BETA):
    s = np.sort(La)
    return s[int(b * len(s)):].mean()


def row(nm, mt, extra=""):
    return (f"  {nm:34s} {mt['EL']:6.3f} {mt['cv']:6.3f} {mt['meff']:6.1f} │ {mt['r0.95']:5.2f} {mt['r0.99']:5.2f} │ "
            + " ".join(f"{mt[f'phi{k}']:5.2f}" for k in range(3)) + f" │ {mt['fshare']:5.0%} {extra}")


def main():
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.5, 0.8, 0.9, 1.0)}        # 与 90 同顺序
    log("换算表完成")
    models = {"ssp370": m90.Model("ssp370", 1.0)}
    for s in ("ssp126", "ssp585"):
        models[s] = m90.Model(s, 1.0)
        models[s].Gf, models[s].Go = models["ssp370"].Gf, models["ssp370"].Go           # 共同随机数
    M = models["ssp370"].M
    st = models["ssp370"].c["state"]
    HDR = (f"  {'情形':34s} {'E[L]/全额':>6s} {'CV':>6s} {'M_eff':>6s} │ {'α比.95':>5s} {'.99':>5s} │ "
           f"{'Φ*/E[L] c=.054/.10/.162':>17s} │ {'造林占冷却':>5s}")
    L = ["=" * 78, "100 — 气候情景 × 相关设定下的最优部署（太平洋三州，1803 格点，2021–2120）", "=" * 78]
    for nm, s in SCEN:
        md = models[s]
        fn, ff = m88.multipliers(md.c, "fire", s)
        on, of = m90.mult_other(md.c, s)
        L.append(f"{nm}：远期倍增因子中位 火 {np.median(ff):.2f}、其他 {np.median(of):.2f}；σ 火 {md.sig_f:.2f}、其他 {md.sig_o:.2f}；"
                 f"百年逆转概率中位 {np.median(md.p):.2f}（加州 {np.median(md.p[st == 0]):.2f}）；土壤碳冷却中位 {np.median(md.bs):.2f}")
    L.append("")
    res, opt = {}, {}
    for nm, s in SCEN:
        md = models[s]
        L += [f"── {nm}", HDR]
        for cn, phi in CORR:
            Cf, Co = md.corr(phi, True, tables)
            Ls = md.loss(Cf, Co)
            res[(s, phi)] = (Cf, Co, Ls)
            mu = m90.metrics(Ls, np.ones(M), np.zeros(M), md.binf, md.bs, md.p, Cf)
            L.append(row(f"均匀造林，{cn}", mu))
            r, cap = m90.optimise(md, Ls, m90.COST_IPCC, True)
            if not r["ok"]:
                L.append(f"  两措施最优，{cn}：求解失败 {r['status']}")
                continue
            mt = m90.metrics(Ls, r["uf"], r["us"], md.binf, md.bs, md.p, Cf)
            sh = "/".join(f"{r['uf'][st == k].sum() / r['uf'].sum():.0%}" for k in range(3))
            opt[(s, phi)] = (r, cap)
            L.append(row(f"两措施最优，{cn}", mt, f"成本 {r['cost']:.0f}，造林 CA/OR/WA {sh}，土壤碳单位 {r['us'].sum():.0f}"))
            log(nm, cn, f"成本 {r['cost']:.0f}")
        Cf, Co, Ls = res[(s, 0.9)]
        r, cap = m90.optimise(md, Ls, m90.COST_IPCC, False)
        if r["ok"]:
            mt = m90.metrics(Ls, r["uf"], r["us"], md.binf, md.bs, md.p, Cf)
            sh = "/".join(f"{r['uf'][st == k].sum() / r['uf'].sum():.0%}" for k in range(3))
            L.append(row("只造林最优，φ=0.9 + σ", mt, f"成本 {r['cost']:.0f}，造林 CA/OR/WA {sh}"))
        L.append("")

    # 跨机制相关（主情景）
    md = models["ssp370"]
    Cf, Co, _ = res[("ssp370", 0.9)]
    L += ["── 跨机制相关 ρ_x（SSP3-7.0，φ=0.9 + σ，两措施最优）", HDR]
    for rx in (0.49, 1.0):
        Lx = md.loss(Cf, Co, rho_x=rx)
        r, cap = m90.optimise(md, Lx, m90.COST_IPCC, True)
        if r["ok"]:
            mt = m90.metrics(Lx, r["uf"], r["us"], md.binf, md.bs, md.p, Cf)
            L.append(row(f"ρ_x = {rx}", mt, f"成本 {r['cost']:.0f}"))
    L.append("")

    # 稳健性：按 SSP3-7.0 设计，放到其他情景
    L += ["── 稳健性：按 SSP3-7.0（φ=0.9 + σ）设计的两措施最优部署，在其他情景下评估",
          f"  {'评估情景':10s} │ {'期望交付冷却 / 中性目标':>20s} │ {'CVaR_0.95 / 该情景上限':>20s} │ {'该情景最优的成本 / 设计成本':>22s}"]
    r0, _ = opt[("ssp370", 0.9)]
    for nm, s in SCEN:
        mds = models[s]
        _, _, Ls = res[(s, 0.9)]
        B_E = 0.25 * M * mds.binf
        deliv = r0["uf"] @ (mds.binf - Ls.mean(0)) + r0["us"] @ mds.bs
        cv = cvar(Ls @ r0["uf"])
        rs, caps = opt[(s, 0.9)]
        L.append(f"  {nm:10s} │ {deliv / B_E:20.3f} │ {cv / caps:20.2f} │ {rs['cost'] / r0['cost']:22.3f}")
    L += ["",
          "读法",
          "  · E[L]/全额 = 期望冷却损失 / 无逆转冷却；α比 = 交付冷却均值 / (1−β) 分位；Φ*/E[L] = 报童押金 / 期望损失",
          "  · 三个情景用同一组随机数，差别只来自危险率路径、σ 与土壤碳的干旱损耗",
          "  · 稳健性一节：中性比 < 1 表示按 SSP3-7.0 设计的部署在该情景下达不到中性目标；CVaR 比 > 1 表示突破该情景的风险上限"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
