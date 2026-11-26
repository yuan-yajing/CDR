"""147 - The applications of script 103 on the pilot in the main dependence configuration t(0, sigma): the same
computations on the scenarios, marginal contributions and attainable-confidence results of script 142 (instead of
fig_results_compute.py and script 97 in G(0.9, sigma)).
Output: out/summary_147.txt
"""
import numpy as np
from scipy.stats import norm
import re

SUMMARY = "out/summary_147.txt"
BETA = 0.95
COST = 120.0
PRICES = (18.5, 185.0)


def main():
    Z = np.load("out/wu/fig_results_t.npz")
    st, M = Z["state"], len(Z["lat"])
    z90, zb = norm.ppf(0.90), norm.ppf(BETA)
    L = ["=" * 78, "147 — 第 5 章应用在试点上的数字（太平洋三州 1803 格点，均匀造林，SSP3-7.0，t copula 逐年 φ = 0 + σ）", "=" * 78, ""]

    # A
    acr = Z["acr_lo"] / 100
    L += [f"A　风险评级信用（每储存 1 单位可发的信用，β = {BETA}）与盈亏平衡价格（单位成本 {COST:.0f} USD/t）",
          f"  {'范围':8s} │ {'碳单位 f':>8s} {'冷却单位 f':>10s} {'ACR 净信用':>10s} │ {'期望损失（碳）':>12s} {'相关项（碳）':>11s} │ "
          f"{'盈亏平衡 USD（碳 f）':>18s} {'（ACR）':>8s}"]
    out = {}
    for unit in ("k", "c"):
        mu, mb = Z[f"mu_t0_{unit}"], Z[f"mb_t0_{unit}"]
        cov = (mb - mu) * zb / z90
        out[unit] = (1 - (mu + cov), mu, cov)
    fk, muk, covk = out["k"]
    fc = out["c"][0]
    for nm, mk in (("全部", np.ones(M, bool)), ("加州", st == 0), ("俄勒冈", st == 1), ("华盛顿", st == 2)):
        L.append(f"  {nm:8s} │ {np.median(fk[mk]):8.2f} {np.median(fc[mk]):10.2f} {np.median(1 - acr[mk]):10.2f} │ "
                 f"{np.median(muk[mk]):12.1%} {np.median(covk[mk]):11.1%} │ {COST / np.median(fk[mk]):18.0f} {COST / np.median(1 - acr[mk]):8.0f}")
    q = np.percentile(fk, [10, 90])
    L.append(f"  碳单位 f 的 10–90% 区间 [{q[0]:.2f}, {q[1]:.2f}]；f < 0.5 的格点 {np.mean(fk < 0.5):.0%}（加州 {np.mean(fk[st == 0] < 0.5):.0%}）")
    b = Z["betas"]
    k95 = int(np.argmin(np.abs(b - BETA)))
    r = Z["ratio100_t0"][k95]
    L.append(f"  组合层面（冷却单位）：Σ f / 格点数 = {fc.mean():.3f}；无逆转为 1、只扣期望损失为 {1 - out['c'][1].mean():.3f}；"
             f"α/α^risk = {1 / r:.3f}（相对期望交付，脚本 fig_results 的抽样）")
    L.append("")

    # B
    S97 = open("out/summary_142.txt", encoding="utf-8").read().splitlines()
    i0 = next(k for k, l in enumerate(S97) if l.startswith("H6"))
    names = {"全部格点": "全部 1803 格点", "只加州": "只加州", "加州北部半径 250 km": "加州北部 250 km", "加州北部半径 50 km": "加州北部 50 km"}
    L += ["B　第六条转让：在置信度 η 下保证中性所需的转让倍数 F(η)（每声明 1 单位需转让的单位数；— 表示不可达）",
          f"  {'范围':18s} {'相关':>4s} │ {'η_max':>6s} │ " + " ".join(f"{'η=' + str(e):>7s}" for e in (0.5, 0.6, 0.7, 0.75))]
    for l in S97[i0 + 2:]:
        if "│" not in l:
            break
        nm = l.split()[0]
        if nm not in names:
            continue
        v = [float(x) for x in re.findall(r"\d+\.\d+", l.split("│")[1])]
        for tag, em in (("独立", v[0]), ("相关", v[2])):
            rr = np.sqrt((1 - em) / em)
            cells = []
            for e in (0.5, 0.6, 0.7, 0.75):
                kr = np.sqrt(e / (1 - e)) * rr
                cells.append(f"{1 / (1 - kr):7.1f}" if kr < 1 else f"{'—':>7s}")
            L.append(f"  {names[nm]:18s} {tag:>4s} │ {em:6.3f} │ " + " ".join(cells))
    L.append("")

    # C
    full = M * float(Z["Afull"])
    rows = {}
    for tag in ("ind", "t0"):
        Lc = Z[f"Lk_{tag}"].astype(float) / full
        srt = np.sort(Lc)
        rows[tag] = dict(EL=Lc.mean(), q838=np.quantile(Lc, 1 - 0.162), q90=np.quantile(Lc, 0.90), q946=np.quantile(Lc, 1 - 0.054),
                         q995=np.quantile(Lc, 0.995), cvar=srt[int(0.95 * len(srt)):].mean(), L=Lc)
    L += ["C　保险与再保险（每单位发证的百年注销，碳单位）",
          f"  {'相关':10s} │ {'E[L]':>6s} {'Φ* c=.162':>9s} {'c=.10':>6s} {'c=.054':>7s} {'99.5%':>6s} {'CVaR.95':>7s} │ {'安全附加 Φ*−E[L]（c=.10）':>20s}"]
    for tag, nm in (("ind", "独立"), ("t0", "t, φ=0 + σ")):
        x = rows[tag]
        L.append(f"  {nm:10s} │ {x['EL']:6.1%} {x['q838']:9.1%} {x['q90']:6.1%} {x['q946']:7.1%} {x['q995']:6.1%} {x['cvar']:7.1%} │ {x['q90'] - x['EL']:20.1%}")
    ind, cor = rows["ind"], rows["t0"]
    L.append(f"  独立假设下的安全附加只有相关时的 {(ind['q90'] - ind['EL']) / (cor['q90'] - cor['EL']):.0%}；99.5% 分位的资本要求 "
             f"(q99.5 − E[L]) 为 {ind['q995'] - ind['EL']:.1%} 对 {cor['q995'] - cor['EL']:.1%}")
    L.append("  每单位发证的保费（USD）：" + "；".join(
        f"价格 {p:.1f}：公平 {cor['EL'] * p:.2f}，按 Φ*（c=.10）{cor['q90'] * p:.2f}" for p in PRICES))
    L += ["", f"  {'押金池':22s} │ {'池 / 发证':>9s} │ {'超出池的期望损失 E[(L−池)+]':>24s} │ {'被耗尽概率':>8s} │ "
              + " ".join(f"{'再保险价 USD @' + format(p, '.0f'):>14s}" for p in PRICES)]
    for nm, a in (("Verra v5.0（下限）", 0.122), ("ACR v2.0（水文 0%）", 0.224), ("ACR v2.0（水文 5%）", 0.263), ("框架 Φ*（c = 0.10）", cor["q90"])):
        for tag in ("t0",):
            Lc = rows[tag]["L"]
            ex = np.mean(np.maximum(Lc - a, 0))
            L.append(f"  {nm:22s} │ {a:9.1%} │ {ex:24.2%} │ {np.mean(Lc > a):8.0%} │ " + " ".join(f"{ex * p:14.2f}" for p in PRICES))
    L += ["", "读法",
          "  · f 是 Euler 分配：各格点的 f × 储量之和等于组合在置信度 β 下可保证交付的量（高斯近似）；f 越低，同样一吨储存能发的信用越少",
          "  · 盈亏平衡价格只是成本 / f，不含折现、维护成本与碳价路径，用来比较地点之间的相对门槛",
          "  · F(η) 用 Cantelli 界，偏保守；η_max 取脚本 142 的结果，其中基础框架的气候响应不确定性使无逆转时 η_max = 0.78",
          "  · 再保险价 = 协议押金池之外的期望损失 × 价格，即覆盖池外损失的公平保费；协议池低于期望损失，所以这部分不小"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
