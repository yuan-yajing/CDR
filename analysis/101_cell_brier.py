"""101 — 方案 §4.6「Out-of-sample prediction」与第七级检验：格点层面的逆转概率预测，2001–2015 拟合、2016–2022 检验。

格点：太平洋三州试点的 1803 个 1/6° 林地格点（脚本 90）
事件：当年火 + 其他自然扰动损失 ≥ 树冠 1%（与相关估计同一事件定义）；另报 7 年窗口内至少一次事件
预测（都只用 2001–2015）
  气候态（参照）：全部格点的训练期事件频率
  框架边际危险率：格点训练期频率向州均值收缩，(n·f + k·f_州)/(n + k)，k = 5（同试点）
  框架 + 近期气候倍增因子：上一项按 2019 年的倍增路径放大火的部分（ISIMIP3b SSP3-7.0，2011 年为 1、2035 年为近期值，线性插值）
  ACR v2.0 逐格点押金率（脚本 93；WHP 2023、NIDRM 2012、水文 0%）：
    (a) 当作百年逆转概率换算成年概率 1 − (1 − r)^{1/100}
    (b) 在训练期上做 logistic 标定（给协议评级最有利的读法：只保留其排序信息）
  Verra v5.0：几乎所有格点都是下限 12%，标定后等于气候态，不单列
指标：Brier、相对气候态的 Brier 技巧、AUC；另分训练 / 检验期的基础发生率（GFC 2015 年起检测算法变化）
输出：out/summary_101.txt
"""
import importlib.util as ilu
import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_101.txt"
THR, K_SHRINK, SPLIT = 0.01, 5, 2015


def auc(p, y):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def logistic_fit(x, y):
    X = np.c_[np.ones_like(x), x]
    def nll(b):
        z = X @ b
        return np.sum(np.logaddexp(0, z) - y * z)
    b = minimize(nll, np.zeros(2), method="BFGS").x
    return lambda xn: 1 / (1 + np.exp(-(b[0] + b[1] * xn)))


def main():
    m90 = _load("m90", "90_plan_portfolio_west.py")
    m88 = m90.m88
    c = m88.cells()
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    yrs = z["years"]
    i = np.rint((z["lat"][0] - c["lat"]) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((c["lon"] - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    fire, other = np.nan_to_num(z["fire"][:, i, j]), np.nan_to_num(z["other"][:, i, j])
    ev = (fire + other) >= THR                                                  # (年, 格点)
    evf = fire >= THR
    tr, te = yrs <= SPLIT, yrs > SPLIT
    st, M = c["state"], c["M"]
    Fz = np.load("out/wu/fig_results.npz")
    assert np.allclose(Fz["lat"], c["lat"]) and np.allclose(Fz["lon"], c["lon"])
    acr = Fz["acr_lo"] / 100

    ntr = tr.sum()
    f_cell = ev[tr].mean(0)
    f_state = np.array([f_cell[st == k].mean() for k in range(3)])
    p_frame = (ntr * f_cell + K_SHRINK * f_state[st]) / (ntr + K_SHRINK)
    share_f = np.where(ev[tr].sum(0) > 0, (evf[tr] & ev[tr]).sum(0) / np.maximum(ev[tr].sum(0), 1), 0.5)
    fn, _ = m88.multipliers(c, "fire", "ssp370")
    mf = 1 + (fn - 1) * (2019 - 2011) / (2035 - 2011)
    p_frame_m = 1 - (1 - p_frame) ** (1 + share_f * (mf - 1))
    p_clim = np.full(M, ev[tr].mean())
    m105 = _load("m105", "105_cox_pilot.py")
    p_cox = m105.freq_prob("ev_any1", SPLIT, "clim")
    p_acr_a = 1 - (1 - acr) ** (1 / 100)
    cal = logistic_fit(np.repeat(acr[None], ntr, 0).ravel(), ev[tr].ravel().astype(float))
    p_acr_b = cal(acr)

    yt = ev[te].astype(float)
    nte = te.sum()
    y7 = ev[te].any(0).astype(float)
    preds = {"气候态（参照）": p_clim, "框架：收缩后的格点频率": p_frame, "框架 + 近期火倍增因子": p_frame_m,
             "框架：Cox 模型（脚本 105，试点现用）": p_cox, "ACR 押金率当作百年概率": p_acr_a, "ACR 押金率，训练期 logistic 标定": p_acr_b}
    b0 = np.mean((p_clim[None] - yt) ** 2)
    b07 = np.mean((1 - (1 - p_clim) ** nte - y7) ** 2)
    L = ["=" * 78, f"101 — 格点层面的样本外逆转预测：{yrs[tr][0]}–{SPLIT} 拟合，{SPLIT + 1}–{yrs[-1]} 检验（太平洋三州 {M} 格点）", "=" * 78,
         f"事件：当年火 + 其他自然扰动 ≥ 树冠 {THR:.0%}；训练期发生率 {ev[tr].mean():.4f}，检验期 {ev[te].mean():.4f}"
         f"（比值 {ev[te].mean() / ev[tr].mean():.2f}；GFC 2015 年起检测算法变化，检验期偏高的一部分可能来自这里）",
         f"7 年窗口（{SPLIT + 1}–{yrs[-1]}）内至少一次事件的格点比例 {y7.mean():.3f}", "",
         f"  {'预测':30s} │ {'年度 Brier':>10s} {'技巧':>7s} {'AUC':>6s} │ {'7 年 Brier':>10s} {'技巧':>7s} {'AUC':>6s} │ {'预测均值':>8s}"]
    for nm, p in preds.items():
        bs = np.mean((p[None] - yt) ** 2)
        p7 = 1 - (1 - p) ** nte
        bs7 = np.mean((p7 - y7) ** 2)
        a1 = auc(np.repeat(p[None], nte, 0).ravel(), yt.ravel()) if p.std() > 0 else 0.5
        a7 = auc(p7, y7) if p.std() > 0 else 0.5
        L.append(f"  {nm:30s} │ {bs:10.5f} {1 - bs / b0:+7.3f} {a1:6.3f} │ {bs7:10.4f} {1 - bs7 / b07:+7.3f} {a7:6.3f} │ {p.mean():8.4f}")
    L.append("")
    L.append("  按州（年度 Brier 技巧：框架 / ACR 标定）")
    for k, nmz in enumerate(("加州", "俄勒冈", "华盛顿")):
        mk = st == k
        b0k = np.mean((p_clim[None, mk] - yt[:, mk]) ** 2)
        bf = np.mean((p_frame[None, mk] - yt[:, mk]) ** 2)
        ba = np.mean((p_acr_b[None, mk] - yt[:, mk]) ** 2)
        L.append(f"    {nmz}：检验期发生率 {yt[:, mk].mean():.4f}；技巧 {1 - bf / b0k:+.3f} / {1 - ba / b0k:+.3f}")
    rel = []
    q = np.quantile(p_frame, np.linspace(0, 1, 6))
    for a, b in zip(q[:-1], q[1:]):
        mk = (p_frame >= a) & (p_frame <= b)
        rel.append(f"{p_frame[mk].mean():.3f}→{yt[:, mk].mean():.3f}")
    L += ["", "  框架预测的可靠性（按预测五分位：预测均值 → 检验期实际频率）：" + "，".join(rel),
          f"  ACR 押金率与训练期格点频率的秩相关 {np.corrcoef(rankdata(acr), rankdata(f_cell))[0, 1]:.2f}",
          "", "读法",
          "  · 技巧 = 1 − Brier / 气候态 Brier；> 0 表示优于只预测训练期平均发生率",
          "  · ACR 标定一行是给协议评级最有利的读法：标定只保留评级的排序信息，并用训练期把尺度调到实际发生率",
          "  · 第七级的判据是框架的 Brier 低于协议；这一检验只涉及边际危险率，不检验相关结构"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
