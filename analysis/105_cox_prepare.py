"""105 — 方案 §4.2 第一阶段的 Cox 模型（太平洋三州试点）：数据准备。R 端为 105_cox_fit.R，汇总与试点重算为 105_cox_pilot.py。

两部分模型（频率 × 严重度），每个机制（火、其他自然扰动）分别拟合
  频率：cloglog(P(N_it = 1)) = β0 + β1·FWI_it + β2·SM_it + y_t + u_i
        N_it = 1{当年该机制损失 > 树冠 0.01%}；cloglog 是分组时间（年）的比例危险模型，y_t 年份效应即逐年基线危险率（Breslow 的离散形式），
        u_i 为 SPDE Matérn 空间随机效应（高斯过程先验），FWI、SM 为格点内标准化的当年距平（同脚本 91）
  严重度：有事件的格点年，log E[损失比例] = γ0 + w_i（gamma 似然，w_i 同样为 SPDE 场）
  期望年损失率（试点的 r）= P(N = 1 | 协变量 = 0, 基线 = 年份平均) × E[严重度]
另为样本外检验准备「任一机制损失 ≥ 1%」的事件（与脚本 101 同口径）
输出：out/wu/cox_pacific.csv（格点 × 年）
"""
import numpy as np
import pandas as pd

THR_N = 1e-4


def main():
    d = pd.read_csv("out/wu/inla_pacific.csv")
    cl = pd.read_csv("out/wu/inla_pacific_cells.csv")
    z = np.load("out/wu/pacific_fire_other_16km.npz")
    i = np.rint((z["lat"][0] - cl.lat.values) / (z["lat"][0] - z["lat"][1])).astype(int)
    j = np.rint((cl.lon.values - z["lon"][0]) / (z["lon"][1] - z["lon"][0])).astype(int)
    F = np.nan_to_num(z["fire"][:, i, j])
    O = np.nan_to_num(z["other"][:, i, j])
    yi = d.year.values - z["years"][0]
    ci = d.cell.values - 1
    lf, lo = F[yi, ci], O[yi, ci]
    d["ev_fire"] = (lf > THR_N).astype(int)
    d["ev_other"] = (lo > THR_N).astype(int)
    d["sev_fire"] = np.where(lf > THR_N, lf, np.nan)
    d["sev_other"] = np.where(lo > THR_N, lo, np.nan)
    d["ev_any1"] = ((lf + lo) >= 0.01).astype(int)
    # 空间协变量（格点层面，跨格点标准化）：FWI 95% 分位与夏季根区土壤水的 2001–2015 气候态（检验期不泄漏）；
    # WHP 2023 等级的期望值（1 = 很低 … 5 = 很高，只计可燃部分）。WHP 用到 2020 年以前的火灾记录，样本外检验时有泄漏
    import importlib.util as ilu
    s = ilu.spec_from_file_location("m91", "91_inla_prepare.py")
    m91 = ilu.module_from_spec(s)
    s.loader.exec_module(m91)
    f = np.load("out/wu/fwi_annual_025.npz")
    fy = f["years"]
    fi = np.clip(np.rint((89.875 - cl.lat.values) / 0.25).astype(int), 0, 719)
    fj = np.clip(np.rint((cl.lon.values + 179.875) / 0.25).astype(int), 0, 1439)
    fwic = np.nanmean(f["p95"][(fy >= 2001) & (fy <= 2015)][:, fi, fj].astype("float64"), 0)
    smc = np.nanmean(m91.era5_summer_sm(cl.lat.values, cl.lon.values)[:15], 0)
    w = np.load("out/wu/pacific_whp_fractions.npy")
    whp = (w[:, :5] * np.arange(1, 6)).sum(1) / np.maximum(w[:, :5].sum(1), 1e-9)
    zs = lambda a: (a - np.nanmean(a)) / np.nanstd(a)
    cov = pd.DataFrame(dict(cell=cl.cell.values, fwic=np.nan_to_num(zs(fwic)), smc=np.nan_to_num(zs(smc)), whp=zs(whp)))
    d = d.merge(cov, on="cell", how="left")
    print("空间协变量相关：", cov[["fwic", "smc", "whp"]].corr().round(2).to_dict())
    d.to_csv("out/wu/cox_pacific.csv", index=False)
    for k, x in (("fire", lf), ("other", lo)):
        print(f"{k}: 事件格点年 {np.mean(x > THR_N):.3f}，阈值以下的损失占总损失 {x[x <= THR_N].sum() / max(x.sum(), 1e-12):.4f}，"
              f"严重度中位 {np.median(x[x > THR_N]):.4f}")
    print("任一 ≥ 1%：", d.ev_any1.mean().round(4), "（应与 inla_pacific.csv 的 event 一致：", d.event.mean().round(4), "）")


if __name__ == "__main__":
    main()
