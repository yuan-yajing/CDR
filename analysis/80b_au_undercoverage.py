"""澳洲回溯检验：框架缓冲（对数正态 95% 分位，滚动、训练自 1990）为什么只覆盖 17/24 年。
  1 若模型完全正确，24 年里超过 7 次的概率（二项分布）
  2 小样本的「代入」分位本身的覆盖率：平稳对数正态下，训练年数 10–33 年时的期望超过次数（模拟）
  3 记录不平稳：1990 年代与之后的均值；每个超过年份当时的训练均值；只用 2000 年以后训练时的覆盖（脚本 80 第二节）
  4 加对数线性趋势的滚动拟合（仅作诊断）
数据：脚本 80 的澳洲林地年过火面积（1990–2023 火年）。"""
import importlib.util as ilu
import sys
import numpy as np
from scipy.stats import binom, norm

sys.stdout.reconfigure(encoding="utf-8")
s = ilu.spec_from_file_location("m80", "80_au_validation.py")
m80 = ilu.module_from_spec(s)
s.loader.exec_module(m80)
frac, years, lat, lon, forest, land = m80.au_forest_cells()
keep = years <= 2023
years, loss = years[keep], (frac[keep][:, forest] * 256.0).sum(1) / 1e3
z = norm.ppf(0.95)
test = [k for k, y in enumerate(years) if y >= 2000 and k >= m80.N_MIN]
q = np.array([np.exp(np.log(loss[:k]).mean() + z * np.log(loss[:k]).std(ddof=1)) for k in test])
yt, ty = loss[test], years[test]
exc = yt > q
print(f"1 超过 {exc.sum()} 次 / {len(yt)} 年；模型正确时期望 {0.05 * len(yt):.1f} 次；P(≥{exc.sum()}) = {binom.sf(exc.sum() - 1, len(yt), 0.05):.4f}")
rng = np.random.default_rng(1)
sims = []
for _ in range(20000):
    x = rng.standard_normal(len(years))
    e = 0
    for k in test:
        h = x[:k]
        e += x[k] > h.mean() + z * h.std(ddof=1)
    sims.append(e)
sims = np.array(sims)
print(f"2 平稳对数正态、同样的训练年数（{test[0]}–{test[-1]} 年）：代入分位的期望超过 {sims.mean():.2f} 次，"
      f"≥7 次的概率 {np.mean(sims >= 7):.4f}")
pre = loss[(years >= 1990) & (years <= 1999)]
post = loss[years >= 2000]
print(f"3 年均过火面积：1990–1999 {pre.mean():.1f}，2000–2023 {post.mean():.1f}（千 km²）；中位 {np.median(pre):.1f} 对 {np.median(post):.1f}")
for k, t, v, b in zip(test, ty, yt, q):
    if v > b:
        h = loss[:k]
        print(f"   {t}：损失 {v:.1f}，缓冲 {b:.1f}，训练 {k} 年（均值 {h.mean():.1f}，最大 {h.max():.1f}）；"
              f"损失是训练期最大值的 {v / h.max():.2f} 倍")
# 4 加趋势
qt = []
for k in test:
    tt, lh = years[:k].astype(float), np.log(loss[:k])
    A = np.c_[np.ones(k), tt]
    coef, *_ = np.linalg.lstsq(A, lh, rcond=None)
    e = lh - A @ coef
    sd = e.std(ddof=2)
    qt.append(np.exp(coef[0] + coef[1] * years[k] + z * sd))
qt = np.array(qt)
qs = lambda qq: np.mean(((yt < qq).astype(float) - 0.95) * (qq - yt))
print(f"4 加对数线性趋势：覆盖 {int((yt <= qt).sum())}/{len(yt)}，分位得分 {qs(qt):.2f}（无趋势 {qs(q):.2f}），平均缓冲 / 平均损失 {qt.mean() / yt.mean():.2f}（无趋势 {q.mean() / yt.mean():.2f}）")
print(f"   超过年份（加趋势）：{', '.join(str(t) for t, v, b in zip(ty, yt, qt) if v > b)}")
