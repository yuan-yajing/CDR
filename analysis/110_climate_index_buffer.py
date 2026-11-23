"""110 — 方案 §4.6「Conditioning the buffer on climate state」：用火季前已知的大尺度环流指数条件化押金（脚本 80 的滚动检验）。

指数（NOAA PSL）：Niño3.4 距平（nina34.anom.data）、印度洋偶极子 DMI（dmi.had.long.data，HadISST）
澳洲林地（火年 y = y 年 7 月至 y+1 年 6 月）：用 y 年 4–6 月均值（火年开始时已知）——Niño3.4、DMI、两者同时
加州（日历年）：用 y−1 年 12 月至 y 年 2 月的 Niño3.4，与 y 年 3–5 月的 Niño3.4
方法同脚本 80：训练窗口为此前全部年份（至少 10 年），对数损失对指数回归，押金 = 条件均值 + 残差的 95% 分位；
比较对象为无条件对数正态（QS 技巧以它为基准）
输出：out/summary_110.txt
"""
import importlib.util as ilu
import numpy as np
import requests


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


SUMMARY = "out/summary_110.txt"
SRC = {"nino34": "https://psl.noaa.gov/data/correlation/nina34.anom.data", "dmi": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data"}


def psl(url):
    txt = requests.get(url, timeout=120).text.splitlines()
    y0, y1 = (int(v) for v in txt[0].split()[:2])
    out = {}
    for l in txt[1:]:
        p = l.split()
        if len(p) == 13 and p[0].isdigit() and y0 <= int(p[0]) <= y1:
            v = np.array([float(x) for x in p[1:]])
            v[v < -90] = np.nan
            out[int(p[0])] = v
    return out


def season(ix, y, months):
    """months：(年偏移, 月) 列表，月份 1–12。"""
    return np.nanmean([ix[y + dy][m - 1] if (y + dy) in ix else np.nan for dy, m in months])


def multi_evaluate(m80, years, loss, X, start):
    """X：{名称: (年数, k) 协变量矩阵}；多元回归版的 m80.evaluate。"""
    from scipy.stats import norm
    out, ty, yt = m80.evaluate(years, loss, {}, start)
    thr = np.median(loss)
    yt_arr = np.array(yt)
    test = [k for k, y in enumerate(years) if y >= start and k >= m80.N_MIN]
    for nm, x in X.items():
        q, pr = [], []
        for k in test:
            A = np.c_[np.ones(k), x[:k]]
            lh = np.log(loss[:k])
            coef, *_ = np.linalg.lstsq(A, lh, rcond=None)
            e = lh - A @ coef
            m = coef[0] + x[k] @ coef[1:]
            q.append(np.exp(m + np.quantile(e, m80.BETA)))
            pr.append(1 - norm.cdf((np.log(thr) - m) / e.std(ddof=A.shape[1])))
        q, pr = np.array(q), np.array(pr)
        obs = (yt_arr > thr).astype(float)
        clim = np.mean((obs.mean() - obs) ** 2)
        out[nm] = dict(q=q, cover=int((yt_arr <= q).sum()), n=len(yt_arr), qs=np.mean(((yt_arr < q).astype(float) - m80.BETA) * (q - yt_arr)),
                       size=q.mean() / yt_arr.mean(), brier=1 - np.mean((pr - obs) ** 2) / clim)
    return out


def main():
    m80 = _load("m80", "80_au_validation.py")
    ix = {k: psl(u) for k, u in SRC.items()}
    L = ["=" * 78, "110 — 用火季前已知的环流指数条件化押金（滚动检验，β = 0.95；QS 技巧相对无条件对数正态）", "=" * 78, ""]
    frac, years, lat, lon, forest, land = m80.au_forest_cells()
    keep = years <= 2023
    frac, years = frac[keep], years[keep]
    lf = (frac[:, forest] * 256.0).sum(1)
    amj = [(0, 4), (0, 5), (0, 6)]
    n34 = np.array([season(ix["nino34"], int(y), amj) for y in years])
    dmi = np.array([season(ix["dmi"], int(y), amj) for y in years])
    ll = np.log(lf)
    L.append(f"澳洲林地，火年 {years[0]}–{years[-1]}：log 损失与 4–6 月 Niño3.4 的相关 {np.corrcoef(ll, n34)[0, 1]:+.2f}，与 DMI {np.corrcoef(ll, dmi)[0, 1]:+.2f}")
    X = {"Niño3.4（4–6 月）": n34[:, None], "DMI（4–6 月）": dmi[:, None], "Niño3.4 + DMI": np.c_[n34, dmi]}
    for start, lab in ((2000, "训练自 1990，检验 2000–2023"), (2010, "训练自 2000，检验 2010–2023")):
        s = years >= (1990 if start == 2000 else 2000)
        out = multi_evaluate(m80, list(years[s]), lf[s], {k: v[s] for k, v in X.items()}, start)
        m80.table(L, f"  {lab}", out)
    g = np.load("out/g10_retro.npz")
    cy, ca = g["years"], g["annual"]
    djf = [(-1, 12), (0, 1), (0, 2)]
    mam = [(0, 3), (0, 4), (0, 5)]
    c1 = np.array([season(ix["nino34"], int(y), djf) for y in cy])
    c2 = np.array([season(ix["nino34"], int(y), mam) for y in cy])
    L.append(f"加州 {cy[0]}–{cy[-1]}：log 损失与 12–2 月 Niño3.4 的相关 {np.corrcoef(np.log(ca), c1)[0, 1]:+.2f}，3–5 月 {np.corrcoef(np.log(ca), c2)[0, 1]:+.2f}")
    out = multi_evaluate(m80, list(cy), ca, {"Niño3.4（12–2 月）": c1[:, None], "Niño3.4（3–5 月）": c2[:, None]}, 2010)
    m80.table(L, "  加州：训练自 2000，检验 2010–2024", out)
    L += ["读法",
          "  · 指数取火季开始前已结束的月份，定押金时已知；QS 技巧 > 0 表示条件押金优于无条件对数正态",
          "  · 澳洲东南部的大火年多与正 IOD、El Niño 同时出现（2019 年 IOD 为有记录以来最强之一），所以 DMI 是先验上最有希望的指数"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
