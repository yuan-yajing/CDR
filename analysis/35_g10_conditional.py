"""35 — G10 改为条件化缓冲：用气候协变量条件化后的分位数定缓冲。

脚本 34 的负面结果
------------------
无条件历史分位数定缓冲，三种方法的 Brier 技巧评分全为负（-0.025、-0.064），
即都劣于气候态基准。原因不在估计方法，在于年损失序列【非平稳】：
2017 年后加州进入新状态（2017/2018/2020/2021 连续高值），而任何基于
历史窗口的无条件分位数都会系统性滞后。

这与脚本 14/15 查出的火灾放大 7.55 倍是同一件事的两面——危险率本身在漂移。

本脚本
------
缓冲不按无条件分位数定，而按【条件分位数】：以当年的干旱状态为协变量。
  1. 从 SPEI 抽加州区域的年度均值（取 12 个月尺度，反映年际累积干旱）
  2. 建立 log(损失) 对 SPEI 的回归，取残差分位数定缓冲
  3. 同一滚动框架下重算覆盖率与 Brier，与无条件版对照

若条件化后技巧评分转正，则说明缺口在【未纳入协变量】而非方法本身，
这对文档 §4.2/§4.6 是可操作的改进方向。
"""
import os, numpy as np

OUT = "out"
os.makedirs(OUT, exist_ok=True)

# 加州范围
CA = dict(lat=(32.5, 42.0), lon=(-124.5, -114.0))
Y0, Y1 = 2000, 2024


def spei_ca_annual(path="../spei/spei12.nc"):
    """抽加州区域、逐年的 SPEI 均值（12 个月尺度）。"""
    import netCDF4 as nc
    ds = nc.Dataset(path)
    lat = ds.variables["lat"][:]
    lon = ds.variables["lon"][:]
    t = ds.variables["time"]
    import cftime
    dates = cftime.num2date(t[:], t.units)
    yrs = np.array([d.year for d in dates])
    mons = np.array([d.month for d in dates])

    ilat = np.where((lat >= CA["lat"][0]) & (lat <= CA["lat"][1]))[0]
    ilon = np.where((lon >= CA["lon"][0]) & (lon <= CA["lon"][1]))[0]

    out = {}
    v = ds.variables["spei"]
    for y in range(Y0, Y1 + 1):
        # 取 9 月（火季末）的 12 个月 SPEI，代表该年累积干旱状态
        sel = np.where((yrs == y) & (mons == 9))[0]
        if len(sel) == 0:
            continue
        blk = v[sel[0], ilat.min():ilat.max() + 1, ilon.min():ilon.max() + 1]
        blk = np.ma.filled(blk.astype(float), np.nan)
        out[y] = float(np.nanmean(blk))
    ds.close()
    return out


def main():
    lines = []
    def say(s=""):
        print(s, flush=True); lines.append(s)

    say("=" * 78)
    say("35 — G10 条件化缓冲：以干旱状态为协变量")
    say("=" * 78)
    say()
    say("脚本 34 的无条件版技巧评分全为负（-0.025、-0.064），劣于气候态。")
    say("诊断：年损失序列非平稳，2017 年后进入新状态，历史分位数系统性滞后。")
    say("本脚本改为条件分位数，检验缺口是否在『未纳入协变量』。")
    say()

    d = np.load(f"{OUT}/g10_retro.npz")
    years, annual = d["years"], d["annual"]

    say("读取加州 SPEI-12（9 月值，代表该年累积干旱状态）...")
    try:
        sp = spei_ca_annual()
    except Exception as e:
        say(f"  读取失败: {type(e).__name__}: {e}")
        with open(f"{OUT}/summary_35.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        return

    x = np.array([sp.get(int(y), np.nan) for y in years])
    say(f"  得到 {np.isfinite(x).sum()}/{len(years)} 年")
    say(f"  SPEI 范围 {np.nanmin(x):+.3f} 至 {np.nanmax(x):+.3f}"
        f"（负值表示干旱）")
    say()

    ok = np.isfinite(x) & np.isfinite(annual) & (annual > 0)
    xs, ys = x[ok], annual[ok]
    yrs_ok = years[ok]
    ly = np.log(ys)

    # ---- 相关性：干旱与损失 ----
    say("-" * 78)
    say("干旱状态与年损失的关系")
    say("-" * 78)
    say()
    r = float(np.corrcoef(xs, ly)[0, 1])
    rs = float(np.corrcoef(np.argsort(np.argsort(xs)),
                           np.argsort(np.argsort(ly)))[0, 1])
    say(f"  corr(SPEI, log 损失)  Pearson {r:+.4f}   Spearman {rs:+.4f}")
    say(f"  （SPEI 负值为干旱，故负相关 = 越旱损失越大）")
    say()
    say(f"{'年':>6}{'SPEI':>9}{'损失':>10}   {'年':>6}{'SPEI':>9}{'损失':>10}")
    say("-" * 54)
    half = (len(yrs_ok) + 1) // 2
    for i in range(half):
        j = i + half
        L = f"{yrs_ok[i]:>6}{xs[i]:>+9.2f}{ys[i]:>10.1f}"
        R = (f"   {yrs_ok[j]:>6}{xs[j]:>+9.2f}{ys[j]:>10.1f}"
             if j < len(yrs_ok) else "")
        say(L + R)
    say()

    # ---- 滚动条件化缓冲 ----
    say("-" * 78)
    say("滚动条件化检验：以 SPEI 条件化的分位数定缓冲")
    say("-" * 78)
    say()
    BETA = 0.95
    N_MIN = 10
    say(f"  每年用前 N 年拟合 log(损失) = a + b·SPEI + eps，")
    say(f"  缓冲 = exp(a + b·SPEI_当年 + q_{{{BETA}}}(残差))")
    say()
    say(f"{'年':>6}{'实现':>9}{'无条件':>10}{'条件化':>10}"
        f"{'斜率b':>9}{'覆盖':>10}")
    say("-" * 56)
    cov_un, cov_cd = [], []
    pred_un, pred_cd = [], []
    for k in range(N_MIN, len(yrs_ok)):
        htr_x, htr_y = xs[:k], ly[:k]
        actual = ys[k]
        # 无条件
        q_un = float(np.exp(np.quantile(htr_y, BETA)))
        # 条件化：最小二乘 + 残差分位数
        A = np.column_stack([np.ones(k), htr_x])
        coef, *_ = np.linalg.lstsq(A, htr_y, rcond=None)
        resid = htr_y - A @ coef
        q_cd = float(np.exp(coef[0] + coef[1] * xs[k]
                            + np.quantile(resid, BETA)))
        c_un, c_cd = actual <= q_un, actual <= q_cd
        cov_un.append(bool(c_un)); cov_cd.append(bool(c_cd))
        pred_un.append(q_un); pred_cd.append(q_cd)
        say(f"{yrs_ok[k]:>6}{actual:>9.1f}{q_un:>10.1f}{q_cd:>10.1f}"
            f"{coef[1]:>+9.3f}{('O' if c_un else 'X')+' '+('O' if c_cd else 'X'):>10}")
    say()
    n = len(cov_un)
    say(f"{'方法':<14}{'覆盖':>9}{'覆盖率':>10}{'平均缓冲':>12}")
    say("-" * 46)
    for nm, cv, pr in (("无条件", cov_un, pred_un), ("条件化", cov_cd, pred_cd)):
        say(f"{nm:<14}{sum(cv):>6}/{n}{100*sum(cv)/n:>9.1f}%"
            f"{np.mean(pr):>12.1f}")
    say()

    # ---- Brier 对照 ----
    say("-" * 78)
    say("Brier 评分对照（预测『损失超过历史中位』）")
    say("-" * 78)
    say()
    thr = float(np.median(ys))
    obs = (ys[N_MIN:] > thr).astype(float)
    base = obs.mean()
    bs_clim = float(np.mean((base - obs) ** 2))
    from scipy.stats import norm as snorm
    p_un, p_cd = [], []
    for k in range(N_MIN, len(yrs_ok)):
        htr_x, htr_y = xs[:k], ly[:k]
        # 无条件：对数正态
        mu, sd = htr_y.mean(), htr_y.std(ddof=1)
        p_un.append(1.0 - snorm.cdf((np.log(thr) - mu) / max(sd, 1e-9)))
        # 条件化：回归 + 残差标准差
        A = np.column_stack([np.ones(k), htr_x])
        coef, *_ = np.linalg.lstsq(A, htr_y, rcond=None)
        resid = htr_y - A @ coef
        mu_c = coef[0] + coef[1] * xs[k]
        sd_c = resid.std(ddof=1)
        p_cd.append(1.0 - snorm.cdf((np.log(thr) - mu_c) / max(sd_c, 1e-9)))
    say(f"{'方法':<18}{'Brier':>10}{'技巧评分':>12}{'判定':>10}")
    say("-" * 52)
    res = {}
    for nm, p in (("无条件对数正态", np.array(p_un)),
                  ("条件化（SPEI）", np.array(p_cd)),
                  ("气候态基准", np.full_like(obs, base))):
        bs = float(np.mean((p - obs) ** 2))
        ss = 1.0 - bs / bs_clim if bs_clim > 0 else np.nan
        res[nm] = (bs, ss)
        tag = "优于基准" if ss > 1e-12 else ("持平" if abs(ss) < 1e-12 else "劣于基准")
        say(f"{nm:<18}{bs:>10.4f}{ss:>12.4f}{tag:>10}")
    say()

    say("=" * 78)
    say("结论")
    say("=" * 78)
    ss_un = res["无条件对数正态"][1]
    ss_cd = res["条件化（SPEI）"][1]
    say(f"  无条件技巧评分 {ss_un:+.4f}   条件化 {ss_cd:+.4f}")
    if ss_cd > ss_un:
        say(f"  条件化改善了 {ss_cd - ss_un:+.4f}。")
        if ss_cd > 0:
            say("  且已转正——说明缺口确在『未纳入协变量』，而非方法本身。")
            say("  文档 §4.2 的危险率估计与 §4.6 的检验都应条件化。")
        else:
            say("  但仍为负——协变量有帮助但不足以克服非平稳性。")
            say("  可能需要更直接的协变量（火险天气指数而非干旱指数），")
            say("  或显式的趋势项／状态转换模型。")
    else:
        say(f"  条件化【未改善】（{ss_cd - ss_un:+.4f}）。")
        say("  在这个样本上，干旱指数不足以解释年损失的波动。")
    say()
    say(f"  参照：corr(SPEI, log 损失) = {r:+.3f}，解释力 R² ≈ {r**2:.3f}")
    say("  相关性本身不强，这是条件化收效有限的直接原因。")

    np.savez(f"{OUT}/g10_conditional.npz",
             years=yrs_ok, annual=ys, spei=xs,
             cov_un=np.array(cov_un), cov_cd=np.array(cov_cd),
             pred_un=np.array(pred_un), pred_cd=np.array(pred_cd))
    with open(f"{OUT}/summary_35.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_35.txt")


if __name__ == "__main__":
    main()
