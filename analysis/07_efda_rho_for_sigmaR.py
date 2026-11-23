"""07 — 保留年际共动的 rho_ij：Sigma_R 真正该用的那个数。

06 的问题
---------
06 做了双向中心化，把【年空间均值】也扣掉了。那一项正是跨项目同时失效
的来源——H1 所说「相关性推高聚合风险」的主要成分。扣掉它等于把要估的
东西扣掉了，所以 06 的 ell=9 km 只刻画纯空间的残余结构，不是 Sigma_R。

本脚本的做法
------------
只扣【每块的时间均值】（即边际危险率 p_i(s)，定义 2 的潜在高斯构造本来
就把边际与相依分开），保留年效应。于是

    r'(s,t) = a(t) + e(s,t)

其中 a(t) 是共同年效应，e(s,t) 是空间相关残差 + nugget。于是

    Corr(r'(s,t), r'(s',t)) --d-->inf--> Var(a) / (Var(a)+Var(e)) =: rho_common

这个【相关性地板】是关键：距离再远相关也不降到 0，所以无论加多少项目，

    Meff  <=  1 / rho_common

这是分散化的真正极限，比命题 4 的 C_nu*A/ell^2 更紧——后者只算空间衰减，
没有共同时间冲击这一项。

Meff 的两种算法
---------------
(a) 精确经验值（命题 3 的 Rayleigh 商，等权）：
      Meff = (每块平均方差) / (空间均值的方差)
    不依赖任何拟合，直接从数据算。
(b) 模型值：由 rho_bar 经推论 2 的等相关近似。
两者吻合则互相印证。

二项抽样噪声
------------
块内扰动率由 ~1089 个像元的计数得到，含二项抽样噪声
Var_binom ~ p(1-p)/n_forest。若项目尺度等于块尺度，该噪声会被平均掉，
不属于项目层面风险，应扣除；若项目只有单像元大小，它是真实风险。
两种都报。
"""
import os, numpy as np, rasterio
from scipy.special import kv, gamma as gammafn
from scipy.optimize import least_squares

EX = "../extracted"
OUT = "out"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(23)

BLOCK = 33
MIN_FOREST = 200
AGENT = 1
MAXLAG_KM = 400
NBIN = 36
N_PAIRS = 600_000


def matern_corr(d, ell, nu):
    d = np.asarray(d, float); out = np.ones_like(d); pos = d > 0
    if pos.any():
        t = d[pos] / ell
        out[pos] = (2 ** (1 - nu) / gammafn(nu)) * (t ** nu) * kv(nu, t)
    return np.nan_to_num(out, nan=1.0)


def block_reduce_sum(a, k):
    ny, nx = a.shape
    ny2, nx2 = (ny // k) * k, (nx // k) * k
    return a[:ny2, :nx2].reshape(ny2 // k, k, nx2 // k, k).sum(axis=(1, 3))


def build(country, agent=AGENT):
    ag = f"{EX}/{country}/disturbance_agent_1985_2023_{country}.tif"
    fm = f"{EX}/{country}/forest_mask_{country}.tif"
    if not (os.path.exists(ag) and os.path.exists(fm)):
        return None
    with rasterio.open(fm) as ds:
        forest = (ds.read(1) == 1).astype(np.int32)
        tr = ds.transform
    fblk = block_reduce_sum(forest, BLOCK)
    del forest
    with rasterio.open(ag) as ds:
        nb = ds.count
        rates = np.full((nb,) + fblk.shape, np.nan, dtype=np.float64)
        for b in range(1, nb + 1):
            hit = (ds.read(b) == agent).astype(np.int32)
            hblk = block_reduce_sum(hit, BLOCK)
            del hit
            with np.errstate(invalid="ignore", divide="ignore"):
                rates[b - 1] = np.where(fblk >= MIN_FOREST,
                                        hblk / np.maximum(fblk, 1), np.nan)
    by, bx = fblk.shape
    x_km = (tr.c + (np.arange(bx) + 0.5) * tr.a * BLOCK) / 1000.0
    y_km = (tr.f + (np.arange(by) + 0.5) * tr.e * BLOCK) / 1000.0
    return rates, fblk, x_km, y_km


def variogram(res, x_km, y_km, n_pairs=N_PAIRS):
    """保留年效应的残差变差函数：平台不等于总方差，差额即共同年效应。"""
    ok = np.isfinite(res).all(axis=0)
    yy, xx = np.where(ok)
    n = len(yy)
    i = rng.integers(0, n, n_pairs); j = rng.integers(0, n, n_pairs)
    k = i != j; i, j = i[k], j[k]
    d = np.hypot(x_km[xx[i]] - x_km[xx[j]], y_km[yy[i]] - y_km[yy[j]])
    vi = res[:, yy[i], xx[i]]; vj = res[:, yy[j], xx[j]]
    sq = 0.5 * np.mean((vi - vj) ** 2, axis=0)
    edges = np.linspace(0, MAXLAG_KM, NBIN + 1)
    idx = np.digitize(d, edges) - 1
    lag, gam, cnt = [], [], []
    for b in range(NBIN):
        s = (idx == b)
        if s.sum() >= 200:
            lag.append(d[s].mean()); gam.append(sq[s].mean()); cnt.append(int(s.sum()))
    return np.array(lag), np.array(gam), np.array(cnt), n


def fit_matern_floor(lag, gam, var_tot):
    """拟合 gamma(d) = nugget + psill*(1-rho_m(d))，但平台被 (1-rho_common)*var 封顶。
    这里直接拟合三参数，再由平台与总方差之比反推 rho_common。"""
    best = None
    for nu in (0.5, 1.0, 1.5, 2.0):
        def resid(th):
            nug, psill, ell = th
            return (nug + psill * (1 - matern_corr(lag, ell, nu)) - gam) / np.maximum(gam, 1e-14)
        try:
            r = least_squares(resid, [gam[0] * 0.5, gam.max(), 30.0],
                              bounds=([0, 1e-14, 0.5], [gam.max(), 5 * gam.max(), 800.0]),
                              max_nfev=6000)
        except Exception:
            continue
        rss = float(np.sum(r.fun ** 2))
        if best is None or rss < best["rss"]:
            best = dict(nu=nu, nugget=r.x[0], psill=r.x[1], ell=r.x[2], rss=rss)
    return best


def main():
    lines = []
    def say(s=""):
        print(s); lines.append(s)

    say("=" * 78)
    say("07 — 保留年际共动的 rho：Sigma_R 该用的数（因子 1 = 风倒/甲虫）")
    say("=" * 78)
    say()
    say("06 扣掉了年空间均值，等于扣掉了要估的对象。本脚本只扣每块的时间")
    say("均值（边际危险率 p_i(s)），保留共同年效应 a(t)。")
    say()

    tab = {}
    for c in ("czechia", "austria", "slovakia"):
        got = build(c)
        if got is None:
            say(f"[{c}] 缺文件"); continue
        rates, fblk, x_km, y_km = got
        nT = rates.shape[0]

        # 只扣块的时间均值
        blk_mean = np.nanmean(rates, axis=0)
        res = rates - blk_mean[None, :, :]

        ok = np.isfinite(res).all(axis=0)
        M = int(ok.sum())
        R = res[:, ok]                               # (nT, M)

        # 自由度修正：扣块均值用掉 1 个自由度
        dof = nT / (nT - 1.0)

        var_per_block = float(np.mean(np.var(R, axis=0, ddof=0)) * dof)
        spatial_mean = R.mean(axis=1)                # 每年的空间均值 = a(t) 的估计
        var_year = float(np.var(spatial_mean, ddof=1))

        # (a) 精确经验 Meff：命题 3 的 Rayleigh 商（等权）
        meff_exact = var_per_block / var_year if var_year > 0 else np.inf
        rho_bar = (var_per_block / var_year - 1.0) / (M - 1.0) if var_year > 0 else 0.0
        rho_bar = 1.0 / meff_exact * (1 - 1.0 / M) + 1.0 / M   # 由 Meff 反解（等相关式）
        rho_bar = max(min(rho_bar, 1.0), 0.0)

        # 二项抽样噪声
        pbar = float(np.nanmean(rates))
        nfor = float(np.median(fblk[ok]))
        var_binom = pbar * (1 - pbar) / nfor
        var_block_corr = max(var_per_block - var_binom, 1e-18)
        meff_corr = var_block_corr / var_year if var_year > 0 else np.inf

        # 相关性地板
        rho_common = var_year / var_per_block if var_per_block > 0 else 0.0
        rho_common_corr = var_year / var_block_corr if var_block_corr > 0 else 0.0

        lag, gam, cnt, n = variogram(res, x_km, y_km)
        fit = fit_matern_floor(lag, gam, var_per_block)

        say(f"--- {c} ---")
        say(f"  有效块 M = {M:,}   年数 {nT}   块内森林像元中位数 {nfor:.0f}")
        say(f"  平均年扰动率 {100*pbar:.4f}% /年")
        say()
        say(f"  方差分解（单位 1e-6）:")
        say(f"    每块总方差      {1e6*var_per_block:>10.3f}")
        say(f"    共同年效应      {1e6*var_year:>10.3f}   占 {100*rho_common:>5.1f}%")
        say(f"    二项抽样噪声    {1e6*var_binom:>10.3f}   占 {100*var_binom/var_per_block:>5.1f}%")
        say(f"    扣噪声后总方差  {1e6*var_block_corr:>10.3f}")
        say()
        say(f"  【相关性地板】rho_common = {rho_common:.4f}"
            f"   （扣二项噪声后 {rho_common_corr:.4f}）")
        say(f"  平均两两相关  rho_bar  = {rho_bar:.6f}")
        say()
        say(f"  Meff（精确 Rayleigh 商，含二项噪声）= {meff_exact:.1f}")
        say(f"  Meff（扣二项噪声，块尺度项目）     = {meff_corr:.1f}")
        say(f"  饱和上限 1/rho_common              = {1/rho_common if rho_common>0 else np.inf:.1f}")
        if fit:
            say(f"  空间衰减部分: nu={fit['nu']}  ell={fit['ell']:.1f} km"
                f"  nugget 占比 {100*fit['nugget']/(fit['nugget']+fit['psill']):.1f}%")
        say()
        tab[c] = dict(M=M, rho_common=rho_common, rho_common_corr=rho_common_corr,
                      meff=meff_exact, meff_corr=meff_corr,
                      ell=fit["ell"] if fit else None, nu=fit["nu"] if fit else None)
        np.savetxt(f"{OUT}/variogram_yeareffect_{c}.csv",
                   np.column_stack([lag, gam, cnt]), delimiter=",",
                   header="lag_km,semivariance,n_pairs", comments="", fmt="%.10f")

    if tab:
        say("=" * 78)
        say("汇总与对比")
        say("=" * 78)
        say()
        say(f"{'国家':<12}{'M':>9}{'rho_common':>12}{'Meff':>9}{'Meff(扣噪)':>12}{'1/rho_c':>10}")
        say("-" * 66)
        for c, v in tab.items():
            say(f"{c:<12}{v['M']:>9,}{v['rho_common']:>12.4f}{v['meff']:>9.1f}"
                f"{v['meff_corr']:>12.1f}{1/v['rho_common']:>10.1f}")
        say()
        say("对照三条 Meff 估计:")
        say("  03/04 边际概率场（CONUS，仅空间衰减）: 39 - 351")
        say("  06 纯空间残余（扣年效应）: ell 1-9 km，隐含 Meff 很大")
        say("  07 保留年效应（本脚本）: 见上表，受 rho_common 封顶")
        say()
        say("要点：命题 4 的 C_nu*A/ell^2 只算空间衰减，没有共同时间冲击项。")
        say("若 rho_common 不可忽略，Meff 的真正上限是 1/rho_common，与面积 A")
        say("无关——域再大也不降。这是比命题 4 更强的分散化极限，建议补入文档。")

    with open(f"{OUT}/summary_07.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\n已写出 {OUT}/summary_07.txt")


if __name__ == "__main__":
    main()
