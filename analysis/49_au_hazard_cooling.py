"""49 — 用澳洲实测危险率算冷却损失，替掉 28/29 里那组假设值。

要换掉什么
----------
脚本 28 的验证四与脚本 29 的模拟都用了一组【示例性】分段常数危险率
h = (0.002, 0.006, 0.012)，节点 (0, 20, 50, 100)。那个递增是假设的，
由它得出的「前二十年占 23% 损失、末二十年占 1.7%，单位事件权重差 13 倍」
因而是假设的推论，不是实测。

本脚本用澳洲 1990-2024 的逐格逐年烧过比例估出真实的分段常数危险率，
重算同一组量，看结论变不变。

三个必须说清的问题
------------------
1 记录只有 35 年，而 T_H = 100 年。超出记录期的危险率无法从数据得到，
  只能外推。故报三种外推并列：
    平（hold）     危险率停在实测均值
    续（trend）    实测的线性趋势继续
    减（damp）     趋势按半衰期 30 年衰减到实测均值
  另报「只用 35 年」的无外推结果作底线。

2 项目起始年。数据里的年份是日历年，项目的 t=0 可以是任一年。
  故对每个可能的起始年分别算，再报跨起始年的分布——这本身就是
  「同一措施在不同年份开工，风险不同」的量化。

3 空间异质性。逐格估危险率，得到每格的 E[Δ]，而非只报全域平均。
  这正是组合优化需要的输入。
"""
import os
import numpy as np
import pyogrio
import json
from shapely import from_wkb, to_geojson
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

GDB = ("../extracted/australia_gdb/"
       "Bushfire_Boundaries_Historical_2024_V3.gdb")
OUT = "out"
os.makedirs(OUT, exist_ok=True)

FINE, FACTOR = 2000, 8
COARSE = FINE * FACTOR
YEAR0, CRS_AU = 1990, "EPSG:3577"
T_H = 100.0
KNOTS = np.array([0.0, 20.0, 50.0, 100.0])   # 与 28/29 同一组节点，便于对照

# main.pdf 第 1 步的参数（与脚本 28 同）
A0 = 0.2173
AJ = np.array([0.2240, 0.2824, 0.2763])
TAU_J = np.array([394.4, 36.54, 4.304])
CK = np.array([0.4437, 0.3141])
DK = np.array([3.424, 285.0])
DEGEN = 1e-9

LOG = open(f"{OUT}/summary_49.txt", "w", encoding="utf-8")


def say(s=""):
    print(s)
    LOG.write(s + "\n")


def Psi(T):
    """累积增温，脚本 28 的闭式。"""
    T = np.asarray(T, float)
    out = np.zeros_like(T)
    for ck, dk in zip(CK, DK):
        out += A0 * ck * (T - dk * (1.0 - np.exp(-T / dk)))
    for aj, tj in zip(AJ, TAU_J):
        for ck, dk in zip(CK, DK):
            if abs(tj - dk) < DEGEN:
                out += aj * ck * dk * (1.0 - (1.0 + T / dk) * np.exp(-T / dk))
            else:
                out += aj * ck * tj / (tj - dk) * (
                    tj * (1.0 - np.exp(-T / tj))
                    - dk * (1.0 - np.exp(-T / dk)))
    return out


def delta(t, TH=T_H):
    """冷却损失 Δ(t,T_H) = Ψ((T_H−t)₊)。"""
    return Psi(np.maximum(TH - np.asarray(t, float), 0.0))


def block_sum(a, k):
    ny, nx = a.shape
    ny2, nx2 = (ny // k) * k, (nx // k) * k
    return a[:ny2, :nx2].reshape(ny2 // k, k, nx2 // k, k).sum(axis=(1, 3))


def fire_year(dt64):
    y = dt64.astype("datetime64[Y]").astype(int) + 1970
    m = dt64.astype("datetime64[M]").astype(int) % 12 + 1
    return np.where(m >= 7, y, y - 1)


E0, E1 = -2_200_000, 2_240_000
N0, N1 = -5_040_000, -1_040_000
NX, NY = (E1 - E0) // FINE, (N1 - N0) // FINE
TRANSFORM = from_origin(E0, N1, FINE, FINE)
CACHE = f"{OUT}/au_frac_bushfire.npz"


def build_frac(min_area_ha=None):
    """逐年逐格的被烧面积占比。缓存，因与脚本 47 重复。

    min_area_ha 不为 None 时只取大于该面积的火场，用于检验
    「趋势是不是记录改善造成的」——大火不易漏记。
    """
    tag = "all" if min_area_ha is None else f"ge{int(min_area_ha)}"
    path = CACHE.replace(".npz", f"_{tag}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["frac"], z["years"]

    pyogrio.set_gdal_config_options({"OGR_ORGANIZE_POLYGONS": "SKIP"})
    cols = ["ignition_date", "fire_type", "area_ha"]
    meta, _fids, geom, arrs = pyogrio.raw.read(GDB, columns=cols)
    ign, ftype, area = arrs[0], arrs[1], arrs[2]
    ok = ~np.isnat(ign)
    fy = np.full(len(ign), -1, dtype=np.int64)
    fy[ok] = fire_year(ign[ok])
    sel = ok & (fy >= YEAR0) & (ftype == "Bushfire")
    if min_area_ha is not None:
        sel &= np.isfinite(area) & (area >= min_area_ha)
    say(f"  取 {int(sel.sum()):,} 条火场"
        + (f"（面积 ≥ {min_area_ha} ha）" if min_area_ha else ""))

    g = from_wkb(geom[sel])
    yrs = fy[sel]
    gj, keep_y = [], []
    for gi, yi in zip(g, yrs):
        if gi is None or gi.is_empty:
            continue
        gj.append(json.loads(to_geojson(gi)))
        keep_y.append(yi)
    gj = transform_geom(meta["crs"], CRS_AU, gj)
    keep_y = np.asarray(keep_y, dtype=np.int64)

    years = np.arange(YEAR0, int(keep_y.max()) + 1)
    by, bx = NY // FACTOR, NX // FACTOR
    frac = np.zeros((len(years), by, bx), dtype=np.float32)
    for t, y in enumerate(years):
        m = (keep_y == y)
        if not m.any():
            continue
        burn = rasterize([(gj[i], 1) for i in np.where(m)[0]],
                         out_shape=(NY, NX), transform=TRANSFORM,
                         fill=0, dtype="uint8")
        frac[t] = block_sum(burn.astype(np.int32), FACTOR) / (FACTOR ** 2)
        del burn
    np.savez_compressed(path, frac=frac, years=years)
    return frac, years


def trend_test(series, years, label):
    """检验年危险率的线性趋势：斜率、相对斜率、与自助置信区间。"""
    x = years - years.mean()
    b, a = np.polyfit(x, series, 1)
    mu = series.mean()
    rng = np.random.default_rng(49)
    bs = np.array([np.polyfit(x, series[rng.integers(0, len(series),
                                                     len(series))], 1)[0]
                   for _ in range(2000)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    say(f"  {label}")
    say(f"    均值 {100*mu:.4f}%/年   斜率 {100*b:+.5f} 百分点/年"
        f"   相对 {100*b/mu:+.2f}%/年")
    say(f"    自助 95% 区间 [{100*lo:+.5f}, {100*hi:+.5f}]"
        f"   {'含零，趋势不显著' if lo < 0 < hi else '不含零，趋势显著'}")
    return dict(mu=float(mu), slope=float(b), lo=float(lo), hi=float(hi),
                sig=not (lo < 0 < hi))


def age_hazard(h_cal, years, start, mode, mu, slope):
    """项目在 start 年开工时，按项目年龄 t 的危险率序列（长度 T_H）。

    年龄 t 对应日历年 start+t。超出记录期的按 mode 外推：
      hold  停在实测均值 mu
      trend 线性趋势继续
      damp  趋势按半衰期 30 年衰减回 mu
    """
    T = int(T_H)
    out = np.empty(T)
    ymid = years.mean()
    for t in range(T):
        y = start + t
        k = y - years[0]
        if 0 <= k < len(h_cal):
            out[t] = h_cal[k]
        else:
            dy = y - ymid
            if mode == "hold":
                out[t] = mu
            elif mode == "trend":
                out[t] = mu + slope * dy
            else:  # damp
                w = 0.5 ** (max(y - years[-1], 0) / 30.0)
                out[t] = mu + slope * dy * w
    return np.clip(out, 0.0, 1.0)


def loss_from_hazard(h_age):
    """由年龄危险率序列算逆转概率、条件均值 Δ、E[Δ]，及分段占比。

    年内按常数危险率，故第 t 年内逆转的概率
      q_t = S(t) * (1 - exp(-h_t))
    取年中 t+0.5 作该年的逆转时点。
    """
    T = len(h_age)
    tmid = np.arange(T) + 0.5
    cumH = np.concatenate([[0.0], np.cumsum(h_age)])
    S = np.exp(-cumH[:T])
    q = S * (1.0 - np.exp(-h_age))
    d = delta(tmid)
    p_rev = float(q.sum())
    EΔ = float((q * d).sum())
    cond = EΔ / p_rev if p_rev > 0 else 0.0
    bins = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 100)]
    rows = []
    for lo, hi in bins:
        m = (tmid >= lo) & (tmid < hi)
        ev = float(q[m].sum())
        ls = float((q[m] * d[m]).sum())
        rows.append((lo, hi, ev / p_rev if p_rev else 0,
                     float(d[m].mean()), ls / EΔ if EΔ else 0))
    return dict(p_rev=p_rev, EΔ=EΔ, cond=cond, rows=rows, q=q, d=d)


say("=" * 78)
say("49 — 用澳洲实测危险率算冷却损失")
say("=" * 78)
say()
say(f"T_H = {T_H:.0f} 年，Ψ(T_H) = {float(Psi(T_H)):.4f}")
say(f"数据 {YEAR0}–2024（35 个火年），尺度 {COARSE//1000} km")
say()

say("-" * 78)
say("一　年危险率有没有趋势（这决定 28/29 那组递增假设站不站得住）")
say("-" * 78)
frac, years = build_frac()
nburn = (frac > 0).sum(axis=0)
keep = nburn >= 1
M = int(keep.sum())
say(f"  有效格 {M:,}")
h_cal = frac[:, keep].mean(axis=1).astype(float)     # 全域年均危险率
t_all = trend_test(h_cal, years, "全部 Bushfire")
say()

frac_big, years_big = build_frac(min_area_ha=1000)
hb = frac_big[:, keep].mean(axis=1).astype(float)
t_big = trend_test(hb, years_big, "仅 ≥1000 ha 的火场（控记录改善）")
say()
say("  若小火那组显著而大火那组不显著，趋势多半来自记录改善而非真实变化。")
say()

say("-" * 78)
say("二　实测的分段常数危险率（节点与 28/29 同，便于对照）")
say("-" * 78)
say(f"  节点 {KNOTS.tolist()}")
say()
say("  记录只有 35 年，故第三段（50–100 yr）全部靠外推，")
say("  第二段（20–50 yr）部分靠外推。下表标出每段的观测支撑。")
say()
say(f"{'起始年':>8}{'外推':>7}{'段1 h':>10}{'段2 h':>10}{'段3 h':>10}"
    f"{'观测覆盖':>10}")
STARTS = [1990, 2000, 2010, 2024]
for st in STARTS:
    for mode in ("hold", "trend", "damp"):
        ha = age_hazard(h_cal, years, st, mode, t_all["mu"], t_all["slope"])
        seg = [float(ha[int(KNOTS[i]):int(KNOTS[i + 1])].mean())
               for i in range(3)]
        cov = min(max(years[-1] - st + 1, 0), int(T_H)) / T_H
        say(f"{st:>8}{mode:>7}{seg[0]:>10.5f}{seg[1]:>10.5f}"
            f"{seg[2]:>10.5f}{cov:>9.0%}")
say()

say("-" * 78)
say("三　冷却损失：实测危险率 vs 28/29 的假设值")
say("-" * 78)
ASSUMED = np.array([0.002, 0.006, 0.012])


def pc_to_age(hseg):
    out = np.empty(int(T_H))
    for i in range(3):
        out[int(KNOTS[i]):int(KNOTS[i + 1])] = hseg[i]
    return out


say(f"{'口径':<26}{'p_rev':>8}{'E[Δ]':>10}{'E[Δ|逆转]':>11}"
    f"{'占Ψ(T_H)':>10}")
ref = loss_from_hazard(pc_to_age(ASSUMED))
say(f"{'28/29 的假设值':<26}{ref['p_rev']:>8.4f}{ref['EΔ']:>10.4f}"
    f"{ref['cond']:>11.4f}{ref['cond']/float(Psi(T_H)):>10.1%}")
tab = {}
for st in STARTS:
    for mode in ("hold", "trend", "damp"):
        ha = age_hazard(h_cal, years, st, mode, t_all["mu"], t_all["slope"])
        r = loss_from_hazard(ha)
        tab[(st, mode)] = r
        say(f"{f'澳洲 {st} 开工 · {mode}':<26}{r['p_rev']:>8.4f}"
            f"{r['EΔ']:>10.4f}{r['cond']:>11.4f}"
            f"{r['cond']/float(Psi(T_H)):>10.1%}")
say()

say("-" * 78)
say("四　时点分布与权重差（重算那个「13 倍」）")
say("-" * 78)


def weight_table(r, label):
    say(f"  {label}")
    say(f"{'时点区间':<14}{'事件占比':>10}{'平均 Δ':>10}{'占总损失':>10}"
        f"{'单位权重':>10}")
    for lo, hi, ev, dm, ls in r["rows"]:
        w = ls / ev if ev > 0 else np.nan
        say(f"{f'{lo}–{hi} yr':<14}{ev:>10.1%}{dm:>10.2f}{ls:>10.1%}"
            f"{w:>10.2f}")
    first = r["rows"][0]
    last = r["rows"][-1]
    if first[2] > 0 and last[2] > 0:
        ratio = (first[4] / first[2]) / (last[4] / last[2])
        say(f"  首末段单位事件权重之比 = {ratio:.1f} 倍")
    say()
    return ratio if first[2] > 0 and last[2] > 0 else np.nan


r_assumed = weight_table(ref, "28/29 的假设危险率")
r_au = weight_table(tab[(1990, "damp")], "澳洲实测（1990 开工 · damp）")
r_au24 = weight_table(tab[(2024, "hold")], "澳洲实测（2024 开工 · hold）")
say(f"  那个「13 倍」的来源是假设危险率，实测重算为 "
    f"{r_au:.1f} 倍（1990·damp）与 {r_au24:.1f} 倍（2024·hold）。")
say()
say("  注意首末段的单位权重之比在危险率为常数时就已经很大——")
say(f"  因为 Δ 本身随时点下降（Δ(10)/Δ(90) = "
    f"{float(delta(10))/float(delta(90)):.1f}）。")
say("  所以这个比值主要反映 Δ 的形状，不是危险率的递增。")
say("  28/29 的递增假设只是把它进一步放大。")
say()

say("-" * 78)
say("五　空间异质性：逐格的 E[Δ]（组合优化的输入）")
say("-" * 78)
hc = frac[:, keep].mean(axis=0).astype(float)      # 每格的时间平均危险率
say(f"  每格危险率：中位 {100*np.median(hc):.4f}%/年   "
    f"95 分位 {100*np.percentile(hc, 95):.4f}%/年   "
    f"最大 {100*hc.max():.4f}%/年")
EΔ_cell = np.array([loss_from_hazard(np.full(int(T_H), h))["EΔ"]
                    for h in np.percentile(hc, [5, 25, 50, 75, 95, 99])])
for lab, h, e in zip(["5%", "25%", "50%", "75%", "95%", "99%"],
                     np.percentile(hc, [5, 25, 50, 75, 95, 99]), EΔ_cell):
    say(f"    {lab:>4s} 分位  h = {100*h:.4f}%/年   E[Δ] = {e:.4f}")
say()
say(f"  95 分位格与中位格的 E[Δ] 之比 = {EΔ_cell[4]/EΔ_cell[2]:.1f} 倍")
say("  这个倍数是空间差异化缓冲贡献的直接依据：同一措施放在不同格点，")
say("  百年内的期望冷却损失差这么多。")
say()
say("已写出 out/summary_49.txt")
LOG.close()
