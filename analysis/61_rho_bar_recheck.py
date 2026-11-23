"""61 — 用两两相关 ρ̄ 重算欧洲（EFDA）、澳洲与美国本土的分散化地板。

为什么（脚本 59 的发现）
----------------------
方案的 M_eff（命题 effective-exact，等投放量、等损失函数）是两两相关的 Rayleigh 商：
    M_eff = M² / Σ_mn ρ_mn = 1 / (1/M + (1 − 1/M)·ρ̄)，ρ̄ 为 m ≠ n 的平均相关，M → ∞ 地板 1/ρ̄。
脚本 17/47/48 与方案 def:common-shock 用的是 ρc = var_year / var_cell，按方差加权：
    ρc = Σ_{m≠n} cov_mn / (M Σ v_m) ≈ ρ̄ · h，h = ((Σσ)²/Σσ² − 1)/(M − 1) ≤ 1。
格点方差不均匀时 h < 1，1/ρc 高估地板。本脚本在原数据、原口径上复现 ρc，
再在同一批格点上算 ρ̄、h 与 M_eff，看方案第 3.6 节引用的数字要改多少。

数据与口径（全部照搬原脚本，不改原脚本）
--------------------------------------
  欧洲  EFDA 因子 1（风倒/甲虫），1985–2023；块内森林像元占比 ≥ 0.2；1 km 与 16.5 km
        （= 脚本 17，方案引用的 0.149 / 0.120 / 0.036 出自这里）
  澳洲  Bushfire 火场，火年 1990–2024，16 km，至少烧过一年的格（= 脚本 47，缓存 npz）
  美国  CarbonPlan fire_terraclimate 年概率，16 km，1984–2018，全域与加州（= 脚本 17）
"""
import os
import gc
import importlib.util as ilu
import numpy as np
import rasterio


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m17 = _load("m17", "17_two_region.py")
m59 = _load("m59", "59_global_correlation.py")
SUMMARY = "out/summary_61.txt"
COUNTRIES = ["czechia", "austria", "slovakia"]
SCALES = [33, 550]                      # × 30 m = 0.99 km / 16.5 km
LOG = []


def say(s=""):
    print(s, flush=True)
    LOG.append(s)


def efda_rates(country, scales=SCALES):
    """与 17.efda_all_scales 相同的条带聚合，但返回逐年块扰动率而不是统计量。"""
    ag = f"{m17.EX}/{country}/disturbance_agent_1985_2023_{country}.tif"
    fm = f"{m17.EX}/{country}/forest_mask_{country}.tif"
    with rasterio.open(fm) as ds:
        H, W = ds.height, ds.width
        fblk = {k: np.zeros((H // k, W // k), dtype=np.int64) for k in scales}
        for r0 in range(0, (H // m17.STRIP) * m17.STRIP, m17.STRIP):
            st = ds.read(1, window=rasterio.windows.Window(0, r0, W, m17.STRIP))
            m17._accum_strip(fblk, None, (st == 1), r0, scales)
            del st
    with rasterio.open(ag) as ds:
        nb = ds.count
        rates = {k: np.full((nb,) + fblk[k].shape, np.nan, dtype=np.float32) for k in scales}
        for bi in range(1, nb + 1):
            hacc = {k: np.zeros_like(fblk[k]) for k in scales}
            for r0 in range(0, (H // m17.STRIP) * m17.STRIP, m17.STRIP):
                st = ds.read(bi, window=rasterio.windows.Window(0, r0, W, m17.STRIP))
                m17._accum_strip(hacc, None, (st == m17.AGENT), r0, scales)
                del st
            for k in scales:
                need = m17.MIN_FRAC * k * k
                with np.errstate(invalid="ignore", divide="ignore"):
                    rates[k][bi - 1] = np.where(fblk[k] >= need, hacc[k] / np.maximum(fblk[k], 1), np.nan)
            del hacc
            gc.collect()
    return rates


def stats(rates, keep_extra=None):
    """rates (T, ny, nx)；只扣格点时间均值。返回原口径 ρc（不扣有限样本项，与 17/47 一致）、
    ρ̄（两两相关平均，扣有限样本项）、h 与按实际 M 的 Rayleigh 商。"""
    T = rates.shape[0]
    ok = np.isfinite(rates).all(axis=0)
    if keep_extra is not None:
        ok &= keep_extra
    R = rates[:, ok].astype(np.float64)
    R = R - R.mean(0, keepdims=True)
    # 原口径复现：17 的 rho_c_from_rates 保留全部有限格（含从未扰动的零方差格）
    rho_c_all = float(np.var(R.mean(axis=1), ddof=1) / (np.mean(np.var(R, axis=0, ddof=0)) * T / (T - 1)))
    M_all = R.shape[1]
    sd = R.std(0, ddof=1)
    R, sd = R[:, sd > 0], sd[sd > 0]          # 相关只对有扰动的格有定义（与 47、59 相同）
    M = R.shape[1]
    var_cell = float(np.mean(sd ** 2))
    var_year = float(np.var(R.mean(axis=1), ddof=1))
    rho_c = var_year / var_cell
    rho_bar = m59.rho_pair(R)
    h = ((sd.sum() ** 2 / (sd ** 2).sum()) - 1) / (M - 1)
    meff_M = 1.0 / (1.0 / M + (1 - 1.0 / M) * rho_bar)
    top5 = np.sort(sd ** 2)[::-1][:max(1, M // 20)].sum() / (sd ** 2).sum()
    return dict(M_all=M_all, rho_c_all=rho_c_all, M=M, T=T, rho_c=rho_c, inv_c=1 / rho_c,
                rho_bar=rho_bar, inv_bar=1 / rho_bar if rho_bar > 0 else np.inf, h=h,
                meff_M=meff_M, top5=top5)


def line(name, scale, s, ref=None):
    r = f"（原文 {ref}）" if ref else ""
    say(f"{name:<12}{scale:>7}  全格 M={s['M_all']:>6,} ρc={s['rho_c_all']:.4f}{r}")
    say(f"{'':<12}{'':>7}  有扰动格 M={s['M']:>6,}  ρc={s['rho_c']:.4f} → 1/ρc {s['inv_c']:6.1f}   "
        f"ρ̄={s['rho_bar']:.4f} → 1/ρ̄ {s['inv_bar']:6.1f}   h={s['h']:.3f}   "
        f"按实际 M 的 M_eff {s['meff_M']:6.1f}   前 5% 格占方差 {s['top5']:.0%}")


def main():
    rows = []
    say("=" * 78)
    say("61 — 用两两相关 ρ̄ 重算分散化地板（原数据、原口径；不改原脚本）")
    say("=" * 78)
    say()
    say("欧洲 EFDA 风倒/甲虫，1985–2023（脚本 17 口径）")
    ref17 = {("czechia", 550): "0.1469", ("austria", 550): "0.1195", ("slovakia", 550): "0.0360",
             ("czechia", 33): "0.0318", ("austria", 33): "0.0170", ("slovakia", 33): "0.0072"}
    for c in COUNTRIES:
        rates = efda_rates(c)
        for k in SCALES:
            s = stats(rates[k])
            line(c, f"{k * 30 / 1000:.1f}km", s, ref17.get((c, k)))
            rows.append((f"欧洲 {c}", f"{k * 30 / 1000:.1f} km", s))
        del rates
        gc.collect()
    say()
    say("澳洲 Bushfire，火年 1990–2024，16 km（脚本 47 口径，缓存 au_frac_bushfire_all.npz）")
    z = np.load("out/au_frac_bushfire_all.npz")
    frac = z["frac"].astype(np.float64)
    burned = (frac > 0).sum(0) >= 1
    s = stats(frac, burned)
    line("澳洲", "16km", s, "0.0324")
    rows.append(("澳洲 Bushfire", "16 km", s))
    say()
    say("美国 CarbonPlan fire_terraclimate，16 km，1984–2018（脚本 17 口径；模型输出）")
    for reg, ref in ((None, "0.2114"), ("CA", "0.4860")):
        a = m17.fire_us_annual(reg)
        s = stats(a)
        line("美国全域" if reg is None else "加州", "16km", s, ref)
        rows.append(("美国 " + ("全域" if reg is None else "加州"), "16 km", s))
    say()
    say("-" * 78)
    say("汇总（项目尺度 16 km 左右）")
    say("-" * 78)
    say(f"{'区域':<16}{'尺度':>8}{'1/ρc（原）':>11}{'1/ρ̄（正）':>11}{'h':>7}{'M_eff(实际M)':>14}")
    for name, sc, s in rows:
        say(f"{name:<16}{sc:>8}{s['inv_c']:>11.1f}{s['inv_bar']:>11.1f}{s['h']:>7.3f}{s['meff_M']:>14.1f}")
    say()
    say("读法")
    say("  · 1/ρ̄ 才是方案 Rayleigh 商在 M → ∞ 的地板；1/ρc 比它高 ρ̄/ρc 倍。ρc ≈ ρ̄·h 只在相关与格点方差无关时成立；高方差格相关更强时，差距小于 1/h")
    say("  · 「全格 ρc」与原文一致说明复现无误；「有扰动格」去掉了从未扰动的零方差格")
    with open(SUMMARY, "w", encoding="utf-8") as fh:
        fh.write("\n".join(LOG) + "\n")


if __name__ == "__main__":
    main()
