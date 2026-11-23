"""82 — 观测段对照：SPEIbase SPEI-12（CRU TS，Penman–Monteith）与 ERA5 土壤水，1981–2022。

目的
----
1 两者在过去是否一致：同月相关、重旱月份与土壤水干旱月份的重合率
2 过去 40 年里 SPEI 显示的变干是否也出现在土壤水里（脚本 78 的未来分歧在观测段是否已经存在）
3 Canarini et al. 2017 的干旱强度 DI = 土壤含水量相对对照减少的百分比；田间月均土壤水能达到的 DI 是多少，
  是否到得了 meta 回归里的临界值（75% 以下呼吸低于对照约 27%；87% 以上高有机碳土壤呼吸才超过对照）

数据与口径
----------
  ERA5 月均 swvl1–3（0–7、7–28、28–100 cm），../raw/ERA5_SM，0.25°，取与 SPEIbase 0.5° 格点中心重合的点
  根区 = 按层厚加权（7、21、72 cm）的 0–100 cm 平均；表层 = swvl1（与脚本 78 的 mrsos 约 0–10 cm 对应）
  标准化：每个格点、每个日历月，以 1981–2022 为期求均值与 10% 分位
  DI = 100 × (1 − SM / 同日历月多年平均 SM)，只取 SM 低于平均的月份
  陆地 = SPEIbase 有值且 ERA5 土壤水 > 0.01
输出：out/summary_82.txt
"""
import glob
import importlib.util as ilu
import numpy as np
import eccodes
import netCDF4 as nc
import cftime

SPEI = "../spei/spei12.nc"
ERA = "../raw/ERA5_SM"
SUMMARY = "out/summary_82.txt"
Y0, Y1 = 1981, 2022
SPLIT = 2001                                         # 前期 1981–2001，后期 2002–2022


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def read_spei():
    d = nc.Dataset(SPEI)
    lat, lon = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
    t = d["time"]
    dates = cftime.num2date(t[:], t.units)
    idx = [k for k, x in enumerate(dates) if Y0 <= x.year <= Y1]
    assert len(idx) == 12 * (Y1 - Y0 + 1)
    v = np.ma.filled(d["spei"][idx[0]:idx[-1] + 1].astype("float32"), np.nan)
    return v, lat, lon


def read_era5(lat, lon):
    """返回根区与表层 (T, len(lat), len(lon))，取 0.25° 网格上与 0.5° 中心重合的点。"""
    il = np.rint((90.0 - lat) / 0.25).astype(int)
    io = np.rint((lon % 360) / 0.25).astype(int) % 1440
    T = 12 * (Y1 - Y0 + 1)
    rz = np.zeros((T, len(lat), len(lon)), "float32")
    sf = np.zeros((T, len(lat), len(lon)), "float32")
    wt = {"swvl1": 7 / 100, "swvl2": 21 / 100, "swvl3": 72 / 100}
    seen = set()
    for f in sorted(glob.glob(f"{ERA}/swvl_*.grib")):
        with open(f, "rb") as fh:
            while (h := eccodes.codes_grib_new_from_file(fh)) is not None:
                sn = eccodes.codes_get(h, "shortName")
                dd = eccodes.codes_get(h, "dataDate")
                v = eccodes.codes_get_values(h).reshape(721, 1440)
                eccodes.codes_release(h)
                k = (dd // 10000 - Y0) * 12 + (dd // 100 % 100 - 1)
                x = v[il][:, io].astype("float32")
                rz[k] += wt[sn] * x
                if sn == "swvl1":
                    sf[k] = x
                seen.add((k, sn))
    assert len(seen) == 3 * T, len(seen)
    return rz, sf


def per_month(x, mo, fn):
    out = np.empty((12,) + x.shape[1:], "float32")
    for m in range(12):
        out[m] = fn(x[mo == m])
    return out


def corr_cols(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0))


def main():
    m59 = _load("m59", "59_global_correlation.py")
    S, lat, lon = read_spei()
    R, F = read_era5(lat, lon)
    T = S.shape[0]
    mo = np.arange(T) % 12
    yr = Y0 + np.arange(T) // 12
    land = (np.isfinite(S).all(0)) & (R.min(0) > 0.01)
    la2 = np.repeat(lat[:, None], len(lon), 1)
    lo2 = np.repeat(lon[None, :], len(lat), 0)
    S, R, F = S[:, land], R[:, land], F[:, land]
    w = np.cos(np.deg2rad(la2[land]))
    regs = {"全球": np.ones(land.sum(), bool), **{k: f(lo2, la2)[land] for k, f in m59.CONTINENTS.items()}}
    stats = {}
    for nm, X in (("根区", R), ("表层", F)):
        mu = per_month(X, mo, lambda a: a.mean(0))
        sd = per_month(X, mo, lambda a: a.std(0) + 1e-9)
        q10 = per_month(X, mo, lambda a: np.quantile(a, 0.10, axis=0))
        z = (X - mu[mo]) / sd[mo]
        dry = X < q10[mo]
        DI = np.clip(100 * (1 - X / mu[mo]), 0, None)
        stats[nm] = dict(r=corr_cols(S, z), dry=dry, DI=DI)
    Sd = S <= -1.5
    early, late = yr <= SPLIT, yr > SPLIT
    wm = lambda a, mk: float((a[mk] * w[mk]).sum() / w[mk].sum())
    L = ["=" * 78, f"82 — 观测段对照：SPEIbase SPEI-12 与 ERA5 土壤水（{Y0}–{Y1}，0.5°）", "=" * 78,
         f"陆地格点 {int(land.sum())} 个；重旱 = SPEI-12 ≤ −1.5；土壤水干旱 = 低于同日历月的 10% 分位（{Y0}–{Y1}）", "",
         "一　一致性：同月相关（格点中位）与干旱月份的重合",
         f"  {'大区':8s} {'r(SPEI,根区)':>11s} {'r(SPEI,表层)':>11s} {'重旱中根区也干':>13s} {'根区干中SPEI重旱':>15s}"]
    D = stats["根区"]["dry"]
    for nm, mk in regs.items():
        a = (Sd[:, mk] & D[:, mk]).sum()
        L.append(f"  {nm:8s} {np.median(stats['根区']['r'][mk]):11.2f} {np.median(stats['表层']['r'][mk]):11.2f}"
                 f" {a / max(Sd[:, mk].sum(), 1):13.0%} {a / max(D[:, mk].sum(), 1):15.0%}")
    L += ["", f"二　过去 40 年的变化：后期（{SPLIT + 1}–{Y1}）与前期（{Y0}–{SPLIT}）的干旱月份比例（面积加权）",
          f"  {'大区':8s} {'SPEI 重旱 前→后':>15s} {'倍数':>5s} │ {'根区干旱 前→后':>15s} {'倍数':>5s} │ {'表层干旱 前→后':>15s} {'倍数':>5s}"]
    for nm, mk in regs.items():
        f = lambda B: (wm(B[early].mean(0), mk), wm(B[late].mean(0), mk))
        s0, s1 = f(Sd)
        r0, r1 = f(stats["根区"]["dry"])
        q0, q1 = f(stats["表层"]["dry"])
        L.append(f"  {nm:8s} {s0:7.3f}→{s1:.3f} {s1 / s0:5.2f} │ {r0:7.3f}→{r1:.3f} {r1 / r0:5.2f} │ {q0:7.3f}→{q1:.3f} {q1 / q0:5.2f}")
    L += ["", "三　Canarini 干旱强度 DI（土壤含水量比同月多年平均低多少，%）在田间月均尺度上的分布（全部陆地格点 × 月份）",
          f"  {'层':4s} {'DI≥25%':>7s} {'≥50%':>7s} {'≥75%':>7s} {'≥87%':>7s} │ 重旱月份的 DI 中位 / 90% 分位"]
    for nm in ("根区", "表层"):
        DI = stats[nm]["DI"]
        x = DI[Sd]
        L.append(f"  {nm:4s} " + " ".join(f"{np.mean(DI >= t):7.2%}" for t in (25, 50, 75, 87))
                 + f" │ {np.median(x):.0f}% / {np.quantile(x, 0.9):.0f}%")
    L += ["",
          "读法",
          "  · 一节看 SPEI 能否代表土壤水；二节看过去 40 年里 Penman–Monteith 的 SPEI 是否已经比土壤水变干得快",
          "  · 三节：Canarini 的 meta 回归里，呼吸高于对照只在 DI ≥ 87% 且有机碳 ≥ 2% 时出现；75% 以下呼吸比对照低约 27%",
          "  · 月均、0.25° 的土壤水是平均状态，单块土壤、单次干旱的 DI 会更高；但实验室 DI 与田间月均 DI 不是同一个量"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
