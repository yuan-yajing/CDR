"""119 — 多区域组合：造林冷却随地点变化 —— 反照率抵消与潜在碳密度（Hasler et al. 2024；接 117 主口径：三种机制，土地利用 SSP3-7.0）。

每个格点 s（脚本 119a 的 1/6° 平均）：反照率 CO2e A_s（Mg CO2e/ha，负 = 变暖）、潜在碳储量 C_s = NCI_s − A_s（Walker et al. 2022）、
  抵消比例 a_s = −A_s / C_s
造林每单位的冷却与逆转损失乘以 w_s = k_s (1 − a_s)：
  只加反照率：k_s = 1（每单位碳储量相同）
  反照率 + 碳密度（主）：k_s = C_s / C̄（C̄ = 全部格点平均），造林成本也乘 k_s（每吨成本不变，格点容量按碳储量计）
近似：反照率效应随冠层发展的时间形状与碳储量相同，逆转时随林分一并消失，所以损失按同一因子缩放；
      Hasler 的 CO2e 用百年平均的大气留存比例换算，与本框架的百年冷却口径一致到一阶
a_s ≥ 1（净变暖）的格点 w_s ≤ 0，定价子问题的闭式解自动给 0
敏感性：辐射核的最小 / 最大统计量（A_min、A_max）；只加碳密度
输出：out/summary_119.txt，out/wu/multi_region_albedo.npz
"""
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m117 = _load("m117", "117_multi_region_landuse.py")
m116, m112, m90, m88 = m117.m116, m117.m112, m117.m90, m117.m88
m96 = m112.m96
REG, NR = m116.REG, m116.NR
SUMMARY, OUT = "out/summary_119.txt", "out/wu/multi_region_albedo.npz"
ALB = np.load("out/wu/albedo_hasler_16.npz")


def albedo_cells(c, which="A_med"):
    """格点的反照率 CO2e、潜在碳储量与抵消比例；缺测（Hasler 无值或碳储量 ≤ 0）按大区中位数填补。"""
    i = np.clip(np.floor((90 - c["lat"]) * 6).astype(int), 0, 899)
    j = np.clip(np.floor((c["lon"] + 180) * 6).astype(int), 0, 2159)
    A = ALB[which][i, j].astype("float64")
    C = ALB["NCI"][i, j].astype("float64") - ALB["A_med"][i, j].astype("float64")      # 碳储量与核无关，用中位核反推
    miss = ~(np.isfinite(A) & np.isfinite(C) & (C > 1.0))
    for k in range(NR):
        mk = c["reg"] == k
        ok = mk & ~miss
        A[mk & miss] = np.median(A[ok])
        C[mk & miss] = np.median(C[ok])
    return A, C, -A / C, miss


def solve_w(md, L, w, kc, extra, labels, cost=m112.COST_IPCC, cap_frac=None):
    """同 m112.solve，造林列的冷却、损失乘 w、成本乘 kc；CVaR 上限 = cap_frac × 中性目标（同 116/117）。"""
    cap_frac = m116.CAPF if cap_frac is None else cap_frac
    M = md.M
    bx = m112.cooling_extra()
    caps = {k: m112.CAPREL[k] * M for k in m112.EXTRA}
    bf = w * (md.binf - L.mean(0))
    cols_b, cols_c, labs = [bf, md.bs], [cost["forest"] * kc, np.full(M, cost["soil"])], [labels, labels]
    if extra:
        for j, k in enumerate(m112.EXTRA):
            cols_b.append(np.array([bx[k] * caps[k]]))
            cols_c.append(np.array([cost[k] * caps[k]]))
            labs.append(np.array([labels.max() + 1 + j]))
    b, cvec, lab = np.concatenate(cols_b), np.concatenate(cols_c), np.concatenate(labs)
    Lmat = np.zeros((L.shape[0], len(b)))
    Lmat[:, :M] = L * w[None]
    B_E = 0.25 * M * md.binf
    dec = m96.decompose(Lmat, b, cvec, B_E, cap_frac * B_E, lab)
    if not dec["ok"] or dec["slack"] > 1e-6:
        return None
    u = dec["u"]
    uf, us = u[:M], u[M:2 * M]
    share = {"forest": uf @ bf, "soil": us @ md.bs}
    if extra:
        for j, k in enumerate(m112.EXTRA):
            share[k] = u[2 * M + j] * b[2 * M + j]
    tot = sum(share.values())
    La = (L * w[None]) @ uf
    full = uf @ (w * md.binf) + us @ md.bs + sum(share[k] for k in m112.EXTRA if extra)
    D = full - La
    fc = uf * bf
    return dict(cost=dec["cost"], uf=uf, us=us, share={k: v / tot for k, v in share.items()},
                EL=La.mean() / full, r95=D.mean() / np.quantile(D, 0.05), buf=np.quantile(La, 0.90) / max(La.mean(), 1e-12),
                buf_full=np.quantile(La, 0.90) / full, cost_cell=dec["cost"] / M,
                reg_cool=np.array([fc[md.c["reg"] == k].sum() for k in range(NR)]) / max(fc.sum(), 1e-12),
                ncell=int((uf > 1e-3).sum()))


def uniform_w(md, L, w, idx):
    """在 idx 里 w > 0 的格点上各造林一单位（加权）：期望损失、押金（90% 分位）与无逆转净冷却。"""
    sel = idx[w[idx] > 0]
    La = L[:, sel] @ w[sel]
    return dict(EL=La.mean(), q90=np.quantile(La, 0.90), full=w[sel].sum() * md.binf, n=len(sel))


def diversification_w(md, L, w):
    U = {REG[k]: uniform_w(md, L, w, md.idx[k]) for k in range(NR)}
    U["五区"] = uniform_w(md, L, w, np.arange(md.M))
    sq, se = sum(U[r]["q90"] for r in REG), sum(U[r]["EL"] for r in REG)
    a = U["五区"]
    return U, a["q90"] / sq, (a["q90"] - a["EL"]) / (sq - se)


def row(nm, md, L, w, kc, lab):
    U, dt, du = diversification_w(md, L, w)
    a = U["五区"]
    o2 = solve_w(md, L, w, kc, False, lab)
    o6 = solve_w(md, L, w, kc, True, lab)
    f2 = lambda o: (f"{o['cost_cell']:6.2f} {o['share']['forest']:5.0%} {o['buf']:5.2f} │ " + " ".join(f"{v:4.0%}" for v in o["reg_cool"])) if o else "求解失败"
    f6 = lambda o: (f"{o['share']['forest']:5.0%} {o['cost_cell']:6.2f} │ " + " ".join(f"{v:4.0%}" for v in o["reg_cool"])) if o else "求解失败"
    s = (f"  {nm:24s} │ {a['n']:5d} {a['q90'] / a['full']:6.1%} {dt:5.3f} {du:5.3f} │ {f2(o2)} │ {f6(o6)}")
    return s, U, o2, o6


HDR = (f"  {'情形':24s} │ {'净冷却格点':>5s} {'押金/全额':>6s} {'分散比':>5s} {'非预期':>5s} │ {'两措施 成本/格点':>6s} {'造林':>5s} {'Φ*/E':>5s} │ "
       + " ".join(f"{r:>4s}" for r in REG) + f" │ {'六措施 造林':>5s} {'成本/格点':>6s} │ " + " ".join(f"{r:>4s}" for r in REG))


def main():
    c = m116.cells()
    m117.LUModel(c)
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.9, 1.0)}
    md = m117.LUModel(c, lu=dict(scen=m117.SCEN_MAIN))
    Lm, Cf = m117.losses3(md, 0.9, tables)
    m116.log("117 主口径情景损失")
    lab = m116.labels_for(md, np.arange(md.M), 4)
    A, C, a, miss = albedo_cells(c)
    Alo, _, a_lo, _ = albedo_cells(c, "A_min")
    Ahi, _, a_hi, _ = albedo_cells(c, "A_max")
    k = C / C.mean()
    L = ["=" * 78, f"119 — 多区域组合：反照率抵消与潜在碳密度（Hasler et al. 2024），接 117 主口径（五区 × {m116.N_PER}，土地利用 {m117.SCEN_MAIN}）", "=" * 78,
         f"潜在碳储量 C̄ = {C.mean():.0f} Mg CO2e/ha（全部抽样格点平均）", "",
         f"  {'大区':6s} │ {'缺测':>4s} │ {'C 中位':>6s} {'A 中位':>6s} │ {'抵消 a 中位':>8s} {'a>0.5':>6s} {'a≥1':>6s} │ {'a 中位（核最小 / 最大）':>14s} │ {'w=k(1−a) 中位':>10s}"]
    for kk, r in enumerate(REG):
        i = md.idx[kk]
        L.append(f"  {r:6s} │ {miss[i].mean():4.0%} │ {np.median(C[i]):6.0f} {np.median(A[i]):6.0f} │ {np.median(a[i]):11.2f} {np.mean(a[i] > 0.5):6.0%} "
                 f"{np.mean(a[i] >= 1):6.0%} │ {np.median(a_lo[i]):9.2f} / {np.median(a_hi[i]):4.2f} │ {np.median(k[i] * (1 - a[i])):13.2f}")
    print("\n".join(L), flush=True)
    L += ["", f"  五区合并（CVaR ≤ {m116.CAPF:.0%} × 中性目标）；均匀造林只在净冷却格点（w > 0）上；分区栏 = 造林净冷却的大区份额", HDR]
    one = np.ones(md.M)
    res = {}
    for nm, w, kc in (("117 主口径（不随地点变）", one, one), ("只加反照率（中位核）", 1 - a, one), ("只加碳密度", k, k),
                      ("反照率 + 碳密度（主）", k * (1 - a), k), ("同上，辐射核最小值", k * (1 - a_lo), k), ("同上，辐射核最大值", k * (1 - a_hi), k)):
        s, *res[nm] = row(nm, md, Lm, w, kc, lab)
        L.append(s)
        print(s, flush=True)
        m116.log(nm)
    U, o2, o6 = res["反照率 + 碳密度（主）"]
    L += ["", "  主口径下各大区均匀造林（净冷却格点）：押金 / 无逆转净冷却、期望损失 / 净冷却、净冷却格点数"]
    L += [f"  {r:6s} │ {U[r]['q90'] / U[r]['full']:6.1%} {U[r]['EL'] / U[r]['full']:6.3f} {U[r]['n']:5d}" for r in REG]
    L += ["", "读法",
          "  · a = 反照率变暗折合的 CO2 当量 / 潜在碳储量（Hasler 等的 albedo offset）；a ≥ 1 的格点造林净变暖，最优解不在那里造林",
          "  · 碳密度版里每格点容量按潜在碳储量计、每吨成本不变，所以高碳密度格点每单位冷却多、成本也高，边际成本按吨相同",
          "  · 反照率与碳储量都是成林后的终值；逆转时两者一并消失，所以损失也乘同一因子（一阶近似）",
          "  · 土壤碳与后四种措施不受影响；分区栏是造林净冷却（扣除期望逆转）的大区份额"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")
    np.savez(OUT, regions=np.array(REG), lat=c["lat"], lon=c["lon"], reg=c["reg"], A=A, C=C, a=a, a_lo=a_lo, a_hi=a_hi, k=k, miss=miss,
             p=md.p, uf2=o2["uf"] if o2 else np.nan, uf6=o6["uf"] if o6 else np.nan,
             names=np.array(list(res)),
             reg2=np.array([res[nm][1]["reg_cool"] if res[nm][1] else np.full(NR, np.nan) for nm in res]),
             reg6=np.array([res[nm][2]["reg_cool"] if res[nm][2] else np.full(NR, np.nan) for nm in res]),
             f2=np.array([res[nm][1]["share"]["forest"] if res[nm][1] else np.nan for nm in res]),
             f6=np.array([res[nm][2]["share"]["forest"] if res[nm][2] else np.nan for nm in res]))
    m116.log("完成")


if __name__ == "__main__":
    main()
