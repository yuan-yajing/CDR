"""120 — 多区域组合：各大区造林单位成本不同（接 119 主口径：三种机制、反照率与碳密度；成本来自脚本 120a 的 Austin et al. 2020 换算）。

造林成本 = 120 USD/t × 大区倍数 × k_s（k_s 同 119：容量按潜在碳储量）；五区平均倍数为 1，其他措施不变
情形：各区相同（119 主口径）；自身潜力比例（2055 / 2035，x = 0.25 / 0.5 / 0.75）；每公顷等量减排；南美成本 × 0.5 / × 2
两种换算对南美的排序相反（见 summary_120a），所以都作敏感性
输出：out/summary_120.txt
"""
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m119 = _load("m119", "119_multi_region_albedo.py")
m117, m116, m88 = m119.m117, m119.m116, m119.m88
REG, NR = m116.REG, m116.NR
SA = REG.index("南美")
RC = np.load("out/wu/regional_costs.npz")
SUMMARY = "out/summary_120.txt"


def main():
    c = m116.cells()
    m117.LUModel(c)
    tables = {phi: m88.transfer_table(phi) for phi in (0.0, 0.9, 1.0)}
    md = m117.LUModel(c, lu=dict(scen=m117.SCEN_MAIN))
    Lm, Cf = m117.losses3(md, 0.9, tables)
    m116.log("117 主口径情景损失")
    lab = m116.labels_for(md, np.arange(md.M), 4)
    A, C, a, miss = m119.albedo_cells(c)
    k = C / C.mean()
    w = k * (1 - a)
    var = [("各区成本相同（119 主口径）", np.ones(NR))]
    var += [(str(nm), RC["cost"][i] / 120.0) for i, nm in enumerate(RC["names"])]
    sa_lo, sa_hi = np.ones(NR), np.ones(NR)
    sa_lo[SA], sa_hi[SA] = 0.5, 2.0
    var += [("南美成本 × 0.5", sa_lo), ("南美成本 × 2", sa_hi)]
    L = ["=" * 78, f"120 — 多区域组合：各大区造林成本不同（119 主口径：三种机制 + 反照率与碳密度；五区 × {m116.N_PER}）", "=" * 78, "",
         "  各情形的大区成本倍数（造林单位成本 = 120 USD/t × 倍数）：",
         f"  {'情形':26s} │ " + " ".join(f"{r:>5s}" for r in REG)]
    L += [f"  {nm:26s} │ " + " ".join(f"{v:5.2f}" for v in mult) for nm, mult in var]
    L += ["", f"  五区合并（CVaR ≤ {m116.CAPF:.0%} × 中性目标）；分区栏 = 造林净冷却的大区份额", m119.HDR]
    for nm, mult in var:
        s, U, o2, o6 = m119.row(nm, md, Lm, w, k * mult[c["reg"]], lab)
        L.append(s)
        print(s, flush=True)
        m116.log(nm)
    L += ["", "读法",
          "  · 均匀造林与分散比不随成本变；成本只改最优组合",
          "  · 「自身潜力比例」：Q_r 达到其 $100 时减排量 x 倍的碳价；「每公顷等量减排」：每公顷现有林冠达到同一减排量的碳价",
          "  · 两种换算对南美相反：前者南美贵（供给在高价段才展开），后者南美便宜（面积大、生长快）"]
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
