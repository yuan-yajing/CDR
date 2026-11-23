"""79b — 79 的补充：t copula 在组合自身的逆转概率水平上匹配。

79 的「匹配」在年度事件的频率（p = 0.045、0.091）上让 t 与高斯一致；组合的百年逆转概率是 0.10–0.50，
在这个水平上多元 t 的共同尺度因子几乎不起作用（p = 0.5 时阈值为 0，除以尺度因子不改变符号），
所以 79 的差别主要来自「年度极端事件的相关如何换算到百年尺度」，而不是尾部相依本身。
这里改在 p = 0.318（组合格点逆转概率的中部，且是 79 已有表的取值）上匹配：t 与高斯对典型逆转事件的
同时发生频率一致，差别只剩尾部相依。同一设定、同一组随机数。
"""
import importlib.util as ilu
import numpy as np


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m79 = _load("m79", "79_t_copula.py")
m66, m69 = m79.m66, m79.m69
P_MATCH = 0.318
NU = {"欧洲": 4.0, "大洋洲": 2.5}
SUMMARY = "out/summary_79b.txt"


def main():
    rng = np.random.default_rng(79)
    m79.NUS = tuple(sorted(set(NU.values()))) + (np.inf,)
    tables = m79.apparent_tables([P_MATCH], rng)
    S = m69.setup()
    G = rng.standard_normal((S["M"], m66.K))                    # 高斯与 t 两种情形用同一组随机数
    L = ["=" * 78, f"79b — t copula 在组合的逆转概率水平（p = {P_MATCH}）上匹配", "=" * 78, "",
         f"  {'情形':30s} {'状态':>7s} {'参数ρ':>6s}" + "".join(f" {'β=' + format(b, '.2f'):>7s}" for b in m69.BETAS)
         + f" {'Φ*/E[L] .10':>11s} {'.05':>5s}"]
    for reg, nu in NU.items():
        CG = m66.corr_of(S["xy"], m69.latent(reg))
        W = rng.chisquare(nu, m66.K)
        for nm, n_, C, w in (("高斯", np.inf, CG, None),
                             (f"t(ν={nu:g})，在 p = {P_MATCH} 匹配", nu, m79.matched(CG, tables[nu][P_MATCH]), W)):
            loss = m79.losses_t(S, C, G, w, n_)
            r = m79.solve(S, loss)
            s = m69.stats(S, r["u"], loss, C)
            L.append(f"  {reg + ' ' + nm:30s} {r['status']:>7s} {s['rho_mean']:6.3f}" + "".join(f" {s[f'r{b}']:7.2f}" for b in m69.BETAS)
                     + f" {s['phi10']:11.2f} {s['phi05']:5.2f}")
            print(L[-1], flush=True)
    text = "\n".join(L)
    print(text)
    open(SUMMARY, "w", encoding="utf-8").write(text + "\n")


if __name__ == "__main__":
    main()
