"""39b — 图 15 的英文版，供插入 CDR_risk.tex。

内容与 39_bridge_figure.py 相同，仅标签改为英文。分开成独立脚本而非
用 sed 批量替换：中文与 LaTeX 转义混在一起时 sed 容易只改一部分
（第一次尝试仅替换了 2 处），出图后不易察觉。
"""
import os, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out/fig"
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["savefig.bbox"] = "tight"

A0 = 0.2173
AJ = np.array([0.2240, 0.2824, 0.2763])
TAU_J = np.array([394.4, 36.54, 4.304])
CK = np.array([0.4437, 0.3141])
DK = np.array([3.424, 285.0])
DEGEN = 1e-9


def Psi(T):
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
                    tj * (1.0 - np.exp(-T / tj)) - dk * (1.0 - np.exp(-T / dk)))
    return out


C = dict(blue="#1f6fb4", red="#c0392b", green="#2e8b57",
         amber="#b8860b", grey="#777777")

T_H = 100.0
psiH = float(Psi(T_H))

fig = plt.figure(figsize=(11.5, 7.8))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.34, wspace=0.26)
a1 = fig.add_subplot(gs[0, 0])
a2 = fig.add_subplot(gs[0, 1])
a3 = fig.add_subplot(gs[1, :])

# a: cumulative cooling against accounting horizon
TH = np.linspace(1, 500, 600)
for tau, col in ((20.0, C["blue"]), (60.0, C["green"]), (150.0, C["amber"])):
    b = Psi(TH) - Psi(np.maximum(TH - tau, 0.0))
    a1.plot(TH, b, "-", color=col, lw=2, label=r"$\bar\tau$ = %.0f yr" % tau)
    k = int(np.argmax(b))
    a1.plot(TH[k], b[k], "o", color=col, ms=7, mec="#333", mew=0.6)
a1.set_xscale("log")
a1.set_xlabel("Accounting horizon $T_H$ (yr)")
a1.set_ylabel(r"Cumulative cooling $b(T_H;\bar\tau)$")
a1.set_title("a   Longer horizon, less credit", fontsize=10.5, loc="left")
a1.legend(fontsize=8.5)
a1.grid(alpha=0.25, lw=0.6, which="both")

# b: cooling loss against reversal time
tt = np.linspace(0, T_H, 400)
dl = Psi(np.maximum(T_H - tt, 0.0))
a2.plot(tt, dl, "-", color=C["red"], lw=2.2)
a2.fill_between(tt, 0, dl, color=C["red"], alpha=0.12)
for ts in (5, 50, 95):
    dv = float(Psi(max(T_H - ts, 0.0)))
    a2.plot(ts, dv, "o", color=C["red"], ms=7, mec="#333", mew=0.6)
    a2.annotate("$t$=%d\n%.1f" % (ts, dv), xy=(ts, dv),
                xytext=(ts + 4, dv + 1.2), fontsize=8.5, color=C["red"])
a2.set_xlabel("Reversal time $t$ (yr)")
a2.set_ylabel(r"Cooling loss $\Delta(t,T_H)$")
a2.set_title("b   Later reversal, smaller loss", fontsize=10.5, loc="left")
a2.set_xlim(0, T_H)
a2.set_ylim(0, psiH * 1.08)
a2.grid(alpha=0.25, lw=0.6)

# c: the identity
tau_ax = np.linspace(0, T_H, 400)
b_part = psiH - Psi(np.maximum(T_H - tau_ax, 0.0))
a3.fill_between(tau_ax, 0, b_part, color=C["green"], alpha=0.30,
                label=r"Cooling delivered, $b(T_H;\tau)$")
a3.fill_between(tau_ax, b_part, psiH, color=C["red"], alpha=0.22,
                label=r"Destroyed by reversal at $\tau$, $\Delta(\tau,T_H)$")
a3.plot(tau_ax, b_part, "-", color=C["green"], lw=2.2)
a3.axhline(psiH, color="#333", ls="--", lw=1.4)
a3.text(2, psiH * 1.015, r"$\Psi(T_H)$, the permanent-removal total",
        fontsize=9.5, color="#333")

tau_eq = None
for tau in np.linspace(1, 99, 981):
    if psiH - float(Psi(max(T_H - tau, 0.0))) >= psiH / 2:
        tau_eq = tau
        break
for tau, lab in ((44.0, "steadiest for\nmethane, 44 yr"),
                 (tau_eq, "equal split\n%.1f yr" % tau_eq)):
    bv = psiH - float(Psi(max(T_H - tau, 0.0)))
    a3.plot([tau, tau], [0, psiH], ":", color=C["grey"], lw=1.1)
    a3.plot(tau, bv, "o", color="#333", ms=6)
    a3.annotate(lab, xy=(tau, bv), xytext=(tau + 5, bv - 6.0),
                fontsize=8.5, color="#333",
                arrowprops=dict(arrowstyle="->", color="#333", lw=0.9))
a3.set_xlabel(r"Durability or reversal time $\tau$ (yr)")
a3.set_ylabel("Cumulative cooling")
a3.set_title(r"c   $b(T_H;\tau) + \Delta(\tau,T_H) = \Psi(T_H)$",
             fontsize=10.5, loc="left")
a3.set_xlim(0, T_H)
a3.set_ylim(0, psiH * 1.10)
a3.legend(fontsize=9, loc="center right")
a3.grid(alpha=0.22, lw=0.6)

fig.savefig(f"{OUT}/fig15_bridge_en.png")
plt.close(fig)
print(f"已出 {OUT}/fig15_bridge_en.png   equal-split tau = {tau_eq:.1f} yr")
