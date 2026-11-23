"""结果图（三）：res_13 用真实登记记录的回溯押金检验（脚本 102）。
  a 太平洋三州 29 个 CARB 项目：观测注销（发证碳的累计比例）、实缴押金、协议隐含的期望消耗路径、框架事前预测的 90% 区间、框架事前押金
  b 其他州 39 个项目：观测注销、实缴押金、协议隐含路径
"""
import re
import numpy as np
from fig_style import plt, CAT, BLUE, INK, INK2, MUTED, NEUTRAL, read, end_label, note, save


def exposure(years, start, end=2022):
    lo = np.clip(start - years, 0, 1)
    return np.where(years + 1 <= start, 0.0, np.where(years >= start, 1.0, 1 - lo)) * (years <= end)


def fig13():
    z = np.load("out/wu/registry_pool_retro.npz", allow_pickle=True)
    yrs, I, B, cum, pac, start = z["years"], z["I"], z["B"], z["cum"], z["pac"], z["start"]
    E = np.array([exposure(yrs, s) for s in start])
    imp = B[:, None] * np.cumsum(E, 1) / 100
    txt = "\n".join(read("102"))
    fbx = [float(x) for x in re.search(r"0\.162 时 ([\d.]+)% / ([\d.]+)% / ([\d.]+)%", txt).groups()]
    x = yrs                                                  # 累计到该年年末
    keep = x >= 2012
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.0), sharey=True)
    for ax, gm, title, key in ((axs[0], pac, f"a  {int(pac.sum())} projects in California, Oregon and Washington", "pac"),
                               (axs[1], ~pac, f"b  {int((~pac).sum())} projects in other states", None)):
        Ig = I[gm].sum()
        obs = cum[gm].sum(0) / Ig * 100
        if key:
            q = z[f"sim_c_{key}"] / Ig * 100
            ax.fill_between(x[keep], q[0][keep], q[2][keep], color=BLUE[1], alpha=0.6, lw=0, zorder=1,
                            label="Framework, ex-ante prediction of cancellations (90% interval)")
            ax.axhline(fbx[1], color=CAT[0], lw=1.8, ls=(0, (4, 2)), zorder=2)
            end_label(ax, x[keep][0], fbx[1], f"Framework buffer set on 2001–2014 data, c = 0.10: {fbx[1]:.0f}%", dx=2, dy=8, ha="left")
        bl = B[gm].sum() / Ig * 100
        ax.axhline(bl, color=INK2, lw=1.8, zorder=2)
        end_label(ax, x[keep][0], bl, f"Recorded buffer contributions: {bl:.1f}%", dx=2, dy=8, ha="left")
        ax.plot(x[keep], (imp[gm].sum(0) / Ig * 100)[keep], color=MUTED, lw=1.4, ls=(0, (2, 2)), zorder=3,
                label="Expected consumption implied by the ratings")
        ax.plot(x[keep], obs[keep], color=CAT[1], marker="o", ms=4.5, mec="#fcfcfb", mew=1.0, zorder=4,
                label="Observed natural-disturbance loss, cancelled credits")
        end_label(ax, x[keep][-1], obs[keep][-1], f"{obs[keep][-1]:.1f}%", dx=6)
        ax.set_title(title)
        ax.set_xlim(2011.6, 2023.6)
        ax.set_xticks(range(2012, 2023, 2))
        ax.set_xlabel("Year (cumulative to its end)")
        ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=7)
    axs[0].set_ylim(0, max(45, fbx[0] * 1.15))
    axs[0].set_ylabel("Share of credits issued, %")
    note(fig, "CARB forest projects with mapped boundaries (Badgley et al.), counted from the start of their first reporting period; cancellations "
              "approximated as credits issued × cumulative loss of canopy within the boundary (GFC × drivers, 1/12°), a lower bound.\n"
              "Ratings read as century reversal probabilities spread evenly over the century. Framework prediction and buffer use only data "
              "from before the start (script 102).")
    fig.tight_layout(rect=(0, 0.08, 1, 1), w_pad=2.0)
    save(fig, "res_13_registry_retro")


if __name__ == "__main__":
    fig13()
