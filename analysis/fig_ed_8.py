"""Extended Data Figure 8 - Spatially differentiated buffer contributions against the ACR tool (redraw of
res_07_marginal_buffer). Uniform afforestation on the 1,803 pilot cells, SSP3-7.0, t(0, sigma) (12,000 scenarios), carbon units.
a  expected loss of each cell by 2120 (% of credited carbon)
b  marginal buffer contribution at c_b/c_u = 0.10 (ALLOC: normal form mu + z Cov/sd, or the Euler allocation near the quantile)
c  ACR v2.0 buffer rate of each cell (hydrologic risk at the lower end, 0 %)
d  b against c, cell by cell, by state; dashed: equal contributions
Inputs: out/wu/fig_results_t.npz (142), census state boundaries
"""
import numpy as np
import pyogrio
import shapely
from matplotlib.colors import Normalize
from matplotlib.patches import Polygon
import fig_ms_style as S
plt = S.plt
MM = S.MM
FH = 98
ALLOC = "eul"


def states():
    meta, _, wkb, f = pyogrio.raw.read("../protocols/inputs/census/cb_2023_us_county_500k.shp", columns=["STUSPS"])
    st, g = f[0], shapely.from_wkb(wkb)
    out = []
    for s in ("CA", "OR", "WA", "NV", "ID"):
        u = shapely.union_all(g[st == s]).simplify(0.01)
        for p in getattr(u, "geoms", [u]):
            out.append((s in ("CA", "OR", "WA"), np.asarray(p.exterior.coords)))
    return out


def grid(lat, lon, v):
    la0, lo0 = lat.max(), lon.min()
    i = np.rint((la0 - lat) * 6).astype(int)
    j = np.rint((lon - lo0) * 6).astype(int)
    G = np.full((i.max() + 1, j.max() + 1), np.nan)
    G[i, j] = v
    return G, (lo0 - 1 / 12, lo0 + j.max() / 6 + 1 / 12, la0 - i.max() / 6 - 1 / 12, la0 + 1 / 12)


def mapax(ax, Z, v, norm, polys, ylabels):
    for main_, xy in polys:
        ax.add_patch(Polygon(xy, closed=True, fc=S.LAND, ec="none", zorder=0))
    G, ext = grid(Z["lat"], Z["lon"], v)
    im = ax.imshow(G, extent=ext, cmap=S.SEQ, norm=norm, origin="upper", interpolation="nearest", zorder=1)
    for main_, xy in polys:
        ax.plot(xy[:, 0], xy[:, 1], color=S.INK2 if main_ else S.BORDER, lw=0.4 if main_ else 0.3, zorder=2)
    ax.set_xlim(-125, -116.3); ax.set_ylim(32.4, 49.1); ax.set_aspect(1 / np.cos(np.deg2rad(41)))
    ax.set_xticks([-124, -120]); ax.set_xticklabels(["124° W", "120° W"])
    ax.set_yticks([34, 38, 42, 46])
    ax.set_yticklabels([f"{v_}° N" for v_ in (34, 38, 42, 46)] if ylabels else [])
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(True)
    return im


def main():
    Z = np.load("out/wu/fig_results_t.npz")
    mu, mb, acr = Z["mu_t0_k"] * 100, Z[f"{ALLOC}_t0_k"] * 100, Z["acr_lo"]
    polys = states()
    fig = plt.figure(figsize=(S.W2, FH * MM))
    fa = lambda l, b, w, h: fig.add_axes([l / 183, b / FH, w / 183, h / FH])
    nb = Normalize(0, 70)
    ims = []
    for k, (v, key) in enumerate(((mu, "a"), (mb, "b"), (acr, "c"))):
        ax = fa(10 + k * 36, 20, 33, 76)
        ims.append(mapax(ax, Z, v, nb, polys, k == 0))
        S.label(ax, key, x=-0.1 if k else -0.33, y=1.0)
        if k == 0:
            for nm, (x, y) in {"CA": (-120.6, 37.0), "OR": (-121.0, 43.6), "WA": (-120.6, 47.4)}.items():
                ax.text(x, y, nm, fontsize=5.8, color=S.INK2, ha="center", va="center", zorder=3,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
    fig.canvas.draw()
    p0, p2 = fig.axes[0].get_position(), fig.axes[2].get_position()
    cax = fig.add_axes([p0.x0 + 0.01, 11 / FH, p2.x1 - p0.x0 - 0.02, 2.2 / FH])
    S.colorbar(fig, ims[0], cax, "Share of credited carbon (%)")
    # d: scatter
    ax = fa(133, 30, 48, 62)
    st = Z["state"]
    for k, nm in enumerate(("California", "Oregon", "Washington")):
        mk = st == k
        sty = S.style_series(k)
        ax.scatter(acr[mk], mb[mk], s=2.5, marker=sty["marker"], color=sty["color"], alpha=0.45, lw=0, zorder=2,
                   rasterized=True)
        ax.plot([], [], ls="none", marker=sty["marker"], ms=3, color=sty["color"], label=nm)
    ax.plot([0, 100], [0, 100], color=S.INK, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.text(39.7, 37.4, "1:1", fontsize=5.8, color=S.INK2, ha="right", va="top")
    ax.set_xlim(15, 40); ax.set_ylim(0, 70)
    ax.set_xlabel("ACR v2.0 buffer rate (%)")
    ax.set_ylabel("Framework marginal buffer contribution (%)")
    ax.legend(loc="lower right", fontsize=5.8, handletextpad=0.2, borderaxespad=0.2)
    S.label(ax, "d", x=-0.27, y=1.0)
    S.save(fig, "ED_Fig8", raster=True)
    print("corr", np.corrcoef(acr, mb)[0, 1], "median mb", np.median(mb), "median acr", np.median(acr),
          "share mb>acr", (mb > acr).mean(), "share mu>acr", (mu > acr).mean())
    print("corr mb euler", np.corrcoef(Z["mb_t0_k"], Z["eul_t0_k"])[0, 1], "median mb-mu", np.median(mb - mu),
          "indep", np.median(Z["mb_ind_k"] - Z["mu_ind_k"]) * 100)
    for k in range(3):
        print(k, "acr mean", acr[st == k].mean(), "mu mean", mu[st == k].mean())


if __name__ == "__main__":
    main()
