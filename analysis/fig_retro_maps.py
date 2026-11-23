"""新图：加州与澳大利亚回溯检验的空间分布（不改 res_10 / res_10b）。
  每行一个地区，四列：训练期年均过火比例（定缓冲时已知的记录）、检验期年均过火比例、二者之差、最大火年
  加州：CAL FIRE 火灾周界（全部土地，同 res_10 b），逐年并集栅格化到 1 km（EPSG:3310），汇总到 10 km；训练 2000–2009，检验 2010–2024，最大火年 2020
  澳洲：Geoscience Australia 火灾范围（脚本 80，16 km，EPSG:3577，只算林地格点，不含北领地）；训练 1990–1999，检验 2000–2023，最大火年 2019（2019 年 7 月至 2020 年 6 月）
输出：out/fig/res_10c_retro_maps.png；栅格缓存 out/ca_burn_1km_10km.npz
"""
import os
import importlib.util as ilu
import numpy as np
import pyogrio
import shapely
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform_geom
from matplotlib.colors import LogNorm, TwoSlopeNorm, ListedColormap
from fig_style import plt, SEQ, DIV, INK2, MUTED, note, save


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m80 = _load("m80", "80_au_validation.py")
CAL = "../extracted/calfire/California_Fire_Perimeters_(all).shp"
CNTY = "../protocols/inputs/census/cb_2023_us_county_500k.shp"
CACHE = "out/ca_burn_1km_10km.npz"
CA_YEARS = np.arange(2000, 2025)


def ca_state():
    meta, _, wkb, f = pyogrio.raw.read(CNTY, columns=["STUSPS"])
    g = shapely.union_all(shapely.from_wkb(wkb)[np.array(f[0]) == "CA"])
    return shapely.geometry.shape(transform_geom("EPSG:4269", "EPSG:3310", shapely.geometry.mapping(g)))


def ca_grid():
    """加州逐年过火比例（10 km 格点，占格点面积）与州界内的格点掩膜。"""
    st = ca_state()
    x0, y0, x1, y1 = st.bounds
    R, B = 1000.0, 10
    x0, y1 = np.floor(x0 / 1e4) * 1e4, np.ceil(y1 / 1e4) * 1e4
    W, H = int(np.ceil((x1 - x0) / 1e4)) * B, int(np.ceil((y1 - y0) / 1e4)) * B
    tr = from_origin(x0, y1, R, R)
    inside = rasterize([(shapely.geometry.mapping(st), 1)], out_shape=(H, W), transform=tr, fill=0, dtype="uint8")
    if os.path.exists(CACHE):
        z = np.load(CACHE)
        frac = z["frac"]
    else:
        meta, _, wkb, f = pyogrio.raw.read(CAL, columns=["YEAR_"])
        yr = np.array([int(float(v)) if v not in (None, "") else -1 for v in f[0]])
        geoms = shapely.from_wkb(wkb)
        frac = np.zeros((len(CA_YEARS), H // B, W // B), "float32")
        for k, y in enumerate(CA_YEARS):
            sel = [transform_geom("EPSG:3857", "EPSG:3310", shapely.geometry.mapping(g)) for g in geoms[yr == y] if g is not None and not g.is_empty]
            if not sel:
                continue
            b = rasterize([(g, 1) for g in sel], out_shape=(H, W), transform=tr, fill=0, dtype="uint8") * inside
            frac[k] = b.reshape(H // B, B, W // B, B).mean(axis=(1, 3))
        np.savez_compressed(CACHE, frac=frac, years=CA_YEARS)
    land = inside.reshape(H // B, B, W // B, B).mean(axis=(1, 3)) > 0.5
    ext = (x0, x0 + W * R, y1 - H * R, y1)
    return frac, land, ext, st


def au_grid():
    frac, years, lat, lon, forest, land = m80.au_forest_cells()
    import netCDF4 as nc
    d = nc.Dataset(m80.SPEI)                           # GA 网格在海上为 0 而非缺测；陆地用 SPEI（0.5°，只有陆地）判定
    sla, slo = np.asarray(d["lat"][:]), np.asarray(d["lon"][:])
    v = np.ma.filled(d["spei"][-1].astype("float64"), np.nan) if "spei" in d.variables else None
    il, io = m80.nearest(sla, lat.ravel()), m80.nearest(slo, lon.ravel())
    land = np.isfinite(v[il, io]).reshape(lat.shape) | forest
    ny, nx = frac.shape[1:]
    ext = (m80.E0, m80.E0 + nx * m80.CELL, m80.N1 - ny * m80.CELL, m80.N1)
    return frac, years, forest, land, ext


def panel(ax, val, bg, ext, norm, cmap, title, outline=None):
    ax.imshow(np.where(bg > 0, bg, np.nan), extent=ext, cmap=ListedColormap(["#f1f0ec", "#dcdbd5"]), vmin=1, vmax=2,
              interpolation="nearest", zorder=0)
    im = ax.imshow(val, extent=ext, cmap=cmap, norm=norm, interpolation="nearest", zorder=1)
    if outline is not None:
        for g in (outline.geoms if outline.geom_type == "MultiPolygon" else [outline]):
            x, y = g.exterior.xy
            ax.plot(x, y, color="#a9a8a2", lw=0.6, zorder=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.grid(False)
    ax.set_title(title, fontsize=11, fontweight="bold")
    return im


def fig():
    cf, cland, cext, st = ca_grid()
    af, ay, aforest, aland, aext = au_grid()
    rows = []
    ctr, cte = (CA_YEARS >= 2000) & (CA_YEARS <= 2009), (CA_YEARS >= 2010) & (CA_YEARS <= 2024)
    rows.append(dict(name="California", sub="CAL FIRE perimeters, all land, 10 km", tr=cf[ctr].mean(0) * 100, te=cf[cte].mean(0) * 100,
                     big=cf[CA_YEARS == 2020][0] * 100, bigyr="2020", trl="2000–2009", tel="2010–2024", bg=cland.astype(int) * 2, mask=cland, ext=cext, outline=st,
                     res="Buffer covered 13 of 15 test years (proxy 9)"))
    am = aforest
    atr, ate = (ay >= 1990) & (ay <= 1999), (ay >= 2000) & (ay <= 2023)
    rows.append(dict(name="Australia", sub="Geoscience Australia extents,\nforest cells, 16 km",
                     tr=np.where(am, af[atr].mean(0) * 100, np.nan), te=np.where(am, af[ate].mean(0) * 100, np.nan),
                     big=np.where(am, af[ay == 2019][0] * 100, np.nan), bigyr="2019–20", trl="1990–1999", tel="2000–2023",
                     bg=aland.astype(int) + am.astype(int), mask=am, ext=aext, outline=None, res="Buffer covered 17 of 24 test years (proxy 10)"))
    fig, axs = plt.subplots(2, 4, figsize=(12.5, 7.4), gridspec_kw=dict(height_ratios=(1.0, 0.95)))
    n_rate = LogNorm(0.01, 20)
    n_big = LogNorm(0.1, 100)
    n_diff = TwoSlopeNorm(0.0, -2.0, 5.0)
    ims = {}
    for r, R in enumerate(rows):
        tr = np.where(R["mask"] & (R["tr"] > 0), R["tr"], np.nan)
        te = np.where(R["mask"] & (R["te"] > 0), R["te"], np.nan)
        big = np.where(R["mask"] & (R["big"] > 0), R["big"], np.nan)
        dif = np.where(R["mask"], R["te"] - R["tr"], np.nan)
        L = "abcd" if r == 0 else "efgh"
        ims["rate"] = panel(axs[r, 0], tr, R["bg"], R["ext"], n_rate, SEQ, f"{L[0]}  {R['name']}, training {R['trl']}\nmean burned, % per year", R["outline"])
        panel(axs[r, 1], te, R["bg"], R["ext"], n_rate, SEQ, f"{L[1]}  Test {R['tel']}\nmean burned, % per year", R["outline"])
        ims["diff"] = panel(axs[r, 2], np.clip(dif, -2, 5), R["bg"], R["ext"], n_diff, DIV, f"{L[2]}  Test minus training\npercentage points per year", R["outline"])
        ims["big"] = panel(axs[r, 3], big, R["bg"], R["ext"], n_big, SEQ, f"{L[3]}  Largest test year, {R['bigyr']}\nburned, % of cell", R["outline"])
        tot_tr, tot_te = np.nanmean(np.where(R["mask"], R["tr"], np.nan)), np.nanmean(np.where(R["mask"], R["te"], np.nan))
        R["txt"] = f"{R['sub']}\nMean over cells: {tot_tr:.2f} → {tot_te:.2f} % per year\n{R['res']}"
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.13, wspace=0.04, hspace=0.32)
    axs[1, 0].text(0.5, 0.80, "Northern Territory:\nnot in the record", transform=axs[1, 0].transAxes, fontsize=7, color=MUTED, ha="center", va="center")
    for k, (key, lab) in enumerate((("rate", "Mean burned, % per year (columns 1–2)"), ("diff", "Test minus training, percentage points per year"),
                                    ("big", "Burned in the largest year, % of cell"))):
        col = {0: (0.02, 0.47), 1: (0.515, 0.22), 2: (0.765, 0.22)}[k]
        cax = fig.add_axes([col[0], 0.075, col[1], 0.02])
        cb = fig.colorbar(ims[key], cax=cax, orientation="horizontal", extend="both")
        cb.set_label(lab, fontsize=10, color=INK2, fontweight="bold")
        cb.ax.tick_params(labelsize=9)
    save(fig, "res_10c_retro_maps")


if __name__ == "__main__":
    fig()
