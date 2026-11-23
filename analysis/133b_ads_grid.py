"""133b - USDA Forest Service Insect and Disease Survey (IDS / aerial detection survey) mortality on the Pacific
1/6-degree grid (CA, OR, WA), 2001-2022, merged with the MTBS layers from 133a into one npz.

Inputs (all passed as arguments):
  --ref     out/wu/pacific_fire_other_16km.npz (target grid; 'fire' and 'other' used for the correlation statistics)
  --gdb     IDS per-region flat file geodatabase(s), e.g. CONUS_Region5_AllYears.gdb and CONUS_Region6_AllYears.gdb
  --states  Census cartographic boundary states shapefile (same file as given to 133a)
  --mtbs    output npz of 133a_mtbs_grid.py
  --out     merged output npz (float32 arrays (years, lat, lon) plus years, lat, lon)

Selection (layer DAMAGE_AREAS_FLAT_*; points are not used):
  mortality         DAMAGE_TYPE_CODE == 2 ('Mortality'); code 11 'Mortality - Previously Undocumented' is excluded
  insect/disease    DCA_CODE 10000-29999 (FHP insect groups 10000-18999 and disease groups 19000-29999); excluded are
                    fire 30000s, animals 40000s, abiotic 50000s (incl. drought 50003), human 70000s, multi-agent
                    complexes 80000 and unknown 90000s
  bark beetles      DCA_CODE 11000-11999 (FHP 'bark beetles' group, incl. 11000 general and 11900 unknown bark beetle)

Processing: polygons are reprojected from the geodatabase CRS (USGS Albers, NAD83) to lon/lat, rasterised per survey
year on the 1/1200-degree grid of 133a as a union (overlapping polygons and multi-observation duplicates count
once), clipped to CA/OR/WA and aggregated with spherical area weights. Fraction = affected area / cell area inside
CA/OR/WA.
  ads_mortality, ads_bark_beetle            footprint fraction (union of polygon area), all years
  ads_mortality_pctw, ads_bark_beetle_pctw  footprint x PERCENT_MID/100 (per sub-pixel the maximum PERCENT_MID of the
                                            overlapping polygons, i.e. overlaps still count once); only for
                                            region-years where >= 95 % of the selected mortality acres carry a
                                            percent-affected class (DMSM era), NaN otherwise
  ads_surveyed                              fraction of the cell area inside the union of SURVEYED_AREAS polygons
"""
import argparse
import importlib.util as ilu
import os
import re
import warnings

import numpy as np
import pyogrio
import rasterio.features
import rasterio.warp
import shapely
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REGION_OF_STATE = {"CA": 5, "OR": 6, "WA": 6}
DCA_INSECT_DISEASE = (10000, 29999)
DCA_BARK_BEETLE = (11000, 11999)
PCT_VALID_SHARE = 0.95


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


m133a = _load("m133a", os.path.join(HERE, "133a_mtbs_grid.py"))
YEARS = m133a.YEARS


def to_lonlat(geoms, crs):
    """Reproject shapely geometries to EPSG:4269 lon/lat in coordinate chunks."""
    xy = shapely.get_coordinates(geoms)
    out = np.empty_like(xy)
    step = 2_000_000
    for i in range(0, len(xy), step):
        lon, lat = rasterio.warp.transform(crs, "EPSG:4269", xy[i:i + step, 0], xy[i:i + step, 1])
        out[i:i + step, 0], out[i:i + step, 1] = lon, lat
    return shapely.set_coordinates(geoms.copy(), out)


def layer_name(gdb, prefix):
    names = [n for n, _ in pyogrio.list_layers(gdb) if n.upper().startswith(prefix)]
    assert len(names) == 1, (gdb, prefix, names)
    return names[0]


def read_damage(gdbs):
    cols = ["REGION_ID", "SURVEY_YEAR", "DCA_CODE", "DCA_COMMON_NAME", "DAMAGE_TYPE_CODE", "PERCENT_MID", "AREA_TYPE", "ACRES"]
    where = f"SURVEY_YEAR >= {YEARS[0]} AND SURVEY_YEAR <= {YEARS[-1]} AND DAMAGE_TYPE_CODE = 2"
    parts = []
    for gdb in gdbs:
        lay = layer_name(gdb, "DAMAGE_AREAS_FLAT")
        meta, _, geom, fields = pyogrio.raw.read(gdb, layer=lay, where=where, columns=cols)
        c = dict(zip(meta["fields"], fields))
        c["geom"] = to_lonlat(shapely.from_wkb(geom), meta["crs"])
        reg = re.search(r"Region(\d+)", os.path.basename(gdb.rstrip("/\\")))
        assert reg, f"cannot tell the FS region of {gdb} from its name"
        c["SRC_REGION"] = np.full(len(c["geom"]), int(reg.group(1)))   # region of the source file (REGION_ID can differ)
        print(f"{os.path.basename(gdb)}:{lay}: {len(c['geom'])} mortality polygons {YEARS[0]}-{YEARS[-1]}, "
              f"area types {dict(zip(*np.unique(c['AREA_TYPE'].astype(str), return_counts=True)))}", flush=True)
        parts.append(c)
    keys = cols + ["geom", "SRC_REGION"]
    return {k: np.concatenate([p[k] for p in parts]) for k in keys}


def read_surveyed(gdbs):
    parts_g, parts_y = [], []
    for gdb in gdbs:
        lay = layer_name(gdb, "SURVEYED_AREAS_FLAT")
        meta, _, geom, fields = pyogrio.raw.read(gdb, layer=lay, columns=["SURVEY_YEAR"],
                                                 where=f"SURVEY_YEAR >= {YEARS[0]} AND SURVEY_YEAR <= {YEARS[-1]}")
        parts_g.append(to_lonlat(shapely.from_wkb(geom), meta["crs"]))
        parts_y.append(fields[0])
        print(f"{os.path.basename(gdb)}:{lay}: {len(geom)} surveyed-area polygons", flush=True)
    return np.concatenate(parts_g), np.concatenate(parts_y)


def burn_max(grid, geoms, vals):
    """Rasterise integer values so that each sub-pixel keeps the maximum value of the overlapping polygons."""
    o = np.argsort(vals, kind="stable")                           # later shapes overwrite earlier ones
    shapes = ((geoms[i], int(vals[i])) for i in o)
    return rasterio.features.rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8")


def correlations(layer, ref):
    """Pearson and Spearman correlation across cells of the 2001-2022 mean (cells finite in both)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)               # all-NaN cells give NaN means
        a, b = np.nanmean(layer, 0), np.nanmean(ref, 0)
    ok = np.isfinite(a) & np.isfinite(b)
    return stats.pearsonr(a[ok], b[ok])[0], stats.spearmanr(a[ok], b[ok])[0], int(ok.sum())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--gdb", required=True, action="append")
    ap.add_argument("--states", required=True)
    ap.add_argument("--mtbs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ref = np.load(a.ref)
    mt = np.load(a.mtbs)
    geoms_st, _ = m133a.read_states(a.states)
    grid = m133a.FineGrid(ref["lat"], ref["lon"], shapely.union_all(geoms_st).bounds)
    assert np.array_equal(mt["fine_window"], [grid.r0, grid.r1, grid.c0, grid.c1])
    states = list(m133a.STATES)
    sid = m133a.state_raster(grid, geoms_st)
    inreg = sid > 0
    region_frac, state_frac, area_cell = m133a.region_layers(grid, sid)
    assert np.allclose(grid.to_full(region_frac), mt["region_frac"], equal_nan=True, atol=1e-6)
    area_reg = np.where(region_frac > 0, region_frac * area_cell, 1)
    state_area = grid.state_sum(inreg, sid, len(states))

    d = read_damage(a.gdb)
    keep = np.array([g is not None and not g.is_empty for g in d["geom"]])
    d = {k: v[keep] for k, v in d.items()}
    dca = d["DCA_CODE"].astype(int)
    pct = np.nan_to_num(d["PERCENT_MID"].astype(float), nan=0.0)
    sel = {"mortality": (dca >= DCA_INSECT_DISEASE[0]) & (dca <= DCA_INSECT_DISEASE[1]),
           "bark_beetle": (dca >= DCA_BARK_BEETLE[0]) & (dca <= DCA_BARK_BEETLE[1])}
    sv_geom, sv_year = read_surveyed(a.gdb)

    ny, sh = len(YEARS), (grid.nr, grid.nc)
    foot = {k: np.zeros((ny,) + sh) for k in sel}
    pctw = {k: np.full((ny,) + sh, np.nan) for k in sel}
    foot_st = {k: np.zeros((ny, len(states))) for k in sel}
    pctw_st = {k: np.full((ny, len(states)), np.nan) for k in sel}
    surveyed = np.zeros((ny,) + sh)
    surveyed_st = np.zeros((ny, len(states)))
    valid = np.zeros((ny, len(states)), bool)
    pct_share = {}
    for k, y in enumerate(YEARS):
        iy = d["SURVEY_YEAR"] == y
        for r in sorted(set(REGION_OF_STATE.values())):
            m = iy & sel["mortality"] & (d["SRC_REGION"] == r)
            acres = d["ACRES"][m].sum()
            pct_share[(int(y), r)] = float(d["ACRES"][m & (pct > 0)].sum() / acres) if acres > 0 else np.nan
            for j, s in enumerate(states):
                if REGION_OF_STATE[s] == r:
                    valid[k, j] = pct_share[(int(y), r)] >= PCT_VALID_SHARE
        bad_cell = (state_frac[~valid[k]] > 0).any(0) if (~valid[k]).any() else np.zeros(sh, bool)
        for key, m in sel.items():
            g = d["geom"][iy & m]
            hit = m133a.burn(grid, g) & inreg
            foot[key][k] = grid.block_sum(hit) / area_reg
            foot_st[key][k] = grid.state_sum(hit, sid, len(states))
            mp = iy & m & (pct > 0)
            pv = burn_max(grid, d["geom"][mp], np.round(pct[mp])) if mp.any() else np.zeros(grid.shape, "uint8")
            pv[~inreg] = 0
            w = pv.astype("float32") / 100
            pctw[key][k] = np.where(bad_cell, np.nan, grid.block_sum(w) / area_reg)
            rows = np.nonzero(pv)[0]
            ps = np.bincount(sid[pv > 0], weights=grid.w[rows] * w[pv > 0], minlength=len(states) + 1)[1:]
            pctw_st[key][k] = np.where(valid[k], ps, np.nan)
            del hit, pv, w
        hit = m133a.burn(grid, sv_geom[sv_year == y]) & inreg
        surveyed[k] = grid.block_sum(hit) / area_reg
        surveyed_st[k] = grid.state_sum(hit, sid, len(states))
        print(f"{y}: polygons mort {int((iy & sel['mortality']).sum())}, bb {int((iy & sel['bark_beetle']).sum())}; "
              f"region fraction mort {foot_st['mortality'][k].sum() / state_area.sum() * 100:.3f}%, "
              f"bb {foot_st['bark_beetle'][k].sum() / state_area.sum() * 100:.3f}%, surveyed "
              f"{surveyed_st[k].sum() / state_area.sum() * 100:.1f}%; pct share R5 {pct_share[(int(y), 5)]:.3f} "
              f"R6 {pct_share[(int(y), 6)]:.3f}", flush=True)

    mask = region_frac > 0
    f32 = lambda x: grid.to_full(np.where(mask, x, np.nan)).astype("float32")
    out = dict(mtbs_burned=mt["mtbs_burned"], mtbs_high_severity=mt["mtbs_high_severity"],
               ads_mortality=f32(foot["mortality"]), ads_bark_beetle=f32(foot["bark_beetle"]),
               ads_mortality_pctw=f32(pctw["mortality"]), ads_bark_beetle_pctw=f32(pctw["bark_beetle"]),
               ads_surveyed=f32(surveyed), region_frac=mt["region_frac"], state_frac=mt["state_frac"],
               states=np.array(states), years=YEARS, lat=ref["lat"], lon=ref["lon"])
    np.savez_compressed(a.out, **out)
    print(f"wrote {a.out}")
    report(out, ref, state_area, mt, foot_st, pctw_st, surveyed_st, valid, d, sel, pct, states)


def report(out, ref, state_area, mt, foot_st, pctw_st, surveyed_st, valid, d, sel, pct, states):
    """Print the quick statistics as Markdown (pasted into the README)."""
    per_state = {"mtbs_burned": mt["mtbs_burned_state"], "mtbs_high_severity": mt["mtbs_high_state"],
                 "ads_mortality": foot_st["mortality"], "ads_bark_beetle": foot_st["bark_beetle"],
                 "ads_mortality_pctw": pctw_st["mortality"], "ads_bark_beetle_pctw": pctw_st["bark_beetle"],
                 "ads_surveyed": surveyed_st}
    print("\n### Mean annual fraction of state area, 2001-2022 (%)\n")
    print("| layer | " + " | ".join(states) + " | CA+OR+WA | years |")
    print("|---|" + "---|" * (len(states) + 2))
    for k, v in per_state.items():
        fr = v / state_area
        ok = np.isfinite(fr).all(1)
        allr = v[ok].sum(1) / state_area.sum()
        yrs = f"{int(np.isfinite(fr).sum(0).min())}-{int(np.isfinite(fr).sum(0).max())} per state" if not ok.all() else "22"
        print(f"| {k} | " + " | ".join(f"{np.nanmean(fr[:, j]) * 100:.3f}" for j in range(len(states)))
              + f" | {allr.mean() * 100:.3f} | {yrs} |")
    print("\npctw layers: years with percent-affected data per state: "
          + "; ".join(f"{s}: {', '.join(str(y) for y in YEARS[valid[:, j]])}" for j, s in enumerate(states)))

    rf = out["region_frac"]
    print("\n### Cell-years above 1 % and correlation of the 2001-2022 cell means with the GFC layers\n")
    print("| layer | cell-years > 1 % | same, cells with region_frac >= 0.5 | r(fire) Pearson / Spearman | "
          "r(other) Pearson / Spearman | n cells |")
    print("|---|---|---|---|---|---|")
    for k in per_state:
        x = out[k]
        n1 = int(np.nansum(x > 0.01))
        n2 = int(np.nansum((x > 0.01) & (rf >= 0.5)[None]))
        pf, sf, n = correlations(x, ref["fire"])
        po, so, _ = correlations(x, ref["other"])
        print(f"| {k} | {n1} | {n2} | {pf:.3f} / {sf:.3f} | {po:.3f} / {so:.3f} | {n} |")
    print(f"\nregion cells (region_frac > 0): {int((rf > 0).sum())}; with region_frac >= 0.5: {int((rf >= 0.5).sum())}; "
          f"cells with finite GFC fire mean among them: {int((np.isfinite(np.nanmean(ref['fire'], 0)) & (rf > 0)).sum())}")

    print("\n### Damage causal agents of the selected mortality polygons, 2001-2022 (count, acres from ACRES)\n")
    dca = d["DCA_CODE"].astype(int)
    print("| DCA_CODE | DCA_COMMON_NAME | in ads_mortality | in ads_bark_beetle | R5 polygons | R5 acres | R6 polygons | R6 acres |")
    print("|---|---|---|---|---|---|---|---|")
    for c in np.unique(dca):
        m = dca == c
        name = str(d["DCA_COMMON_NAME"][m][0])
        cells = []
        for r in (5, 6):
            mr = m & (d["SRC_REGION"] == r)
            cells += [str(int(mr.sum())), f"{d['ACRES'][mr].sum():.0f}"]
        print(f"| {c} | {name} | {'yes' if sel['mortality'][m][0] else 'no'} | {'yes' if sel['bark_beetle'][m][0] else 'no'} | "
              + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
