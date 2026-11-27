"""155 - EFFIS burnt area perimeters 2000-2015 for the five Mediterranean countries on the grid of script 77.

The extract obtained from EFFIS on request (EFFIS/WILDFIRE database, 1 February 2000 to 31 December 2015,
Lambert azimuthal equal-area EPSG:3035) has the perimeters of the Rapid Damage Assessment (map_source "modis") for
Portugal, Spain, France, Italy and Greece. They are reprojected to geographic coordinates and gridded exactly as
the public 2016-2025 layer in script 77: perimeters of at least 30 ha, the forest share of each perimeter (broadleaved,
coniferous and mixed forest of CORINE, the fields broadleave, coniferous and mixed_fore), rasterised at 1/480
degree and summed over the cells of 1/6 degree. The result is joined to the 2016-2025 grid of script 77.
Usage: python 155_effis_grid_2000_2015.py <path to the extract .shp>
Output: out/wu/effis_med_16km_2000_2025.npz (burn: (26, ny, nx) forest burned share of the cell area, from the forest share
        of each perimeter; burn_all: all burned area as a share of the cell area; cc; years)
"""
import importlib.util as ilu
import json
import sys
import numpy as np
import pandas as pd
import pyogrio
import shapely
from rasterio.warp import transform_geom


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


OUT = "out/wu/effis_med_16km_2000_2025.npz"
YEARS_EARLY = np.arange(2000, 2016)


def read_extract(path, med):
    meta, _, wkb, arr = pyogrio.raw.read(path, columns=["initialdat", "area_ha", "iso2", "map_source", "broadleave",
                                                        "coniferous", "mixed_fore"])
    f = pd.DataFrame({n: arr[i] for i, n in enumerate(meta["fields"])})
    f["year"] = pd.to_numeric(f.initialdat.astype(str).str[:4], errors="coerce")
    f["AREA_HA"] = pd.to_numeric(f.area_ha, errors="coerce").fillna(0.0)
    lc = ["broadleave", "coniferous", "mixed_fore"]
    for c in lc:
        f[c] = pd.to_numeric(f[c], errors="coerce").fillna(0.0)
    f["fshare"] = np.clip(f[lc].sum(1) / 100.0, 0, 1)
    keep = (f.iso2.isin(med) & f.year.between(YEARS_EARLY[0], YEARS_EARLY[-1])).values
    g = [json.loads(shapely.to_geojson(x)) for x in shapely.from_wkb(wkb[keep])]
    f = f[keep].reset_index(drop=True)
    f["geom"] = transform_geom(meta["crs"], "EPSG:4326", g)                      # GeoJSON, read by rasterize
    keep = np.ones(len(f), bool)
    print(f"five countries: {len(f)} perimeters; sources {f.map_source.value_counts().to_dict()}", flush=True)
    return f


def main(path):
    m77 = _load("m77", "77_effis_med.py")
    G = m77.grid()
    late = np.load(m77.CACHE)
    early = read_extract(path, m77.MED)
    m77.YEARS = YEARS_EARLY
    burn_fs = m77.burn_rasters(G, early)                       # forest share of each perimeter (CORINE)
    early["fshare"] = 1.0
    burn_all = m77.burn_rasters(G, early)                      # all burned area
    m77.YEARS = late["years"]
    recent = m77.read_fires()
    recent["fshare"] = 1.0
    burn_all_late = m77.burn_rasters(G, recent)
    years = np.r_[YEARS_EARLY, late["years"]]
    fs = np.concatenate([burn_fs, late["burn"]])
    al = np.concatenate([burn_all, burn_all_late])
    np.savez_compressed(OUT, burn=fs, burn_all=al, cc=late["cc"], years=years)
    fm = G["forest"] & (late["cc"] > 0)
    for nm, b in (("forest share of the perimeters", fs), ("all burned area in forest cells", al)):
        tot = (b * G["area"][None])[:, fm].sum(1)
        print(f"{nm}, five countries, km2:", dict(zip(years.tolist(), np.round(tot).astype(int).tolist())))


if __name__ == "__main__":
    main(sys.argv[1])
