"""141c - Locked holdout test, data step for test B: forest burned area in Australia in fire year 2024.

Downloads Geoscience Australia's Historical Bushfire Boundaries, Version 2.0 (data.gov.au), selects perimeters of
fire type Bushfire with an ignition date in fire year 2024 (July 2024 - June 2025), and grids them exactly as
script 49 (Australian Albers, 2 km raster aggregated to 16 km). The burned area is summed over the forest cells
outside the Northern Territory of script 80. Fire year 2023 is computed the same way from the new release and
compared with the release used in the article.
Usage: python 141c_holdout_australia.py   (HTTPS_PROXY is honoured)
Output: out/holdout/obs/australia_fy2024.json
"""
import glob
import importlib.util as ilu
import json
import os
import zipfile
import numpy as np
import requests


def _load(name, path):
    s = ilu.spec_from_file_location(name, path)
    m = ilu.module_from_spec(s)
    s.loader.exec_module(m)
    return m


URL = "https://d28rz98at9flks.cloudfront.net/149017/149017_00_0.zip"
DEST = "../extracted/australia_gdb_v2"
OUT = "out/holdout/obs/australia_fy2024.json"
# grid of script 49 (its module runs its analysis on import, so the definitions are repeated here)
FINE, FACTOR, CRS_AU = 2000, 8, "EPSG:3577"
E0, E1, N0, N1 = -2_200_000, 2_240_000, -5_040_000, -1_040_000
NX, NY = (E1 - E0) // FINE, (N1 - N0) // FINE


def fire_year(dt64):
    """Fire year July-June, labelled by its starting year (script 49)."""
    y = dt64.astype("datetime64[Y]").astype(int) + 1970
    m = dt64.astype("datetime64[M]").astype(int) % 12 + 1
    return np.where(m >= 7, y, y - 1)


def block_sum(a, k):
    ny, nx = a.shape
    ny2, nx2 = (ny // k) * k, (nx // k) * k
    return a[:ny2, :nx2].reshape(ny2 // k, k, nx2 // k, k).sum(axis=(1, 3))


def fetch():
    os.makedirs(DEST, exist_ok=True)
    z = os.path.join(DEST, "149017_00_0.zip")
    if not os.path.exists(z):
        with requests.get(URL, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(z + ".part", "wb") as fh:
                for b in r.iter_content(1 << 20):
                    fh.write(b)
        os.replace(z + ".part", z)
    if not glob.glob(os.path.join(DEST, "**", "*.gdb"), recursive=True):
        zipfile.ZipFile(z).extractall(DEST)
    return sorted(glob.glob(os.path.join(DEST, "**", "*.gdb"), recursive=True))[0]


def grid_year(gdb, fyear):
    import pyogrio
    from shapely import from_wkb, to_geojson
    from rasterio.features import rasterize
    from rasterio.warp import transform_geom
    from rasterio.transform import from_origin
    pyogrio.set_gdal_config_options({"OGR_ORGANIZE_POLYGONS": "SKIP"})
    info = pyogrio.read_info(gdb)
    cols = [c for c in ("ignition_date", "fire_type") if c in info["fields"]]
    if len(cols) < 2:
        raise SystemExit(f"fields differ from the article's release: {list(info['fields'])}")
    meta, _f, geom, arrs = pyogrio.raw.read(gdb, columns=cols)
    ign, ftype = arrs[0], arrs[1]
    ok = ~np.isnat(ign)
    fy = np.full(len(ign), -1, dtype=np.int64)
    fy[ok] = fire_year(ign[ok])
    sel = ok & (fy == fyear) & (ftype == "Bushfire")
    gj = [json.loads(to_geojson(g)) for g in from_wkb(geom[sel]) if g is not None and not g.is_empty]
    gj = transform_geom(meta["crs"], CRS_AU, gj)
    burn = rasterize([(g, 1) for g in gj], out_shape=(NY, NX), transform=from_origin(E0, N1, FINE, FINE), fill=0, dtype="uint8")
    return block_sum(burn.astype(np.int32), FACTOR) / (FACTOR ** 2), int(sel.sum()), ""


def main():
    gdb = fetch()
    m80 = _load("m80", "80_au_validation.py")
    frac, years, lat, lon, forest, land = m80.au_forest_cells()
    out = {"fire_year": 2024, "unit": "km^2 burned in forest cells", "source": URL, "gdb": os.path.basename(gdb)}
    for fyear in (2023, 2024):
        f, n, _ = grid_year(gdb, fyear)
        assert f.shape == frac.shape[1:], (f.shape, frac.shape)
        out[f"fy{fyear}_forest_km2"], out[f"fy{fyear}_n_perimeters"] = float((f[forest] * 256.0).sum()), n
    out["annual"] = out["fy2024_forest_km2"]
    out["check_fy2023_article_vs_new"] = [float((frac[years == 2023][0][forest] * 256.0).sum()), out["fy2023_forest_km2"]]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
