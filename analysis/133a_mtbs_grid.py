"""133a - MTBS burned area and high-severity fraction on the Pacific 1/6-degree grid (CA, OR, WA), 2001-2022.

Inputs (all passed as arguments):
  --ref      out/wu/pacific_fire_other_16km.npz (target grid: lat, lon cell centres, years)
  --perims   MTBS composite perimeter shapefile (mtbs_perims_DD.shp, EPSG:4269)
  --states   Census cartographic boundary states shapefile (cb_2023_us_state_500k.shp, may be a /vsizip/ path)
  --sev-dir  cache directory for MTBS annual burn-severity mosaic tiles (GeoTIFF, 1 degree, 1/1200 degree)
  --fetch    download missing severity tiles from the USFS EDW MTBS CONUS ImageServer (HTTPS_PROXY honoured)
  --out      output npz (intermediate; 133b merges it with the ADS layers)

Method:
  A fine lat/lon grid at 1/1200 degree (200 x 200 sub-pixels per 1/6-degree cell) covers the CA/OR/WA bounding box.
  State polygons, MTBS perimeters (union per ignition year, all incident types) and severity class 4 (High) of the
  annual MTBS thematic mosaics are rasterised / sampled on that grid (pixel-centre rule). Sub-pixel areas use the
  spherical band area sin(lat_top) - sin(lat_bottom), so fractions are area-weighted. Cell fraction =
  affected area inside CA/OR/WA / area of the cell inside CA/OR/WA. Cells with no CA/OR/WA area are NaN.

Output arrays (float32 unless noted): mtbs_burned, mtbs_high_severity (years, lat, lon), region_frac (lat, lon:
  fraction of the cell area inside CA/OR/WA), state_frac (3, lat, lon: CA, OR, WA), plus per-state annual totals
  (state_area, mtbs_burned_state, mtbs_high_state in fine-grid area units) and severity class totals.
"""
import argparse
import concurrent.futures as cf
import json
import os
import time
import urllib.parse
import urllib.request

import numpy as np
import pyogrio
import rasterio
import rasterio.features
import shapely
from rasterio.transform import from_origin

F = 200                      # fine pixels per coarse cell side (1/6 deg / 200 = 1/1200 deg)
STATES = ("CA", "OR", "WA")
YEARS = np.arange(2001, 2023)
IMAGESERVER = "https://imagery.geoplatform.gov/iipp/rest/services/Fire_Aviation/USFS_EDW_MTBS_CONUS/ImageServer"
UA = "Mozilla/5.0 (research data download)"


class FineGrid:
    """Fine 1/1200-degree window aligned with the 1/6-degree target grid, covering the given lon/lat bounds."""

    def __init__(self, lat, lon, bounds):
        self.lat, self.lon = np.asarray(lat), np.asarray(lon)
        d = abs(self.lat[1] - self.lat[0])
        assert self.lat[0] > self.lat[-1] and self.lon[1] > self.lon[0] and np.isclose(d, 1 / 6)
        w, s, e, n = bounds
        rows = np.where((self.lat - d / 2 < n) & (self.lat + d / 2 > s))[0]
        cols = np.where((self.lon - d / 2 < e) & (self.lon + d / 2 > w))[0]
        self.r0, self.r1, self.c0, self.c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        self.nr, self.nc = self.r1 - self.r0, self.c1 - self.c0
        self.north = round((self.lat[self.r0] + d / 2) * 6) / 6
        self.west = round((self.lon[self.c0] - d / 2) * 6) / 6
        self.res = 1 / (6 * F)
        self.shape = (self.nr * F, self.nc * F)
        self.transform = from_origin(self.west, self.north, self.res, self.res)
        edges = self.north - np.arange(self.shape[0] + 1) * self.res
        self.w = (np.sin(np.radians(edges[:-1])) - np.sin(np.radians(edges[1:]))).astype("float64")  # row area weight

    def block_sum(self, a):
        """Area-weighted sum of a fine (H, W) array into (nr, nc) cells."""
        out = np.zeros((self.nr, self.nc), "float64")
        for i in range(self.nr):
            b = a[i * F:(i + 1) * F].astype("float64") * self.w[i * F:(i + 1) * F, None]
            out[i] = b.reshape(F, self.nc, F).sum(axis=(0, 2))
        return out

    def state_sum(self, hit, sid, nstate):
        """Area of `hit` pixels per state id (1..nstate)."""
        rows = np.nonzero(hit)[0]
        return np.bincount(sid[hit], weights=self.w[rows], minlength=nstate + 1)[1:]

    def to_full(self, cell):
        """Place a window array (..., nr, nc) into the full target grid with NaN outside."""
        full = np.full(cell.shape[:-2] + (len(self.lat), len(self.lon)), np.nan, "float64")
        full[..., self.r0:self.r1, self.c0:self.c1] = cell
        return full


def read_states(path):
    meta, _, geom, fields = pyogrio.raw.read(path, columns=["STUSPS"])
    abbr = list(fields[0])
    return [shapely.from_wkb(geom[abbr.index(s)]) for s in STATES], meta["crs"]


def state_raster(grid, geoms):
    shapes = [(g, k + 1) for k, g in enumerate(geoms)]
    return rasterio.features.rasterize(shapes, out_shape=grid.shape, transform=grid.transform, fill=0, dtype="uint8")


def burn(grid, geoms):
    if len(geoms) == 0:
        return np.zeros(grid.shape, bool)
    return rasterio.features.rasterize(((g, 1) for g in geoms), out_shape=grid.shape, transform=grid.transform,
                                       fill=0, dtype="uint8").astype(bool)


def region_layers(grid, sid):
    """Region fraction and per-state fraction of each cell (area weighted)."""
    area_cell = grid.block_sum(np.ones(grid.shape, bool))
    st = np.stack([grid.block_sum(sid == k + 1) for k in range(len(STATES))]) / area_cell
    return st.sum(0), st, area_cell


# ---------- MTBS severity mosaic tiles ----------

def http_get(url, tries=6):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read(), r.headers.get("Content-Type", "")
        except Exception as e:                                    # network errors: back off and retry
            if k == tries - 1:
                raise
            time.sleep(5 * (k + 1))
            print(f"  retry {k + 1}: {e}", flush=True)


def catalog(sev_dir, fetch):
    path = os.path.join(sev_dir, "catalog.json")
    if not os.path.exists(path):
        assert fetch, "severity catalog missing; run with --fetch"
        q = urllib.parse.urlencode({"where": "1=1", "outFields": "objectid,name,year", "returnGeometry": "false", "f": "json"})
        body, _ = http_get(f"{IMAGESERVER}/query?{q}")
        with open(path, "wb") as fh:
            fh.write(body)
    with open(path, encoding="utf-8") as fh:
        feats = json.load(fh)["features"]
    return {int(f["attributes"]["year"]): int(f["attributes"]["objectid"]) for f in feats}


def tile_path(sev_dir, year, s, w):
    return os.path.join(sev_dir, str(year), f"sev_{year}_{s:+03d}_{w:+04d}.tif")


def fetch_tile(path, oid, s, w):
    n_px = int(round(1 / (1 / (6 * F))))                          # 1200 pixels per degree
    q = urllib.parse.urlencode({
        "bbox": f"{w},{s},{w + 1},{s + 1}", "bboxSR": 4326, "imageSR": 4326, "size": f"{n_px},{n_px}",
        "format": "tiff", "pixelType": "U8", "interpolation": "RSP_NearestNeighbor",
        "renderingRule": json.dumps({"rasterFunction": "None"}),
        "mosaicRule": json.dumps({"mosaicMethod": "esriMosaicLockRaster", "lockRasterIds": [oid]}), "f": "image"})
    for k in range(4):
        body, ctype = http_get(f"{IMAGESERVER}/exportImage?{q}")
        if "tiff" in ctype:
            tmp = path + ".part"
            with open(tmp, "wb") as fh:
                fh.write(body)
            with rasterio.open(tmp) as src:                          # validate before accepting
                ok = src.shape == (n_px, n_px) and np.allclose([src.transform.c, src.transform.f], [w, s + 1], atol=1e-6)
            if ok:
                os.replace(tmp, path)
                return path
            os.remove(tmp)
        print(f"  bad response for {path}: {ctype} {body[:200]!r}", flush=True)
        time.sleep(10)
    raise RuntimeError(f"failed to fetch {path}")


def tiles_for_year(grid, geoms):
    """1-degree tiles (south, west) of the fine window that intersect the bounding boxes of the given perimeters."""
    s0 = int(round(grid.north - grid.shape[0] * grid.res))
    w0 = int(round(grid.west))
    s_top, e_end = int(np.ceil(grid.north)), int(np.ceil(grid.west + grid.shape[1] * grid.res))
    out = set()
    for g in geoms:
        x0, y0, x1, y1 = g.bounds
        for s in range(max(s0, int(np.floor(y0))), min(s_top, int(np.floor(y1)) + 1)):
            for w in range(max(w0, int(np.floor(x0))), min(e_end, int(np.floor(x1)) + 1)):
                out.add((s, w))
    return sorted(out)


def place_tile(grid, fine, path, s, w):
    """Copy a 1-degree tile into the fine window array (tile rows/cols clipped to the window)."""
    with rasterio.open(path) as src:
        a = src.read(1)
    n_px = a.shape[0]
    r = int(round((grid.north - (s + 1)) / grid.res))
    c = int(round((w - grid.west) / grid.res))
    rr0, cc0 = max(r, 0), max(c, 0)
    rr1, cc1 = min(r + n_px, grid.shape[0]), min(c + n_px, grid.shape[1])
    if rr1 > rr0 and cc1 > cc0:
        fine[rr0:rr1, cc0:cc1] = a[rr0 - r:rr1 - r, cc0 - c:cc1 - c]


def read_perims(path, grid):
    bbox = (grid.west, grid.north - grid.shape[0] * grid.res, grid.west + grid.shape[1] * grid.res, grid.north)
    meta, _, geom, fields = pyogrio.raw.read(path, bbox=bbox, columns=["event_id", "incid_type", "ig_date"])
    c = dict(zip(meta["fields"], fields))
    year = np.array([int(str(d)[:4]) for d in c["ig_date"]])
    geoms = shapely.from_wkb(geom)
    print(f"MTBS perimeters in window: {len(geoms)} (CRS {meta['crs']}), incident types "
          f"{dict(zip(*np.unique(c['incid_type'], return_counts=True)))}", flush=True)
    return geoms, year, c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--perims", required=True)
    ap.add_argument("--states", required=True)
    ap.add_argument("--sev-dir", required=True)
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ref = np.load(a.ref)
    assert np.array_equal(ref["years"], YEARS)
    geoms_st, crs = read_states(a.states)
    bounds = shapely.union_all(geoms_st).bounds
    grid = FineGrid(ref["lat"], ref["lon"], bounds)
    print(f"fine window {grid.shape} at 1/{6 * F} deg, cells rows {grid.r0}:{grid.r1} cols {grid.c0}:{grid.c1}, "
          f"N {grid.north:.4f} W {grid.west:.4f}; states CRS {crs}", flush=True)
    sid = state_raster(grid, geoms_st)
    inreg = sid > 0
    region_frac, state_frac, area_cell = region_layers(grid, sid)
    area_reg = region_frac * area_cell
    state_area = grid.state_sum(inreg, sid, len(STATES))

    geoms, year, _ = read_perims(a.perims, grid)
    os.makedirs(a.sev_dir, exist_ok=True)
    oid = catalog(a.sev_dir, a.fetch)

    ny = len(YEARS)
    burned = np.zeros((ny, grid.nr, grid.nc))
    high = np.zeros((ny, grid.nr, grid.nc))
    burned_st = np.zeros((ny, len(STATES)))
    high_st = np.zeros((ny, len(STATES)))
    sev_cls = np.zeros((ny, 7))                                  # region area by mosaic class 0..6
    sev_in_perim = np.zeros(ny)                                  # area of classes 1-6 inside the perimeter union
    for k, y in enumerate(YEARS):
        gy = geoms[year == y]
        hit = burn(grid, gy) & inreg
        burned[k] = grid.block_sum(hit) / np.where(area_reg > 0, area_reg, 1)
        burned_st[k] = grid.state_sum(hit, sid, len(STATES))

        tiles = tiles_for_year(grid, gy)
        os.makedirs(os.path.join(a.sev_dir, str(y)), exist_ok=True)
        todo = [(tile_path(a.sev_dir, y, s, w), s, w) for s, w in tiles if not os.path.exists(tile_path(a.sev_dir, y, s, w))]
        if todo:
            assert a.fetch, f"{len(todo)} severity tiles missing for {y}; run with --fetch"
            with cf.ThreadPoolExecutor(a.workers) as ex:
                list(ex.map(lambda t: fetch_tile(t[0], oid[int(y)], t[1], t[2]), todo))
        sev = np.zeros(grid.shape, "uint8")
        for s, w in tiles:
            place_tile(grid, sev, tile_path(a.sev_dir, y, s, w), s, w)
        sev[~inreg] = 0
        hs = sev == 4
        high[k] = grid.block_sum(hs) / np.where(area_reg > 0, area_reg, 1)
        high_st[k] = grid.state_sum(hs, sid, len(STATES))
        for cls in range(1, 7):
            m = sev == cls
            sev_cls[k, cls] = (m.sum(1) * grid.w).sum()
        sev_in_perim[k] = ((((sev > 0) & hit).sum(1)) * grid.w).sum()
        print(f"{y}: {len(gy)} perimeters, {len(tiles)} tiles ({len(todo)} fetched), burned "
              f"{burned_st[k].sum() / state_area.sum() * 100:.3f}% , high {high_st[k].sum() / state_area.sum() * 100:.3f}% "
              f"of region; mosaic pixels inside perimeters {sev_in_perim[k] / max(sev_cls[k, 1:].sum(), 1e-12) * 100:.1f}%",
              flush=True)
        del sev, hs, hit

    mask = region_frac > 0
    f32 = lambda x: grid.to_full(np.where(mask, x, np.nan)).astype("float32")
    np.savez_compressed(
        a.out, mtbs_burned=f32(burned), mtbs_high_severity=f32(high),
        region_frac=grid.to_full(region_frac).astype("float32"), state_frac=grid.to_full(state_frac).astype("float32"),
        state_area=state_area, mtbs_burned_state=burned_st, mtbs_high_state=high_st, mtbs_sev_class_area=sev_cls,
        mtbs_sev_in_perim=sev_in_perim, states=np.array(STATES), years=YEARS, lat=ref["lat"], lon=ref["lon"],
        fine_window=np.array([grid.r0, grid.r1, grid.c0, grid.c1]))
    print(f"wrote {a.out}; region cells {int(mask.sum())}", flush=True)


if __name__ == "__main__":
    main()
