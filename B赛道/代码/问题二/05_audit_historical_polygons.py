"""Overlay historical debris-flow catchment polygons with DEM and 2023 land cover.

Produces descriptive evidence only. Unmapped DEM cells are not assumed to be
verified non-events, so this script does not train or score a classifier.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import box, shape
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import shapefile  # noqa: E402

ATT = ROOT / "原始数据" / "附件"
OUT = ROOT / "处理后数据" / "问题二"
SHP = next(ATT.glob("（6）*/*/*.shp"))
DEM = next(ATT.glob("（7）*/DEM.tif"))
LC = next(ATT.glob("（5）*/jilong_LUCD_2023.tif"))


def load_raster(path: Path):
    with Image.open(path) as im:
        arr = np.asarray(im)
        scale = im.tag_v2.get(33550)
        tie = im.tag_v2.get(33922)
        nodata = im.tag_v2.get(42113)
    if arr.ndim != 2 or not scale or not tie:
        raise ValueError(f"Expected single-band north-up GeoTIFF: {path}")
    return arr, float(tie[3]), float(tie[4]), float(scale[0]), float(scale[1]), nodata


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z, x0, y0, sx, sy, z_nodata = load_raster(DEM)
    lc, lx0, ly0, lsx, lsy, lc_nodata = load_raster(LC)
    height, width = z.shape
    extent = box(x0, y0-height*sy, x0+width*sx, y0)
    reader = shapefile.Reader(str(SHP), encoding="gbk", encodingErrors="replace")
    geoms = [shape(s.__geo_interface__) for s in reader.shapes()]
    records = reader.records()
    fields = [f[0] for f in reader.fields[1:]]
    # 使用局部切平面的WGS84近似，与坡度筛查脚本一致。
    mean_lat = y0-height*sy/2
    phi = np.deg2rad(mean_lat)
    a, e2 = 6378137.0, 6.69437999014e-3
    den = np.sqrt(1-e2*np.sin(phi)**2)
    dx = np.pi/180*sx*(a/den)*np.cos(phi)
    dy = np.pi/180*sy*a*(1-e2)/(den**3)
    elevation = z.astype(np.float32)
    valid_z = np.isfinite(elevation) & (elevation != float(z_nodata))
    elevation[~valid_z] = np.nan
    gy, gx = np.gradient(elevation, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    results = []
    covered = np.zeros(z.shape, dtype=bool)
    for i, geom in enumerate(geoms, 1):
        part = geom.intersection(extent)
        rec = {"polygon_id": i, "geometry_type": geom.geom_type,
               "mechanism_type": records[i-1][fields.index("类型")],
               "frequency_grade": records[i-1][fields.index("频率")],
               "source_gully_gradient": records[i-1][fields.index("沟比降")],
               "source_main_gully_length": records[i-1][fields.index("主沟长")],
               "source_relief": records[i-1][fields.index("高差")],
               "polygon_area_deg2": round(float(geom.area), 9),
               "intersects_dem": bool(not part.is_empty), "dem_pixel_count": 0}
        if part.is_empty:
            results.append(rec)
            continue
        xmin, ymin, xmax, ymax = part.bounds
        c0 = max(0, int(np.floor((xmin-x0)/sx))-1)
        c1 = min(width, int(np.ceil((xmax-x0)/sx))+1)
        r0 = max(0, int(np.floor((y0-ymax)/sy))-1)
        r1 = min(height, int(np.ceil((y0-ymin)/sy))+1)
        rr, cc = np.mgrid[r0:r1, c0:c1]
        xx, yy = x0+(cc+.5)*sx, y0-(rr+.5)*sy
        inside = shapely.contains_xy(part, xx, yy) & valid_z[r0:r1,c0:c1]
        rec["dem_pixel_count"] = int(inside.sum())
        if inside.any():
            covered[r0:r1,c0:c1] |= inside
            vals = elevation[r0:r1,c0:c1][inside]
            sl = slope[r0:r1,c0:c1][inside]
            rec.update(elevation_median_m=round(float(np.nanmedian(vals)), 2),
                       elevation_range_m=round(float(np.nanmax(vals)-np.nanmin(vals)), 2),
                       slope_median_deg=round(float(np.nanmedian(sl)), 2),
                       slope_p90_deg=round(float(np.nanquantile(sl,.9)), 2))
            lcc = np.floor((xx[inside]-lx0)/lsx).astype(int)
            lcr = np.floor((ly0-yy[inside])/lsy).astype(int)
            ok = (lcc>=0)&(lcc<lc.shape[1])&(lcr>=0)&(lcr<lc.shape[0])
            codes = lc[lcr[ok],lcc[ok]]
            if lc_nodata is not None:
                codes = codes[codes != int(lc_nodata)]
            counts = Counter(int(v) for v in codes)
            rec["landcover_valid_pixel_count"] = int(len(codes))
            rec["landcover_code_counts"] = json.dumps(dict(sorted(counts.items())),ensure_ascii=False)
        results.append(rec)
    keys = list(dict.fromkeys(k for row in results for k in row))
    with (OUT / "历史灾害范围_DEM土地覆盖叠加.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(results)
    summary={"historical_polygon_count":len(geoms),
             "intersect_dem_polygon_count":sum(x["intersects_dem"] for x in results),
             "polygon_with_valid_dem_pixels":sum(x["dem_pixel_count"]>0 for x in results),
             "unique_dem_pixels_in_any_historical_polygon":int(covered.sum()),
             "valid_dem_pixel_count":int(valid_z.sum()),
             "dem_coverage_fraction_in_historical_polygons":float(covered.sum()/valid_z.sum()),
             "dem_bounds_lonlat":list(extent.bounds), "landcover_year":2023,
             "meaning":"Historical polygons are debris-flow catchment boundaries, not debris-flow footprints or pixel-level positive labels. Descriptive overlap only; no classifier or validation score."}
    (OUT / "历史灾害范围叠加审计.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
