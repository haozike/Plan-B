#!/usr/bin/env python
"""Empirical HMA/attachment-7 DEM comparison; does not assert datum equivalence."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import reproject, Resampling, transform as crs_transform
from shapely.geometry import shape, mapping
from shapely.ops import transform, unary_union

OUT = ROOT / "处理后数据" / "问题四" / "二维数据补充"
ROI = (85.35, 28.25, 85.54, 28.35)


def project(src, dst):
    def f(x, y, z=None):
        xx, yy = crs_transform(src, dst, x, y)
        return (xx, yy) if z is None else (xx, yy, z)
    return f


def stats(values):
    v = np.asarray(values, dtype=float)
    m = float(np.median(v))
    return {"n": int(v.size), "median_m": round(m, 3),
            "nmad_m": round(float(1.4826 * np.median(np.abs(v - m))), 3),
            "p05_m": round(float(np.percentile(v, 5)), 3),
            "p95_m": round(float(np.percentile(v, 95)), 3)}


def main():
    dem_path = next((ROOT / "原始数据" / "附件").rglob("DEM.tif"))
    with rasterio.open(dem_path) as dem:
        win = rasterio.windows.from_bounds(*ROI, transform=dem.transform)
        win = win.round_offsets().round_lengths().intersection(
            rasterio.windows.Window(0, 0, dem.width, dem.height))
        z = dem.read(1, window=win).astype(np.float32)
        affine = dem.window_transform(win)
        valid_dem = np.isfinite(z) & (z != dem.nodata)
        z[~valid_dem] = np.nan
        hma = np.full(z.shape, np.nan, dtype=np.float32)
        tile_id = np.zeros(z.shape, dtype=np.uint8)
        tile_report = {}
        for number in (675, 676):
            path = ROOT / "外部数据" / "问题4" / f"HMA_DEM8m_MOS_20170716_tile-{number}.tif"
            with rasterio.open(path) as tile:
                arr = np.full(z.shape, np.nan, dtype=np.float32)
                reproject(rasterio.band(tile, 1), arr,
                          src_transform=tile.transform, src_crs=tile.crs,
                          src_nodata=tile.nodata, dst_transform=affine, dst_crs=dem.crs,
                          dst_nodata=np.nan, resampling=Resampling.bilinear)
                good = np.isfinite(arr)
                put = good & ~np.isfinite(hma)
                hma[put] = arr[put]
                tile_id[put] = number - 674
                tile_report[str(number)] = {"valid_reprojected_cells": int(good.sum()),
                                            "used_cells": int(put.sum())}

        # 不使用事件范围或谷底估计高程平移量。
        shapes = []
        for name in ("UNOSAT_解译宽源区.geojson", "HydroRIVERS_候选河网链.geojson"):
            doc = json.loads((OUT / name).read_text(encoding="utf-8"))
            shapes.extend(shape(f["geometry"]) for f in doc["features"])
        to_utm = project("EPSG:4326", "EPSG:32645")
        back = project("EPSG:32645", dem.crs)
        excluded = transform(back, unary_union([transform(to_utm, g) for g in shapes]).buffer(300))
        away = geometry_mask([mapping(excluded)], out_shape=z.shape, transform=affine, invert=False)
        lat = ROI[1] + (ROI[3] - ROI[1]) / 2
        dx = abs(affine.a) * 111320 * np.cos(np.deg2rad(lat))
        dy = abs(affine.e) * 110950
        zy, zx = np.gradient(z, dy, dx)
        slope = np.degrees(np.arctan(np.hypot(zx, zy)))
        common = valid_dem & np.isfinite(hma)
        stable_proxy = common & away & (slope < 20) & (z < 4500)
        delta = hma - z
        if int(stable_proxy.sum()) < 100:
            raise RuntimeError("Too few candidate stable cells")
        median = float(np.median(delta[stable_proxy]))
        residual = delta[stable_proxy] - median
        # 空间分组用于判断统一偏移量是否合理。
        width = z.shape[1]
        height = z.shape[0]
        regions = {}
        for row_name, rs in (("north", slice(0, height // 2)), ("south", slice(height // 2, height))):
            for col_name, cs in (("west", slice(0, width // 2)), ("east", slice(width // 2, width))):
                vals = delta[rs, cs][stable_proxy[rs, cs]]
                regions[f"{row_name}_{col_name}"] = stats(vals) if vals.size else {"n": 0}
        per_tile = {}
        for number in (675, 676):
            vals = delta[stable_proxy & (tile_id == number - 674)]
            per_tile[str(number)] = stats(vals) if vals.size else {"n": 0}
        report = {
            "purpose": "Empirical vertical offset audit, not geodetic datum transformation",
            "hma_vertical_reference": "WGS84 ellipsoid heights per NSIDC product guide",
            "attachment7_vertical_reference": "undocumented in supplied metadata",
            "roi_lonlat": list(ROI), "resolution": "attachment-7 approximately 30 m grid",
            "excluded": "300 m around UNOSAT broad source envelope and HydroRIVERS candidate route",
            "stable_ground_proxy": "slope <20 degrees and DEM elevation <4500 m; land cover and glacier masks unavailable",
            "attachment7_valid_cells": int(valid_dem.sum()),
            "overlap_cells": int(common.sum()),
            "stable_proxy_cells": int(stable_proxy.sum()),
            "raw_hma_minus_attachment7": stats(delta[stable_proxy]),
            "after_global_median_shift": stats(residual),
            "tile_coverage": tile_report,
            "per_tile_stable_proxy": per_tile,
            "spatial_quadrants": regions,
            "caution": "A median difference does not establish common vertical datum or justify deterministic void filling; optical DEM epochs and glacier/snow surfaces differ.",
        }
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "HMA_垂直配准审计.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
