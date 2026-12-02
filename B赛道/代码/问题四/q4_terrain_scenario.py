#!/usr/bin/env python
"""Prepare a labelled exploratory terrain grid for Q4, not a validated flow DEM."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import rasterio
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling, transform as crs_transform
from shapely.geometry import shape, mapping
from shapely.ops import transform, unary_union

OUT = ROOT / "处理后数据" / "问题四" / "二维数据补充"
NODATA = -9999.0


def project(src, dst):
    def f(x, y, z=None):
        xx, yy = crs_transform(src, dst, x, y)
        return (xx, yy) if z is None else (xx, yy, z)
    return f


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--buffer-m", type=int, default=500)
    args = parser.parse_args()
    if args.buffer_m <= 0 or args.buffer_m > 3000:
        raise ValueError("buffer must be within (0,3000] m")
    tiles = [ROOT / "外部数据" / "问题4" / f"HMA_DEM8m_MOS_20170716_tile-{n}.tif"
             for n in (675, 676)]
    dem_path = next((ROOT / "原始数据" / "附件").rglob("DEM.tif"))
    with rasterio.open(tiles[0]) as first:
        crs = first.crs
        tile_origin = first.transform
    geometries = []
    for name in ("UNOSAT_解译宽源区.geojson", "HydroRIVERS_候选河网链.geojson"):
        doc = json.loads((OUT / name).read_text(encoding="utf-8"))
        geometries.extend(shape(f["geometry"]) for f in doc["features"])
    geometry = unary_union([transform(project("EPSG:4326", crs), g) for g in geometries]).buffer(args.buffer_m)
    xmin, ymin, xmax, ymax = geometry.bounds
    # 目标格网对齐原始HMA格网，保留原生像元。
    left = tile_origin.c + math.floor((xmin - tile_origin.c) / 8) * 8
    top = tile_origin.f + math.ceil((ymax - tile_origin.f) / 8) * 8
    width = math.ceil((xmax - left) / 8)
    height = math.ceil((top - ymin) / 8)
    affine = from_origin(left, top, 8, 8)
    shape2 = (height, width)
    inside = geometry_mask([mapping(geometry)], out_shape=shape2,
                           transform=affine, invert=True)
    hma = np.full(shape2, np.nan, np.float32)
    for path in tiles:
        with rasterio.open(path) as ds:
            arr = np.full(shape2, np.nan, np.float32)
            reproject(rasterio.band(ds, 1), arr,
                      src_transform=ds.transform, src_crs=ds.crs,
                      src_nodata=ds.nodata, dst_transform=affine, dst_crs=crs,
                      dst_nodata=np.nan, resampling=Resampling.nearest)
            put = np.isfinite(arr) & ~np.isfinite(hma)
            hma[put] = arr[put]
    with rasterio.open(dem_path) as dem:
        coarse = np.full(shape2, np.nan, np.float32)
        reproject(rasterio.band(dem, 1), coarse,
                  src_transform=dem.transform, src_crs=dem.crs,
                  src_nodata=dem.nodata, dst_transform=affine, dst_crs=crs,
                  dst_nodata=np.nan, resampling=Resampling.bilinear)
    native = inside & np.isfinite(hma)
    filled = inside & ~np.isfinite(hma) & np.isfinite(coarse)
    unfilled = inside & ~native & ~filled
    # 高程差中位数仅为-0.408米，此处不作整体平移。
    z = np.full(shape2, NODATA, np.float32)
    z[native] = hma[native]
    z[filled] = coarse[filled]
    quality = np.zeros(shape2, np.uint8)
    quality[native] = 1
    quality[filled] = 2
    profile = {"driver": "GTiff", "height": height, "width": width,
               "transform": affine, "crs": crs, "compress": "deflate",
               "tiled": True, "blockxsize": 256, "blockysize": 256}
    suffix = "" if args.buffer_m == 500 else f"_{args.buffer_m}m"
    terrain_path = OUT / f"二维情景地形_8m含30m填洞{suffix}.tif"
    with rasterio.open(terrain_path, "w", count=1, dtype="float32",
                       nodata=NODATA, **profile) as dst:
        dst.write(z, 1)
        dst.update_tags(1, meaning="Exploratory terrain only; quality mask required")
    quality_path = OUT / f"二维情景地形_质量标志{suffix}.tif"
    with rasterio.open(quality_path, "w", count=1, dtype="uint8",
                       nodata=0, **profile) as dst:
        dst.write(quality, 1)
        dst.update_tags(1, code_0="outside or unfilled", code_1="native HMA 8m",
                        code_2="attachment7 30m bilinear void fill")
    report = {"terrain": terrain_path.name, "quality": quality_path.name,
              "crs": crs.to_string(), "pixel_m": 8,
              "corridor_buffer_m": args.buffer_m,
              "grid_cells": int(z.size), "corridor_cells": int(inside.sum()),
              "native_hma_cells": int(native.sum()),
              "attachment7_fill_cells": int(filled.sum()),
              "remaining_void_cells": int(unfilled.sum()),
              "hma_fraction_in_corridor": round(float(native.sum() / inside.sum()), 6),
              "fill_fraction_in_corridor": round(float(filled.sum() / inside.sum()), 6),
              "empirical_vertical_shift_applied_m": 0,
              "warning": "Quality=2 cells have 30m source geometry despite 8m output spacing. This terrain is an exploratory scenario, not verified pre-event channel topography or flow depth."}
    (OUT / f"二维情景地形_构建审计{suffix}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
