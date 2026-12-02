#!/usr/bin/env python
"""Audit whether newly downloaded HMA strip DEMs fill Q4 terrain voids.

This is a coverage and agreement audit, not a terrain merge or hydraulic run.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject, transform as crs_transform, transform_geom
from shapely.geometry import Point, shape
from shapely.ops import substring
import shapely

DATA = ROOT / "处理后数据" / "问题四" / "二维数据补充"
EXT = ROOT / "外部数据" / "问题4"
INDEPENDENT = ROOT / "外部数据" / "问题4_二维准备" / "geo-pera" / "river_centerline.geojson"
PORT = Point(85.37751083772079, 28.278553539886374)
LENGTH_M = 14200.0


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def geom_from_geojson(path: Path, target_crs):
    doc = json.loads(path.read_text(encoding="utf-8"))
    geom = doc["features"][0]["geometry"]
    return shape(transform_geom("EPSG:4326", target_crs, geom))


def mask_geom(geom, shape2, affine):
    return rasterize([(geom, 1)], out_shape=shape2, transform=affine, fill=0).astype(bool)


def fraction(mask, scope):
    n = int(np.count_nonzero(scope))
    return float(np.count_nonzero(mask & scope) / n) if n else None


def longest_gap(mask, affine, line, crs, step_m=8):
    d = np.arange(0, line.length + step_m, step_m)
    xy = shapely.line_interpolate_point(line, np.clip(d, 0, line.length))
    x, y = shapely.get_x(xy), shapely.get_y(xy)
    c = np.floor((x - affine.c) / affine.a).astype(int)
    r = np.floor((y - affine.f) / affine.e).astype(int)
    inside = (r >= 0) & (r < mask.shape[0]) & (c >= 0) & (c < mask.shape[1])
    ok = np.zeros(len(d), bool)
    ok[inside] = mask[r[inside], c[inside]]
    change = np.diff(np.r_[False, ~ok, False].astype(np.int8))
    starts, ends = np.where(change == 1)[0], np.where(change == -1)[0]
    ordered = sorted(zip(starts, ends), key=lambda pair: pair[1] - pair[0], reverse=True)[:5]
    gaps = []
    for start, end in ordered:
        a = line.interpolate(float(min(start * step_m, line.length)))
        b = line.interpolate(float(min(end * step_m, line.length)))
        lon, lat = crs_transform(crs, "EPSG:4326", [a.x, b.x], [a.y, b.y])
        gaps.append({"length_m_approx": float((end - start) * step_m),
                     "start_lon_lat": [lon[0], lat[0]], "end_lon_lat": [lon[1], lat[1]]})
    return {"sample_count": len(d), "valid_fraction": float(ok.mean()),
            "longest_gap_m_approx": gaps[0]["length_m_approx"] if gaps else 0.0,
            "top_five_gaps": gaps}


def main():
    with rasterio.open(DATA / "二维情景地形_8m含30m填洞_1500m.tif") as ds:
        z = ds.read(1)
        aff, crs = ds.transform, ds.crs
        shape2 = z.shape
    with rasterio.open(DATA / "二维情景地形_质量标志_1500m.tif") as ds:
        quality = ds.read(1)
    domain = quality > 0
    native = quality == 1
    fill = quality == 2
    source = geom_from_geojson(DATA / "UNOSAT_解译宽源区.geojson", crs)
    chain = geom_from_geojson(DATA / "HydroRIVERS_候选河网链.geojson", crs)
    independent = geom_from_geojson(INDEPENDENT, crs)
    port = shape(transform_geom("EPSG:4326", crs, PORT.__geo_interface__))
    at = independent.project(port)
    reach = substring(independent, at - LENGTH_M, at)
    scopes = {
        "full_domain_1500m": domain,
        "source_polygon": domain & mask_geom(source, shape2, aff),
        "hydrorivers_100m": domain & mask_geom(chain.buffer(100), shape2, aff),
        "downstream_14p2km_100m": domain & mask_geom(reach.buffer(100), shape2, aff),
    }
    paths = sorted(EXT.glob("HMA_DEM8m_AT_*/*.tif")) + sorted(EXT.glob("HMA_DEM8m_CT_*/*.tif"))
    if len(paths) < 18:
        raise RuntimeError(f"Expected at least 18 strip DEMs, found {len(paths)}")
    union = np.zeros(shape2, bool)
    rows = []
    for path in paths:
        with rasterio.open(path) as ds:
            arr = np.full(shape2, -9999, np.float32)
            reproject(rasterio.band(ds, 1), arr,
                      src_transform=ds.transform, src_crs=ds.crs, src_nodata=ds.nodata,
                      dst_transform=aff, dst_crs=crs, dst_nodata=-9999,
                      resampling=Resampling.nearest, num_threads=2)
            valid = domain & np.isfinite(arr) & (arr != -9999)
            diff = arr[valid & native] - z[valid & native]
            med = float(np.median(diff)) if len(diff) else None
            nmad = float(1.4826 * np.median(np.abs(diff - med))) if len(diff) else None
            newly = valid & fill & ~union
            row = {"name": path.name, "product": "AT" if "_AT_" in path.name else "CT",
                   "bytes": path.stat().st_size, "sha256": sha256(path),
                   "crs": ds.crs.to_string(), "nodata": ds.nodata,
                   "pixel_size_m": [abs(ds.transform.a), abs(ds.transform.e)],
                   "valid_cells_in_domain": int(valid.sum()),
                   "filled_previous_30m_cells": int(np.count_nonzero(valid & fill)),
                   "new_30m_fill_cells_at_this_step": int(newly.sum()),
                   "median_strip_minus_mosaic_m_native_overlap": med,
                   "nmad_strip_minus_mosaic_m_native_overlap": nmad,
                   "native_overlap_cells": len(diff)}
            rows.append(row)
            union |= valid
            print(path.name, "valid", int(valid.sum()), "new", int(newly.sum()), flush=True)
    result = {"model": "HMA strip coverage audit only; no DEM merge or physical simulation",
              "strip_count": len(paths), "strip_products": {"AT": sum(r["product"] == "AT" for r in rows),
                                                          "CT": sum(r["product"] == "CT" for r in rows)},
              "scopes": {}, "individual_strips": rows,
              "longest_gap_downstream_14p2km": {
                  "mosaic": longest_gap(native, aff, reach, crs),
                  "mosaic_plus_strips": longest_gap(native | union, aff, reach, crs)},
              "limitations": ["Strip overlap and bias need co-registration and artifact review before merging heights",
                              "Source polygon is a search window, not an initial thickness field",
                              "Coverage does not supply friction or independent observations"]}
    for name, scope in scopes.items():
        result["scopes"][name] = {
            "cells": int(scope.sum()), "mosaic_native_fraction": fraction(native, scope),
            "strips_valid_fraction": fraction(union, scope),
            "mosaic_or_strips_fraction": fraction(native | union, scope),
            "previous_30m_fill_fraction": fraction(fill, scope),
            "30m_fill_fraction_after_strips": fraction(fill & ~union, scope)}
    out = DATA / "HMA_单景补洞审计.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"scopes": result["scopes"], "gap": result["longest_gap_downstream_14p2km"]},
                     ensure_ascii=False, indent=2), flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
