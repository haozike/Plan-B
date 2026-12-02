#!/usr/bin/env python
"""Audit the NCDC HMA8mDEM_fillAW3D30 product against Q4 terrain inputs."""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import rasterio
from rasterio.warp import Resampling, reproject, transform as crs_transform
import shapely
from shapely.geometry import Point

import q4_hma_strip_audit as strip_audit

EXT = ROOT / "外部数据" / "问题4"
DATA = ROOT / "处理后数据" / "问题四" / "二维数据补充"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def stats(a, *, differences=True):
    if not len(a):
        return {"n": 0}
    med = float(np.median(a))
    result = {"n": int(len(a)), "median": med,
              "nmad": float(1.4826 * np.median(np.abs(a - med))),
              "p05": float(np.quantile(a, .05)), "p95": float(np.quantile(a, .95))}
    if differences:
        result["within_2m_fraction"] = float(np.mean(np.abs(a) <= 2))
    return result


def main():
    zip_path = next(EXT.glob("*DEM8m数据.zip"))
    tif_path = next(EXT.glob("*DEM8m数据/**/DongLinZangBu_basin_HMA8mDEM_fillAW3D30.tif"))
    with zipfile.ZipFile(zip_path) as zf:
        archive_ok = zf.testzip() is None
        members = [{"name": p.filename, "bytes": p.file_size} for p in zf.infolist()]
    with rasterio.open(DATA / "二维情景地形_8m含30m填洞_1500m.tif") as ds:
        z = ds.read(1)
        aff, crs = ds.transform, ds.crs
    with rasterio.open(DATA / "二维情景地形_质量标志_1500m.tif") as ds:
        quality = ds.read(1)
    domain = quality > 0
    with rasterio.open(tif_path) as ds:
        arr = np.full(z.shape, np.nan, np.float32)
        reproject(rasterio.band(ds, 1), arr, src_transform=ds.transform,
                  src_crs=ds.crs, src_nodata=ds.nodata,
                  dst_transform=aff, dst_crs=crs, dst_nodata=np.nan,
                  resampling=Resampling.bilinear, num_threads=2)
        metadata = {"crs": ds.crs.to_string(), "shape": list(ds.shape),
                    "resolution_m": list(ds.res), "nodata": ds.nodata,
                    "tags": ds.tags(), "band_tags": ds.tags(1)}
    valid = domain & np.isfinite(arr)
    native = quality == 1
    old_fill = quality == 2
    independent = strip_audit.geom_from_geojson(strip_audit.INDEPENDENT, crs)
    port = shapely.geometry.shape(rasterio.warp.transform_geom("EPSG:4326", crs,
                                                              strip_audit.PORT.__geo_interface__))
    at = independent.project(port)
    reach = shapely.ops.substring(independent, at - strip_audit.LENGTH_M, at)
    corridor = domain & strip_audit.mask_geom(reach.buffer(100), z.shape, aff)
    strip_report = json.loads((DATA / "HMA_单景补洞审计.json").read_text(encoding="utf-8"))
    gap = strip_report["longest_gap_downstream_14p2km"]["mosaic_plus_strips"]["top_five_gaps"][0]
    xs, ys = crs_transform("EPSG:4326", crs,
                           [gap["start_lon_lat"][0], gap["end_lon_lat"][0]],
                           [gap["start_lon_lat"][1], gap["end_lon_lat"][1]])
    s1, s2 = [reach.project(Point(x, y)) for x, y in zip(xs, ys)]
    points = shapely.line_interpolate_point(reach, np.arange(min(s1, s2), max(s1, s2) + 4, 4))
    cols = np.floor((shapely.get_x(points) - aff.c) / aff.a).astype(int)
    rows = np.floor((shapely.get_y(points) - aff.f) / aff.e).astype(int)
    inside = (rows >= 0) & (rows < z.shape[0]) & (cols >= 0) & (cols < z.shape[1])
    sampled = np.full(len(rows), np.nan, np.float32)
    sampled[inside] = arr[rows[inside], cols[inside]]
    old_sampled = np.full(len(rows), np.nan, np.float32)
    old_sampled[inside] = z[rows[inside], cols[inside]]
    both = np.isfinite(sampled) & np.isfinite(old_sampled)
    report = {
        "archive_sha256": digest(zip_path), "archive_integrity_ok": archive_ok,
        "zip_members": members, "tif_sha256": digest(tif_path),
        "filename_source_claim": "HMA8mDEM_fillAW3D30; source provenance is not encoded per pixel",
        "raster_metadata": metadata,
        "valid_fraction_full_domain": strip_audit.fraction(valid, domain),
        "valid_fraction_downstream_100m": strip_audit.fraction(valid, corridor),
        "valid_fraction_previous_30m_fill_downstream_100m": strip_audit.fraction(valid, old_fill & corridor),
        "new_minus_previous_hma_mosaic_m": stats(arr[valid & native] - z[valid & native]),
        "new_minus_previous_attachment7_fill_m": stats(arr[valid & old_fill] - z[valid & old_fill]),
        "new_minus_previous_attachment7_fill_downstream_m": stats(arr[valid & old_fill & corridor] - z[valid & old_fill & corridor]),
        "previous_longest_strip_gap": gap,
        "valid_fraction_in_previous_longest_gap_centerline": float(np.isfinite(sampled).mean()),
        "new_raster_centerline_gap_height_m": stats(sampled[np.isfinite(sampled)], differences=False),
        "new_minus_previous_attachment7_height_in_gap_m": stats(sampled[both] - old_sampled[both]),
        "interpretation": "Numeric gap filling does not imply 8m native information: filename says AW3D30 fill and raster has no per-pixel provenance or vertical datum documentation."
    }
    out = DATA / "NCDC_DEM8m实际内容审计.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
