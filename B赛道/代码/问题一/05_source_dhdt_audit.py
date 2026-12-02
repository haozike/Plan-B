#!/usr/bin/env python
"""Audit attachment-3 dh/dt coverage inside the UNOSAT detachment-zone polygon.

Run: python B赛道/代码/问题一/05_source_dhdt_audit.py
This is a spatial data audit, not an estimate of 2026 triggering conditions.
AI assistance helped draft this script; team review is required for competition use.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

B_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(B_ROOT / "环境" / "b_deps"))
from pyogrio import raw  # noqa: E402
import rasterio  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from rasterio.mask import mask  # noqa: E402
from rasterio.warp import transform_geom  # noqa: E402
from shapely import force_2d, wkb  # noqa: E402
from shapely.geometry import mapping, shape  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

GDB_ZIP = B_ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb.zip"
GDB = GDB_ZIP.with_suffix("")
LAYER = "UNOSAT_Landsat9_20260826_DetachmentZone"
ATTACHMENT3 = B_ROOT / "原始数据" / "附件"
OUT = B_ROOT / "处理后数据" / "问题一" / "04_源区长期高程变化核查"
PERIODS = ("2000-01-01_2005-01-01", "2005-01-01_2010-01-01", "2010-01-01_2015-01-01", "2015-01-01_2020-01-01")


def unique_raster(period: str, kind: str) -> Path:
    if kind == "dhdt":
        name = f"N28E085_{period}_dhdt_UTM45_UTM45.tif"
    else:
        name = f"N28E085_{period}_dhdt_err.tif"
    hits = list(ATTACHMENT3.rglob(name))
    if len(hits) != 1:
        raise RuntimeError(f"Expected one {name}, found {len(hits)}")
    return hits[0]


def read_polygon() -> tuple[dict, dict]:
    if not GDB.is_dir():
        raise FileNotFoundError(f"Unzip official UNOSAT GDB first: {GDB}")
    info = raw.read(GDB, layer=LAYER, force_2d=True)
    meta, _, geometries, values = info
    if len(geometries) != 1:
        raise ValueError(f"Expected one detachment feature, found {len(geometries)}")
    attrs = {str(name): str(col[0]) for name, col in zip(meta["fields"], values)}
    geom_wgs = force_2d(wkb.loads(geometries[0]))
    if not geom_wgs.is_valid:
        raise ValueError("UNOSAT geometry is invalid")
    geom_utm = shape(transform_geom("EPSG:4326", "EPSG:32645", mapping(geom_wgs)))
    return mapping(geom_utm), {"attributes": attrs, "bbox_wgs84": list(geom_wgs.bounds), "area_utm_km2": geom_utm.area / 1e6, "is_valid": geom_wgs.is_valid}


def glacier_overlap(polygon_utm: dict, bbox_wgs84: list[float], version: int) -> tuple[dict, dict]:
    name = f"RGI_V{version}_JilongFlood_Buffer_200km.shp"
    paths = list(ATTACHMENT3.rglob(name))
    if len(paths) != 1:
        raise RuntimeError(f"Expected one {name}, found {len(paths)}")
    _, _, geometries, _ = raw.read(paths[0], bbox=tuple(bbox_wgs84), force_2d=True)
    source = shape(polygon_utm)
    overlaps = []
    for item in geometries:
        if item is None:
            continue
        glacier_utm = shape(transform_geom("EPSG:4326", "EPSG:32645", mapping(wkb.loads(item))))
        clipped = source.intersection(glacier_utm)
        if not clipped.is_empty:
            overlaps.append(clipped)
    combined = unary_union(overlaps) if overlaps else None
    return (mapping(combined) if combined else {}), {
        "inventory_version": version, "source_file": str(paths[0]),
        "selected_glaciers_by_bbox": len(geometries), "overlap_glaciers": len(overlaps),
        "glacier_overlap_km2": combined.area / 1e6 if combined else 0.0,
        "source_polygon_fraction": combined.area / source.area if combined else 0.0,
    }


def audit_raster(path: Path, polygon: dict, all_touched: bool) -> tuple[dict, np.ndarray, np.ndarray]:
    with rasterio.open(path) as ds:
        if str(ds.crs) != "EPSG:32645":
            raise ValueError(f"Unexpected raster CRS: {ds.crs} in {path}")
        cropped, affine = mask(ds, [polygon], crop=True, filled=False, all_touched=all_touched)
        arr = cropped[0]
        inside = geometry_mask([polygon], out_shape=arr.shape, transform=affine, invert=True, all_touched=all_touched)
        valid = inside & ~np.ma.getmaskarray(arr) & np.isfinite(np.asarray(arr))
        data = np.asarray(arr, dtype=float)
        values = data[valid]
        record = {
            "file": str(path), "crs": str(ds.crs), "pixel_m": [abs(ds.res[0]), abs(ds.res[1])],
            "nodata": ds.nodata, "raster_unit_tag": ds.tags().get("units", ""),
            "polygon_pixels": int(inside.sum()), "valid_pixels": int(valid.sum()),
            "valid_fraction": float(valid.sum() / inside.sum()) if inside.any() else None,
            "mean": float(values.mean()) if len(values) else None,
            "median": float(np.median(values)) if len(values) else None,
            "minimum": float(values.min()) if len(values) else None,
            "maximum": float(values.max()) if len(values) else None,
            "negative_fraction_of_valid": float((values < 0).mean()) if len(values) else None,
        }
    return record, valid, values


def main() -> None:
    polygon, source = read_polygon()
    rows = []
    for period in PERIODS:
        for all_touched in (False, True):
            dhdt, _, _ = audit_raster(unique_raster(period, "dhdt"), polygon, all_touched)
            err, _, _ = audit_raster(unique_raster(period, "error"), polygon, all_touched)
            rows.append({"period": period, "all_touched": all_touched,
                         "polygon_pixels": dhdt["polygon_pixels"], "dhdt_valid_pixels": dhdt["valid_pixels"],
                         "dhdt_valid_fraction": dhdt["valid_fraction"], "dhdt_mean": dhdt["mean"],
                         "dhdt_median": dhdt["median"], "dhdt_negative_fraction": dhdt["negative_fraction_of_valid"],
                         "error_valid_pixels": err["valid_pixels"], "error_median": err["median"],
                         "dhdt_file": dhdt["file"], "error_file": err["file"],
                         "dhdt_unit_tag": dhdt["raster_unit_tag"], "error_unit_tag": err["raster_unit_tag"]})
    result = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "dhdt_coverage_by_period.csv", index=False, encoding="utf-8-sig")
    glacier_rows = []
    glacier_metadata = []
    for version in (6, 7):
        glacier_poly, inventory = glacier_overlap(polygon, source["bbox_wgs84"], version)
        glacier_metadata.append(inventory)
        if not glacier_poly:
            continue
        for period in PERIODS:
            for all_touched in (False, True):
                dhdt, _, _ = audit_raster(unique_raster(period, "dhdt"), glacier_poly, all_touched)
                err, _, _ = audit_raster(unique_raster(period, "error"), glacier_poly, all_touched)
                glacier_rows.append({"inventory_version": version, "period": period, "all_touched": all_touched,
                                     "polygon_pixels": dhdt["polygon_pixels"], "dhdt_valid_pixels": dhdt["valid_pixels"],
                                     "dhdt_valid_fraction": dhdt["valid_fraction"], "dhdt_mean": dhdt["mean"],
                                     "dhdt_median": dhdt["median"], "dhdt_negative_fraction": dhdt["negative_fraction_of_valid"],
                                     "error_valid_pixels": err["valid_pixels"], "error_median": err["median"]})
    glacier_result = pd.DataFrame(glacier_rows)
    glacier_result.to_csv(OUT / "dhdt_glacier_overlap.csv", index=False, encoding="utf-8-sig")
    manifest = {"source_polygon": source, "source_gdb_layer": LAYER, "rgi_overlap": glacier_metadata,
                "source_gdb_url": "https://unosat.org/static/unosat_filesystem/4256/FL20260826NPL.gdb.zip",
                "source_zip_sha256": hashlib.sha256(GDB_ZIP.read_bytes()).hexdigest(),
                "masking": "Center-of-pixel and all-touched alternatives; NoData masked; no interpolation",
                "meaning": "Historical elevation-change coverage within UNOSAT's broad interpreted detachment zone and its overlap with RGI6/7 glacier outlines; neither is a precise 2026 failure polygon",
                "uncertainty": "Pixel error rasters are reported descriptively; no naive independent-pixel confidence interval"}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("UNOSAT area km2", round(source["area_utm_km2"], 4))
    print(result[["period", "all_touched", "polygon_pixels", "dhdt_valid_pixels", "dhdt_valid_fraction", "dhdt_mean", "error_valid_pixels", "error_median"]].to_string(index=False))
    print("RGI overlap", glacier_metadata)
    print(glacier_result.loc[glacier_result.all_touched.eq(False), ["inventory_version", "period", "polygon_pixels", "dhdt_valid_pixels", "dhdt_mean", "error_median"]].to_string(index=False))


if __name__ == "__main__":
    main()
