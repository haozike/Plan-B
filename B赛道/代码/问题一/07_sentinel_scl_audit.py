#!/usr/bin/env python
"""Audit Sentinel-2 SCL classes within the UNOSAT broad source polygon.

Run: python B赛道/代码/问题一/07_sentinel_scl_audit.py
The polygon is retrospective; SCL is a scene classification, not a motion measurement.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import rasterio  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from rasterio.mask import mask  # noqa: E402

AUDIT_SCRIPT = Path(__file__).with_name("05_source_dhdt_audit.py")
spec = importlib.util.spec_from_file_location("source_audit", AUDIT_SCRIPT)
assert spec and spec.loader
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)

CATALOG = ROOT / "外部数据" / "Sentinel2_STAC" / "earth_search_20260820_28.json"
SCL_DIR = CATALOG.parent / "scl"
OUT = ROOT / "处理后数据" / "问题一" / "05_源区灾前后影像遮挡核查"
CLASS_NAMES = {
    0: "nodata", 1: "saturated_defective", 2: "cast_shadow",
    3: "cloud_shadow", 4: "vegetation", 5: "bare_soil", 6: "water",
    7: "unclassified", 8: "cloud_medium", 9: "cloud_high",
    10: "thin_cirrus", 11: "snow_ice",
}


def audit_file(path: Path, polygon: dict) -> dict:
    with rasterio.open(path) as ds:
        if str(ds.crs) != "EPSG:32645":
            raise ValueError(f"Unexpected CRS {ds.crs}: {path}")
        cropped, affine = mask(ds, [polygon], crop=True, filled=False, all_touched=False)
        arr = cropped[0]
        inside = geometry_mask([polygon], out_shape=arr.shape, transform=affine,
                               invert=True, all_touched=False)
        codes = np.asarray(arr, dtype=np.uint8)
        pixels = int(inside.sum())
        counts = {n: int((inside & (codes == n)).sum()) for n in CLASS_NAMES}
        if sum(counts.values()) != pixels:
            raise ValueError("Unexpected SCL class code")
        covered = pixels - counts[0]
        return {
            "polygon_pixels": pixels,
            "covered_pixels": covered,
            "coverage_fraction": covered / pixels if pixels else None,
            "clear_or_snow_fraction": sum(counts[n] for n in (4, 5, 6, 7, 11)) / pixels if pixels else None,
            "clear_non_snow_fraction": sum(counts[n] for n in (4, 5, 6)) / pixels if pixels else None,
            "cloud_fraction": sum(counts[n] for n in (8, 9, 10)) / pixels if pixels else None,
            "shadow_fraction": sum(counts[n] for n in (2, 3)) / pixels if pixels else None,
            "snow_ice_fraction": counts[11] / pixels if pixels else None,
            "class_counts": counts,
            "pixel_m": [float(abs(ds.res[0])), float(abs(ds.res[1]))],
            "crs": str(ds.crs),
        }


def pairwise_visibility(before_path: Path, after_path: Path, polygon: dict) -> dict:
    arrays = []
    for path in (before_path, after_path):
        with rasterio.open(path) as ds:
            cropped, affine = mask(ds, [polygon], crop=True, filled=False, all_touched=False)
            inside = geometry_mask([polygon], out_shape=cropped[0].shape,
                                   transform=affine, invert=True, all_touched=False)
            arrays.append((np.asarray(cropped[0], dtype=np.uint8), inside, affine))
    (before, before_inside, before_affine), (after, after_inside, after_affine) = arrays
    if before.shape != after.shape or before_affine != after_affine or not np.array_equal(before_inside, after_inside):
        raise ValueError("SCL grids do not align for pairwise pixel comparison")
    inside = before_inside
    strict = inside & np.isin(before, [4, 5, 6]) & np.isin(after, [4, 5, 6])
    inclusive = inside & np.isin(before, [4, 5, 6, 7, 11]) & np.isin(after, [4, 5, 6, 7, 11])
    return {"polygon_pixels": int(inside.sum()), "both_strict_clear_pixels": int(strict.sum()),
            "both_strict_clear_fraction": float(strict.sum() / inside.sum()),
            "both_inclusive_eligible_pixels": int(inclusive.sum()),
            "both_inclusive_eligible_fraction": float(inclusive.sum() / inside.sum())}


def main() -> None:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    source, source_meta = audit.read_polygon()
    ice, ice_meta = audit.glacier_overlap(source, source_meta["bbox_wgs84"], 6)
    rows, details = [], []
    for scene in catalog["features"]:
        scene_id = scene["id"]
        path = SCL_DIR / f"{scene_id}_SCL.tif"
        if not path.exists():
            raise FileNotFoundError(path)
        scene_utc = datetime.fromisoformat(scene["properties"]["datetime"].replace("Z", "+00:00"))
        scene_bjt = scene_utc.astimezone(timezone(timedelta(hours=8)))
        for geometry_name, polygon in (("UNOSAT宽源区", source), ("UNOSAT与RGI6冰川交集", ice)):
            result = audit_file(path, polygon)
            rows.append({
                "scene_id": scene_id,
                "scene_time_utc": scene_utc.isoformat(),
                "scene_time_bjt": scene_bjt.isoformat(),
                "geometry": geometry_name,
                "scene_wide_cloud_percent": scene["properties"].get("eo:cloud_cover"),
                **{k: v for k, v in result.items() if k not in ("class_counts", "pixel_m", "crs")},
                **{f"scl_{code}_{name}_pixels": result["class_counts"][code]
                   for code, name in CLASS_NAMES.items()},
                "scl_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            })
            details.append({"scene_id": scene_id, "geometry": geometry_name, **result})
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).sort_values(["scene_time_utc", "geometry"]).to_csv(
        OUT / "scene_scl_audit.csv", index=False, encoding="utf-8-sig")
    after = SCL_DIR / "S2B_45RUM_20260827_0_L2A_SCL.tif"
    pair_rows = []
    for before_id in ("S2B_45RUM_20260824_0_L2A", "S2A_45RUM_20260824_1_L2A"):
        before = SCL_DIR / f"{before_id}_SCL.tif"
        for geometry_name, polygon in (("UNOSAT宽源区", source), ("UNOSAT与RGI6冰川交集", ice)):
            pair_rows.append({"geometry": geometry_name,
                              "before_scene": before_id,
                              "after_scene": "S2B_45RUM_20260827_0_L2A",
                              **pairwise_visibility(before, after, polygon)})
    pd.DataFrame(pair_rows).to_csv(OUT / "pairwise_visibility.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "catalog_url": "https://earth-search.aws.element84.com/v1/search",
        "query_bbox_wgs84": [85.50, 28.27, 85.56, 28.31],
        "query_datetime_utc": "2026-08-20T00:00:00Z/2026-08-28T23:59:59Z",
        "catalog_sha256": hashlib.sha256(CATALOG.read_bytes()).hexdigest(),
        "source_polygon": "UNOSAT_Landsat9_20260826_DetachmentZone; retrospective interpreted area",
        "masking": "20 m SCL raster; pixel-center inside polygon; class 0 is no data; no interpolation",
        "class_names": CLASS_NAMES,
        "interpretation": "SCL describes cloud, shadow, snow and broad land-cover classes, not displacement. clear_or_snow includes unclassified class 7 and snow/ice class 11 for comparison with published selection, so it is not a guaranteed clear-ground fraction. clear_non_snow uses classes 4-6 only. Snow/ice may conceal terrain or fractures. Scene-wide cloud percentage uses a different denominator.",
        "details": details,
        "pairwise_visibility": pair_rows,
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows)[["scene_id", "geometry", "polygon_pixels", "coverage_fraction",
                              "clear_or_snow_fraction", "clear_non_snow_fraction",
                              "cloud_fraction", "shadow_fraction", "snow_ice_fraction"]].to_string(index=False))
    print(pd.DataFrame(pair_rows).to_string(index=False))


if __name__ == "__main__":
    main()
