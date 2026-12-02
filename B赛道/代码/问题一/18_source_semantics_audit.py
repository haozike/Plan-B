#!/usr/bin/env python
"""Check paired Q1 glacier rate/error rasters without assuming error units.

Run: python B赛道/代码/问题一/18_source_semantics_audit.py
AI assistance helped draft this script; team review is required for competition use.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
B_ROOT = HERE.parents[1]
sys.path.insert(0, str(B_ROOT / "环境" / "b_deps"))
import rasterio  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from shapely.geometry import shape  # noqa: E402

spec = importlib.util.spec_from_file_location("source_audit", HERE / "05_source_dhdt_audit.py")
source_audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source_audit)

OUT = B_ROOT / "处理后数据" / "问题一" / "12_源区边界与误差语义核查"
ZIP_4256 = B_ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb.zip"
ZIP_4260 = ZIP_4256.with_name("4260_FL20260826NPL.gdb.zip")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quantiles(values: np.ndarray) -> dict:
    return {
        "mean_raw": float(np.mean(values)) if values.size else None,
        "median_raw": float(np.median(values)) if values.size else None,
        "q10_raw": float(np.quantile(values, 0.1)) if values.size else None,
        "q90_raw": float(np.quantile(values, 0.9)) if values.size else None,
        "minimum_raw": float(np.min(values)) if values.size else None,
        "maximum_raw": float(np.max(values)) if values.size else None,
    }


def main() -> None:
    polygon, source = source_audit.read_polygon()
    glacier, glacier_info = source_audit.glacier_overlap(polygon, source["bbox_wgs84"], 6)
    assert glacier and glacier_info["glacier_overlap_km2"] > 0
    records = []
    files = {}
    for period in source_audit.PERIODS:
        rate_path = source_audit.unique_raster(period, "dhdt")
        error_path = source_audit.unique_raster(period, "error")
        files[period] = {"dhdt": {"path": str(rate_path), "sha256": sha256(rate_path)},
                         "dhdt_err": {"path": str(error_path), "sha256": sha256(error_path)}}
        with rasterio.open(rate_path) as rate_ds, rasterio.open(error_path) as error_ds:
            same_grid = (rate_ds.crs == error_ds.crs and rate_ds.transform == error_ds.transform
                         and rate_ds.shape == error_ds.shape)
            if not same_grid:
                raise ValueError(f"Raster grids differ in {period}")
            rate = rate_ds.read(1, masked=True)
            error = error_ds.read(1, masked=True)
            rate_valid = ~np.ma.getmaskarray(rate) & np.isfinite(rate.data)
            error_valid = ~np.ma.getmaskarray(error) & np.isfinite(error.data)
            for support_name, geom in (("UNOSAT宽源区", polygon), ("UNOSAT与RGI6交集", glacier)):
                inside = geometry_mask([geom], out_shape=rate_ds.shape, transform=rate_ds.transform,
                                       invert=True, all_touched=False)
                paired = inside & rate_valid & error_valid
                rv = rate.data[paired].astype(float)
                ev = error.data[paired].astype(float)
                records.append({
                    "period": period, "support": support_name,
                    "grid_equal": same_grid, "crs": str(rate_ds.crs),
                    "pixel_size_m": abs(rate_ds.res[0]), "pixel_count": int(inside.sum()),
                    "dhdt_valid_count": int((inside & rate_valid).sum()),
                    "error_valid_count": int((inside & error_valid).sum()),
                    "paired_count": int(paired.sum()),
                    "mask_disagreement_count": int((inside & (rate_valid ^ error_valid)).sum()),
                    "dhdt_units_tag": str(rate_ds.tags().get("units", "")),
                    "error_units_tag": str(error_ds.tags().get("units", "")),
                    **{f"dhdt_{k}": v for k, v in quantiles(rv).items()},
                    **{f"error_{k}": v for k, v in quantiles(ev).items()},
                })
    OUT.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(records)
    result.to_csv(OUT / "paired_raster_diagnostics.csv", index=False, encoding="utf-8-sig")
    zip_hashes = {"UNOSAT_4256": sha256(ZIP_4256), "UNOSAT_4260": sha256(ZIP_4260)}
    manifest = {
        "question": "B赛道问题一", "source_summary": str(B_ROOT / "原始数据" / "附件" / "数据集摘要.txt"),
        "hypothesis": "Paired rate/error grids align; error interpretation requires separate documentation.",
        "source_polygon": source, "rgi6_overlap": glacier_info,
        "UNOSAT_zip_sha256": zip_hashes, "UNOSAT_4256_4260_identical": zip_hashes["UNOSAT_4256"] == zip_hashes["UNOSAT_4260"],
        "raster_files": files,
        "method": "Pixel-center masks, paired valid values, no interpolation. Descriptive raw values only.",
        "interpretation_limit": "Attachment summary does not define error units, confidence level, or spatial covariance. Do not compute confidence intervals/significance from raw error raster.",
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("UNOSAT ZIPs identical:", manifest["UNOSAT_4256_4260_identical"])
    print(result[["period", "support", "pixel_count", "paired_count", "mask_disagreement_count",
                  "dhdt_mean_raw", "error_median_raw", "error_q90_raw"]].to_string(index=False))


if __name__ == "__main__":
    main()
