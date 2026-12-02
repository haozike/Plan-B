#!/usr/bin/env python
"""Audit whether supplied spatial rasters cover a preliminary source point.

Run: python B赛道/代码/问题一/03_spatial_coverage.py
AI assistance helped draft this script; competition use requires team review.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

B_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(B_ROOT / "环境" / "b_deps"))
import h5py  # noqa: E402
import rasterio  # noqa: E402
from rasterio.warp import transform, transform_bounds  # noqa: E402

ATTACHMENTS = B_ROOT / "原始数据" / "附件"
OUT = B_ROOT / "处理后数据" / "问题一" / "03_空间覆盖"
POINTS = {
    "preliminary_source_ikcest_2026_08_31": {"longitude": 85.54540, "latitude": 28.28105, "role": "preliminary potential source location; not a final failure polygon", "source": "https://ikcest-drr.data.ac.cn/data/94018"},
    "gyirong_station_dataset_summary": {"longitude": 85.29, "latitude": 28.86, "role": "meteorological tower, approximate position", "source": "local attachment dataset summary"},
}


def find_unique(pattern: str) -> Path:
    matches = list(ATTACHMENTS.rglob(pattern))
    if len(matches) != 1:
        raise RuntimeError(f"Expected exactly one {pattern}, found {len(matches)}")
    return matches[0]


def inside(lon: float, lat: float, bounds: tuple[float, float, float, float]) -> bool:
    west, south, east, north = bounds
    return west <= lon <= east and south <= lat <= north


def audit_nc(path: Path) -> dict:
    with h5py.File(path, "r") as ds:
        x = np.asarray(ds["x"][:], dtype=float)
        y = np.asarray(ds["y"][:], dtype=float)
        if len(x) < 2 or len(y) < 2:
            raise ValueError("NetCDF x/y coordinate arrays are too short")
        dx = float(abs(np.median(np.diff(x))))
        dy = float(abs(np.median(np.diff(y))))
        utm_bounds = (float(x.min() - dx / 2), float(y.min() - dy / 2), float(x.max() + dx / 2), float(y.max() + dy / 2))
        wgs_bounds = tuple(float(v) for v in transform_bounds("EPSG:32645", "EPSG:4326", *utm_bounds))
        variables = {name: {"shape": list(ds[name].shape), "units": str(ds[name].attrs.get("units", ""))} for name in ("dem", "slope", "thickness", "v", "glacier_mask")}
    return {"file": str(path), "crs": "EPSG:32645", "bbox_wgs84_west_south_east_north": wgs_bounds, "bbox_utm_m_west_south_east_north": utm_bounds, "pixel_m_x_y": [dx, dy], "width_height": [len(x), len(y)], "variables": variables, "temporal_caveat": "Ice thickness and velocity are historical/static products, not 2026 pre-event real-time measurements"}


def audit_dem(path: Path) -> dict:
    with rasterio.open(path) as ds:
        bounds = tuple(float(v) for v in transform_bounds(ds.crs, "EPSG:4326", *ds.bounds))
        return {"file": str(path), "crs": str(ds.crs), "bbox_wgs84_west_south_east_north": bounds, "width_height": [ds.width, ds.height], "pixel_native_x_y": [float(abs(ds.res[0])), float(abs(ds.res[1]))], "nodata": ds.nodata}


def main() -> None:
    nc = audit_nc(find_unique("*.nc"))
    dem = audit_dem(find_unique("DEM.tif"))
    audit = {"netcdf_glacier_drivers": nc, "disaster_dem": dem, "points": {}}
    for name, point in POINTS.items():
        lon, lat = point["longitude"], point["latitude"]
        x, y = transform("EPSG:4326", "EPSG:32645", [lon], [lat])
        in_nc = inside(lon, lat, nc["bbox_wgs84_west_south_east_north"])
        in_dem = inside(lon, lat, dem["bbox_wgs84_west_south_east_north"])
        record = {**point, "utm45_x_y_m": [float(x[0]), float(y[0])], "inside_nc_bbox": in_nc, "inside_dem_bbox": in_dem}
        if in_nc:
            with h5py.File(nc["file"], "r") as ds:
                ix = int(np.argmin(abs(ds["x"][:] - x[0])))
                iy = int(np.argmin(abs(ds["y"][:] - y[0])))
                record["nearest_nc_cell"] = {"column": ix, "row": iy, "glacier_mask": float(ds["glacier_mask"][iy, ix]), "dem_elevation_m": float(ds["dem"][iy, ix]), "slope_degrees": float(ds["slope"][iy, ix]), "historical_thickness_m": float(ds["thickness"][iy, ix]), "historical_velocity_m_per_year": float(ds["v"][iy, ix])}
        if in_dem:
            with rasterio.open(dem["file"]) as ds:
                record["dem_elevation_at_point_m"] = float(next(ds.sample([(lon, lat)]))[0])
        audit["points"][name] = record
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "coverage_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    concise = {"nc_bbox_wgs84": nc["bbox_wgs84_west_south_east_north"], "dem_bbox_wgs84": dem["bbox_wgs84_west_south_east_north"], "point_coverage": {k: {"inside_nc_bbox": v["inside_nc_bbox"], "inside_dem_bbox": v["inside_dem_bbox"]} for k, v in audit["points"].items()}}
    print(json.dumps(concise, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
