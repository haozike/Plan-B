#!/usr/bin/env python
"""Measure actual HMA 8 m DEM coverage over Q4 source and candidate routes."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform as crs_transform
from rasterio.windows import from_bounds
from shapely.geometry import Point, box, mapping, shape
from shapely.ops import substring, transform

INPUT = ROOT / "外部数据" / "问题4"
LOCAL = ROOT / "处理后数据" / "问题四" / "二维数据补充"
EXTERNAL = ROOT / "外部数据" / "问题4_二维准备" / "geo-pera"
PORT_WGS = Point(85.37751083772079, 28.278553539886374)
NASA_CMR = {
    675: {"bytes": 364972568, "sha256": "4df163d19b77feabbba14a787a7b251c366b98695a52009217178c6a9d577908"},
    676: {"bytes": 353532962, "sha256": "aa67597ae5c981ffe71444539dee7009bc02194e0fe362e8e07a3c5b87199e6b"},
}


def hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for part in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(part)
    return digest.hexdigest()


def read_geo(path: Path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    return shape(doc["features"][0]["geometry"])


def projection(src_crs, dst_crs):
    def project(x, y, z=None):
        xx, yy = crs_transform(src_crs, dst_crs, x, y)
        return (xx, yy) if z is None else (xx, yy, z)
    return project


def coverage(ds_list, geom):
    """Valid native 8 m pixels divided by all native pixels intersecting geometry."""
    total = valid = 0
    by_tile = {}
    for ds in ds_list:
        overlap = geom.intersection(box(*ds.bounds))
        if overlap.is_empty:
            by_tile[Path(ds.name).name] = {"pixels": 0, "valid_pixels": 0}
            continue
        win = from_bounds(*overlap.bounds, transform=ds.transform).round_offsets().round_lengths()
        win = win.intersection(rasterio.windows.Window(0, 0, ds.width, ds.height))
        arr = ds.read(1, window=win, masked=True)
        inside = geometry_mask([mapping(overlap)], out_shape=arr.shape,
                               transform=ds.window_transform(win), invert=True)
        n = int(inside.sum())
        k = int(np.count_nonzero(inside & ~np.ma.getmaskarray(arr)))
        total += n
        valid += k
        by_tile[Path(ds.name).name] = {"pixels": n, "valid_pixels": k}
    return {"pixels": total, "valid_pixels": valid,
            "valid_fraction": round(valid / total, 6) if total else None,
            "by_tile": by_tile}


def route_coverage(ds_list, line, step_m=8):
    """Sample a line in mosaic CRS; report void-run length as an approximation."""
    parts = list(getattr(line, "geoms", [line]))
    flags = []
    n_per_part = []
    max_void = 0
    void_intervals = []
    back_to_wgs = projection(ds_list[0].crs, "EPSG:4326")
    for part_index, part in enumerate(parts, start=1):
        if part.geom_type != "LineString":
            continue
        distances = np.arange(0, part.length, step_m)
        if not len(distances) or distances[-1] < part.length:
            distances = np.append(distances, part.length)
        points = [part.interpolate(float(d)) for d in distances]
        values = np.full(len(points), np.nan, dtype=np.float32)
        for ds in ds_list:
            which = [i for i, p in enumerate(points) if box(*ds.bounds).covers(p)]
            if which:
                sampled = ds.sample([(points[i].x, points[i].y) for i in which], masked=True)
                for i, v in zip(which, sampled):
                    if not np.ma.is_masked(v[0]):
                        values[i] = float(v[0])
        these = np.isfinite(values)
        flags.extend(these.tolist())
        n_per_part.append(len(these))
        run = 0
        run_start = 0

        def record_void(end_index):
            if run >= 13:
                start = part.interpolate(float(distances[run_start]))
                end = part.interpolate(float(distances[end_index]))
                lon0, lat0 = back_to_wgs([start.x], [start.y])
                lon1, lat1 = back_to_wgs([end.x], [end.y])
                void_intervals.append({
                    "part_index": part_index,
                    "start_km_within_part": round(float(distances[run_start]) / 1000, 3),
                    "end_km_within_part": round(float(distances[end_index]) / 1000, 3),
                    "approx_length_m": round(run * step_m, 1),
                    "start_lon_lat": [round(lon0[0], 6), round(lat0[0], 6)],
                    "end_lon_lat": [round(lon1[0], 6), round(lat1[0], 6)],
                })

        for i, good in enumerate(these):
            if good:
                if run:
                    record_void(i - 1)
                run = 0
            else:
                if run == 0:
                    run_start = i
                run += 1
                max_void = max(max_void, run)
        if run:
            record_void(len(these) - 1)
    return {"sample_interval_m": step_m, "samples": len(flags),
            "valid_samples": int(sum(flags)),
            "valid_fraction": round(float(np.mean(flags)), 6) if flags else None,
            "longest_consecutive_void_approx_m": max_void * step_m,
            "parts_sampled": len(n_per_part),
            "void_intervals_over_100m": sorted(void_intervals, key=lambda x: -x["approx_length_m"])}


def main():
    paths = [INPUT / f"HMA_DEM8m_MOS_20170716_tile-{n}.tif" for n in (675, 676)]
    if not all(p.exists() for p in paths):
        raise FileNotFoundError("Both HMA tile-675 and tile-676 are required")
    datasets = [rasterio.open(p) for p in paths]
    try:
        crs = datasets[0].crs
        if any(ds.crs != crs or ds.res != (8.0, 8.0) or ds.nodata != -9999 for ds in datasets):
            raise ValueError("HMA tiles have inconsistent projection, resolution or NoData")
        project = projection("EPSG:4326", crs)
        source = transform(project, read_geo(LOCAL / "UNOSAT_解译宽源区.geojson"))
        hydro = transform(project, read_geo(LOCAL / "HydroRIVERS_候选河网链.geojson"))
        independent = transform(project, read_geo(EXTERNAL / "river_centerline.geojson"))
        port = transform(project, PORT_WGS)
        independent_to_port = substring(independent, 0, independent.project(port))
        regions = {
            "source_envelope": source,
            "candidate_hydrorivers_100m_buffer": hydro.buffer(100),
            "independent_route_to_port_100m_buffer": independent_to_port.buffer(100),
            "port_1km_square": box(port.x - 500, port.y - 500, port.x + 500, port.y + 500),
        }
        report = {
            "dataset": "NASA HMA_DEM8m_MOS V001",
            "user_guide": "https://nsidc.org/sites/default/files/hma_dem8m_mos-v001-userguide_1.pdf",
            "mosaic_date_note": "20170716 in filename is mosaic generation date, not a single observation date",
            "input_image_epoch_note": "multiple optical dates, mostly 2013-2016 per user guide",
            "vertical_datum": "meters above WGS84 ellipsoid",
            "horizontal_crs": crs.to_wkt(),
            "pixel_m": 8,
            "official_checksum_source": "https://cmr.earthdata.nasa.gov/search/granules.umm_json?short_name=HMA_DEM8m_MOS&bounding_box=85.35%2C28.25%2C85.55%2C28.36&page_size=20",
            "tiles": [{"file": p.name, "bytes": p.stat().st_size, "sha256": hash_file(p),
                       "official_bytes": NASA_CMR[num]["bytes"],
                       "official_sha256": NASA_CMR[num]["sha256"],
                       "official_integrity_match": p.stat().st_size == NASA_CMR[num]["bytes"]
                       and hash_file(p) == NASA_CMR[num]["sha256"],
                       "bounds_native": list(ds.bounds)}
                      for num, p, ds in zip((675, 676), paths, datasets)],
            "area_coverage": {name: coverage(datasets, geom) for name, geom in regions.items()},
            "line_coverage": {
                "candidate_hydrorivers": route_coverage(datasets, hydro),
                "independent_start_to_port": route_coverage(datasets, independent_to_port),
            },
            "notes": [
                "Candidate routes are not field-verified debris-flow thalwegs.",
                "8 m posting does not imply complete source-to-port usable topography.",
                "Do not combine ellipsoidal HMA heights with unknown-datum 30 m attachment elevations without co-registration.",
                "These older terrain mosaics do not establish 2026 release thickness or event-time channel topography.",
            ],
        }
        out = LOCAL / "HMA_8m覆盖审计.json"
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        compact = {
            "tiles": [x["file"] for x in report["tiles"]],
            "area_coverage": {k: v["valid_fraction"] for k, v in report["area_coverage"].items()},
            "line_coverage": {k: v for k, v in report["line_coverage"].items()},
            "output": str(out),
        }
        print(json.dumps(compact, ensure_ascii=False, indent=2))
    finally:
        for ds in datasets:
            ds.close()


if __name__ == "__main__":
    main()
