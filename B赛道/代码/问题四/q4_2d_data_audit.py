#!/usr/bin/env python
"""Audit newly acquired 2D terrain and independent event vectors.

This script records evidence quality. It does not create simulation-ready
pre-event terrain or interpret source-area polygons as release thickness.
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
from rasterio.warp import transform as crs_transform
from pyogrio import raw
from shapely import wkb
from shapely.geometry import Point, box, mapping
from shapely.ops import substring, transform, unary_union

DATA = ROOT / "外部数据" / "问题4_二维准备" / "geo-pera"
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
HYDRO = next((ROOT / "外部数据" / "问题2").rglob("HydroRIVERS_v10_as.shp"))
TOPO = ROOT / "处理后数据" / "问题二" / "HydroRIVERS源区口岸拓扑核验.json"
OUT = ROOT / "处理后数据" / "问题四" / "二维数据补充"
PORT = Point(85.37751083772079, 28.278553539886374)

def to_utm(x, y, z=None):
    xx, yy = crs_transform("EPSG:4326", "EPSG:32645", x, y)
    return (xx, yy) if z is None else (xx, yy, z)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def geojson(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_feature(path: Path, geom, properties: dict):
    path.write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "geometry": mapping(geom), "properties": properties,
    }]}, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, _, source_blobs, _ = raw.read(GDB, layer="UNOSAT_Landsat9_20260826_DetachmentZone", force_2d=True)
    source = unary_union([wkb.loads(b) for b in source_blobs if b is not None])
    source_utm = transform(to_utm, source)
    topology = json.loads(TOPO.read_text(encoding="utf-8"))
    route_ids = set(topology["best_connected_candidate_by_endpoint_offset"]["reach_ids"])
    _, _, blobs, fields = raw.read(HYDRO, bbox=(85.35, 28.25, 85.54, 28.35),
                                    columns=["HYRIV_ID"], force_2d=True)
    hydro = unary_union([wkb.loads(b) for rid, b in zip(fields[0], blobs)
                         if b is not None and int(rid) in route_ids])
    hydro_utm = transform(to_utm, hydro)

    ext = geojson(DATA / "river_centerline.geojson")
    from shapely.geometry import shape
    independent = shape(ext["features"][0]["geometry"])
    indep_utm = transform(to_utm, independent)
    sar_patches = [transform(to_utm, shape(f["geometry"])) for f in
                   geojson(DATA / "sar_new_dark_patches.geojson")["features"]]
    port_utm = transform(to_utm, PORT)
    independent_to_port = substring(indep_utm, 0, indep_utm.project(port_utm))
    sample = [independent_to_port.interpolate(d) for d in np.arange(0, independent_to_port.length, 100)]
    sample.append(independent_to_port.interpolate(independent_to_port.length))
    offsets = np.array([p.distance(hydro_utm) for p in sample])

    dsm_path = DATA / "bhotekoshi_dsm_rasuwagadhi-timure_0p5m_measured.tif"
    with rasterio.open(dsm_path) as ds:
        dsm = ds.read(1, masked=True)
        port_val = next(ds.sample([(port_utm.x, port_utm.y)], masked=True))[0]
        port_valid = not bool(np.ma.is_masked(port_val))
# 沿独立重建的上游至口岸河段每10米取样。
        dense = [independent_to_port.interpolate(d) for d in np.arange(0, independent_to_port.length, 10)]
        vals = list(ds.sample([(p.x, p.y) for p in dense], masked=True))
        valid_route = sum(not bool(np.ma.is_masked(v[0])) for v in vals)
        footprint = ds.bounds
        footprint_shape = box(*footprint)
        in_footprint = [footprint_shape.covers(p) for p in dense]
        route_samples_in_footprint = sum(in_footprint)
        valid_in_footprint = sum(in_bounds and not bool(np.ma.is_masked(v[0]))
                                 for in_bounds, v in zip(in_footprint, vals))
        local_window = rasterio.windows.from_bounds(port_utm.x - 500, port_utm.y - 500,
                                                    port_utm.x + 500, port_utm.y + 500,
                                                    transform=ds.transform)
        local = ds.read(1, window=local_window, masked=True)
        raster_info = {
            "crs": str(ds.crs), "pixel_m": list(ds.res), "width": ds.width,
            "height": ds.height, "bounds_utm45n": list(footprint),
            "measured_pixel_fraction_full_raster": round(dsm.count() / dsm.size, 6),
            "port_measured_cell": port_valid,
            "port_1km_box_measured_pixel_fraction": round(local.count() / local.size, 6),
            "source_envelope_intersects_dsm_footprint": source_utm.intersects(footprint_shape),
            "independent_route_to_port_sampled_count_10m": len(vals),
            "independent_route_to_port_in_dsm_footprint_fraction_10m": round(route_samples_in_footprint / len(vals), 6),
            "independent_route_to_port_measured_fraction_10m": round(valid_route / len(vals), 6),
            "independent_route_inside_footprint_measured_fraction_10m": round(valid_in_footprint / route_samples_in_footprint, 6),
            "vertical_datum_reported_by_publisher": "EGM2008",
            "event_state": "post-event; not a pre-event flow bed",
        }

    checksum_line = next(line for line in (DATA / "SHA256SUMS.txt").read_text().splitlines()
                         if dsm_path.name in line)
    expected = checksum_line.split()[0]
    actual = sha(dsm_path)
    hma_file = OUT / "HMA_8m覆盖审计.json"
    hma = json.loads(hma_file.read_text(encoding="utf-8")) if hma_file.exists() else None
    hma_integrity = bool(hma and all(tile["official_integrity_match"] for tile in hma["tiles"]))
    report = {
        "external_vectors": {
            "source": "https://github.com/geo-pera/bhotekoshi-2026-reconstruction/tree/main/vectors",
            "repository_commit": "1b3958abf807d51318e9d7579c9346918839aa14",
            "role": "independent rapid reconstruction; not field-surveyed channel",
            "sha256": {name: sha(DATA / name) for name in
                       ("river_centerline.geojson", "sar_new_dark_patches.geojson", "km_markers.geojson")},
        },
        "source_envelope": {
            "source": "UNOSAT product 4256, Landsat-9 2026-08-26 DetachmentZone layer",
            "area_km2": round(source_utm.area / 1e6, 6),
            "bounds_wgs84": list(source.bounds),
            "meaning": "interpreted broad source-sector envelope; not release body or depth",
            "independent_sar_patch_count": len(sar_patches),
            "independent_sar_patches_intersect_envelope": sum(p.intersects(source_utm) for p in sar_patches),
            "independent_sar_nearest_patch_m": round(min(p.distance(source_utm) for p in sar_patches), 1),
        },
        "route_comparison": {
            "local_hydrorivers_candidate_km": topology["best_connected_candidate_by_endpoint_offset"]["path_length_km_sum"],
            "independent_centerline_first_point": list(independent.coords[0]),
            "independent_centerline_to_port_km": round(independent_to_port.length / 1000, 3),
            "independent_start_to_unosat_envelope_m": round(Point(indep_utm.coords[0]).distance(source_utm), 1),
            "independent_line_nearest_port_m": round(indep_utm.distance(port_utm), 1),
            "independent_to_local_hydro_offset_median_m": round(float(np.median(offsets)), 1),
            "independent_to_local_hydro_offset_p90_m": round(float(np.percentile(offsets, 90)), 1),
            "independent_samples_within_100m_fraction": round(float(np.mean(offsets <= 100)), 4),
            "independent_samples_within_300m_fraction": round(float(np.mean(offsets <= 300)), 4),
            "meaning": "independent reconstruction is a corroborating candidate, not a field-verified debris-flow thalweg",
        },
        "post_event_dsm": {**raster_info, "file": str(dsm_path.relative_to(ROOT)),
                           "sha256_expected": expected, "sha256_actual": actual,
                           "checksum_match": expected == actual},
        "pre_event_hma_8m": {
            "dataset": "NASA HMA_DEM8m_MOS V001",
            "source": "https://nsidc.org/data/hma_dem8m_mos/versions/1",
            "cmr_intersecting_tiles": ["HMA_DEM8m_MOS_20170716_tile-675.tif",
                                       "HMA_DEM8m_MOS_20170716_tile-676.tif"],
            "download_status": "downloaded; both tiles match NASA CMR SHA256" if hma_integrity
                               else "not yet verified against NASA CMR",
            "coverage_audit_file": str(hma_file.relative_to(ROOT)) if hma else None,
            "source_envelope_valid_fraction": hma["area_coverage"]["source_envelope"]["valid_fraction"] if hma else None,
            "candidate_100m_corridor_valid_fraction": hma["area_coverage"]["candidate_hydrorivers_100m_buffer"]["valid_fraction"] if hma else None,
            "epoch": "multi-year mosaic, mostly 2013-2016 optical input per NSIDC user guide; no single event-preceding date",
        },
    }
    write_feature(OUT / "UNOSAT_解译宽源区.geojson", source,
                  {"证据": "UNOSAT 4256 Landsat-9 解译", "语义": "宽源区；不是释放厚度"})
    write_feature(OUT / "HydroRIVERS_候选河网链.geojson", hydro,
                  {"证据": "项目既有拓扑审计", "语义": "候选河网；不是实测泥石流沟槽"})
    (OUT / "二维数据补充审计.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
