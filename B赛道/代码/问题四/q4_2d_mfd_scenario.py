#!/usr/bin/env python
"""Conservative 2-D multiple-flow-direction screening scenario.

This is a routing experiment, not a depth-averaged debris-flow solver.  Cell
mass/area is a bookkeeping thickness and must not be reported as flow depth.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import rasterio
from rasterio.features import geometry_mask
from rasterio.warp import transform as crs_transform, reproject, Resampling
from rasterio.transform import from_origin
from shapely.geometry import Point, mapping, shape
from shapely.ops import transform
from scipy.sparse import coo_matrix

DATA = ROOT / "处理后数据" / "问题四" / "二维数据补充"
OUT = ROOT / "处理后数据" / "问题四" / "二维条件仿真"
PORT_WGS = Point(85.37751083772079, 28.278553539886374)


def project(src, dst):
    def f(x, y, z=None):
        xx, yy = crs_transform(src, dst, x, y)
        return (xx, yy) if z is None else (xx, yy, z)
    return f


def prepare_grid(cell_m=32, terrain_path=None):
    path = terrain_path or DATA / "二维情景地形_8m含30m填洞.tif"
    with rasterio.open(path) as ds:
        xmin, ymin, xmax, ymax = ds.bounds
        width = int(np.ceil((xmax - xmin) / cell_m))
        height = int(np.ceil((ymax - ymin) / cell_m))
        affine = from_origin(xmin, ymax, cell_m, cell_m)
        z = np.full((height, width), np.nan, dtype=np.float32)
        reproject(rasterio.band(ds, 1), z, src_transform=ds.transform,
                  src_crs=ds.crs, src_nodata=ds.nodata,
                  dst_transform=affine, dst_crs=ds.crs,
                  dst_nodata=np.nan, resampling=Resampling.average)
        crs = ds.crs
    source_doc = json.loads((DATA / "UNOSAT_解译宽源区.geojson").read_text(encoding="utf-8"))
    geom = shape(source_doc["features"][0]["geometry"])
    source = transform(project("EPSG:4326", crs), geom)
    source_mask = geometry_mask([mapping(source)], out_shape=z.shape,
                                transform=affine, invert=True) & np.isfinite(z)
    port = transform(project("EPSG:4326", crs), PORT_WGS)
    cols, rows = np.meshgrid(np.arange(width), np.arange(height))
    x = affine.c + (cols + .5) * cell_m
    y = affine.f - (rows + .5) * cell_m
    port_mask = ((x - port.x) ** 2 + (y - port.y) ** 2 <= 150 ** 2) & np.isfinite(z)
    return z, affine, crs, source_mask, port_mask, source, port


def release_mask(z, source_mask, source, affine, mode, area_km2=.76):
    target = int(round(area_km2 * 1e6 / (abs(affine.a * affine.e))))
    candidates = np.flatnonzero(source_mask)
    if len(candidates) < target:
        raise ValueError("UNOSAT envelope has fewer valid cells than release scenario")
    if mode == "upper":
        order = np.argsort(-z.flat[candidates], kind="stable")
    elif mode == "central":
        rr, cc = np.unravel_index(candidates, z.shape)
        xx = affine.c + (cc + .5) * affine.a
        yy = affine.f + (rr + .5) * affine.e
        order = np.argsort((xx - source.centroid.x) ** 2 +
                           (yy - source.centroid.y) ** 2, kind="stable")
    else:
        raise ValueError(mode)
    selected = candidates[order[:target]]
    mask = np.zeros(z.size, bool)
    mask[selected] = True
    return mask.reshape(z.shape)


def routing_matrix(z, exponent=1.5):
    valid = np.isfinite(z)
    ids = np.full(z.shape, -1, dtype=np.int32)
    ids[valid] = np.arange(int(valid.sum()))
    source_ids = []
    dest_ids = []
    raw_weights = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            r0 = slice(max(0, -dr), min(z.shape[0], z.shape[0] - dr))
            c0 = slice(max(0, -dc), min(z.shape[1], z.shape[1] - dc))
            r1 = slice(max(0, dr), min(z.shape[0], z.shape[0] + dr))
            c1 = slice(max(0, dc), min(z.shape[1], z.shape[1] + dc))
            dz = z[r0, c0] - z[r1, c1]
            good = np.isfinite(dz) & (dz > 0)
            src = ids[r0, c0][good]
            dst = ids[r1, c1][good]
            slope = dz[good] / (np.hypot(dr, dc) * 32)
            source_ids.append(src)
            dest_ids.append(dst)
            raw_weights.append(slope.astype(np.float64) ** exponent)
    src = np.concatenate(source_ids)
    dst = np.concatenate(dest_ids)
    w = np.concatenate(raw_weights)
    sums = np.bincount(src, weights=w, minlength=int(valid.sum()))
    normalized = w / sums[src]
    matrix = coo_matrix((normalized, (dst, src)),
                        shape=(int(valid.sum()), int(valid.sum()))).tocsr()
    return matrix, ids, sums > 0


def simulate(matrix, ids, can_move, release, port_mask, *, volume_m3,
             speed_m_s, deposition_per_m, duration_s, total_s, dt_s=.5,
             capture_snapshots=False):
    n = matrix.shape[0]
    release_ids = ids[release]
    port_ids = ids[port_mask]
    if len(port_ids) == 0:
        raise ValueError("No valid port cells")
    mobile = np.zeros(n, dtype=np.float64)
    deposited = np.zeros(n, dtype=np.float64)
    cumulative_throughput = np.zeros(n, dtype=np.float64)
    snapshots = {}
    capture = 0.0
    released = 0.0
    peak_port_step_m3 = 0.0
    nsteps = int(round(total_s / dt_s))
    pulse_steps = int(round(duration_s / dt_s))
    move_fraction = min(speed_m_s * dt_s / 32.0, .95)
    deposit_fraction = 1.0 - np.exp(-deposition_per_m * speed_m_s * dt_s)
    can_move_float = can_move.astype(np.float64)
    port_series = np.zeros(nsteps, dtype=np.float64)
    for i in range(nsteps):
        if i < pulse_steps:
            inject = volume_m3 / pulse_steps
            mobile[release_ids] += inject / len(release_ids)
            released += inject
        newly_deposited = mobile * deposit_fraction
        deposited += newly_deposited
        mobile -= newly_deposited
        leaving = mobile * move_fraction * can_move_float
        mobile -= leaving
        arriving = matrix @ leaving
        cumulative_throughput += arriving
        mobile += arriving
        this_port = float(mobile[port_ids].sum())
        mobile[port_ids] = 0
        capture += this_port
        port_series[i] = this_port
        peak_port_step_m3 = max(peak_port_step_m3, this_port)
        if capture_snapshots and (i + 1) * dt_s in (120, 300, 600, 900, 1200):
            snapshots[str(int((i + 1) * dt_s))] = mobile.copy()
    balance = released - (mobile.sum() + deposited.sum() + capture)
    return {
        "released_m3": released, "captured_port_m3": capture,
        "deposited_m3": float(deposited.sum()),
        "remaining_mobile_m3": float(mobile.sum()),
        "mass_balance_error_m3": float(balance),
        "captured_fraction": float(capture / released),
        "peak_port_rate_m3_s": float(peak_port_step_m3 / dt_s),
        "first_port_time_s": float((np.flatnonzero(port_series > released * 1e-8)[0] + 1) * dt_s)
        if np.any(port_series > released * 1e-8) else None,
        "port_series_m3_per_step": port_series,
        "cumulative_throughput": cumulative_throughput,
        "deposited": deposited,
        "snapshots": snapshots,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    z, affine, crs, source_mask, port_mask, source, _ = prepare_grid()
    release = release_mask(z, source_mask, source, affine, "upper")
    matrix, ids, can_move = routing_matrix(z)
    run = simulate(matrix, ids, can_move, release, port_mask,
                   volume_m3=36e6, speed_m_s=40, deposition_per_m=0,
                   duration_s=120, total_s=300 if args.pilot else 1500,
                   capture_snapshots=not args.pilot)
    report = {"model": "2D conservative multiple-flow-direction routing screen",
              "pilot": args.pilot, "grid_shape": list(z.shape),
              "valid_cells": int(np.isfinite(z).sum()),
              "release_cells": int(release.sum()),
              "release_area_km2": float(release.sum() * 32 ** 2 / 1e6),
              "port_capture_radius_m": 150,
              "parameters": {"effective_mobile_volume_m3": 36e6,
                             "speed_m_s": 40,
                             "deposition_per_m": 0,
                             "release_duration_s": 120,
                             "total_s": 300 if args.pilot else 1500,
                             "dt_s": .5,
                             "slope_weight_exponent": 1.5},
              "results": {k: v for k, v in run.items()
                          if isinstance(v, (int, float, str, type(None)))},
              "interpretation": "Routing scenario only; no hydraulic flow-depth claim."}
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / ("二维路由试跑审计.json" if args.pilot else "二维路由基线审计.json")
    file.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
