#!/usr/bin/env python
"""Map the validated downstream Q4 hydrograph into conditional 2-D corridor indices.

The index is a spatial allocation of discharge, not depth, velocity or inundation.
The candidate 14.2 km route is a suffix of an independent reconstructed centerline;
its upstream endpoint is a distance-based proxy, not a surveyed confluence.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling, transform as crs_transform
import shapely
from shapely.geometry import Point, shape, mapping
from shapely.ops import substring, transform

sys.path.insert(0, str(Path(__file__).parent))
import q4_routing as one_d

DATA = ROOT / "处理后数据" / "问题四" / "二维数据补充"
EXTERNAL = ROOT / "外部数据" / "问题4_二维准备" / "geo-pera"
OUT = ROOT / "处理后数据" / "问题四" / "二维条件仿真"
FIGURES = ROOT / "figures"
PORT_WGS = Point(85.37751083772079, 28.278553539886374)
TIMES = (80, 180, 300, 380)
WIDTHS = (60, 120, 240)


def project(src, dst):
    def f(x, y, z=None):
        xx, yy = crs_transform(src, dst, x, y)
        return (xx, yy) if z is None else (xx, yy, z)
    return f


def load_grid(cell_m=32):
    terrain = DATA / "二维情景地形_8m含30m填洞_1500m.tif"
    quality = DATA / "二维情景地形_质量标志_1500m.tif"
    with rasterio.open(terrain) as ds:
        xmin, ymin, xmax, ymax = ds.bounds
        width = int(np.ceil((xmax - xmin) / cell_m))
        height = int(np.ceil((ymax - ymin) / cell_m))
        affine = from_origin(xmin, ymax, cell_m, cell_m)
        z = np.full((height, width), np.nan, np.float32)
        reproject(rasterio.band(ds, 1), z, src_transform=ds.transform,
                  src_crs=ds.crs, src_nodata=ds.nodata,
                  dst_transform=affine, dst_crs=ds.crs,
                  dst_nodata=np.nan, resampling=Resampling.average)
        crs = ds.crs
    with rasterio.open(quality) as ds:
        hma_fraction = np.full(z.shape, np.nan, np.float32)
# 计算原生数据占比，不按最近邻重新赋类别。
        native = np.where(ds.read(1) == 1, 1.0, 0.0).astype(np.float32)
        reproject(native, hma_fraction, src_transform=ds.transform,
                  src_crs=ds.crs, dst_transform=affine, dst_crs=crs,
                  dst_nodata=np.nan, resampling=Resampling.average)
    return z, hma_fraction, affine, crs


def candidate_reach(crs):
    doc = json.loads((EXTERNAL / "river_centerline.geojson").read_text(encoding="utf-8"))
    line = transform(project("EPSG:4326", crs), shape(doc["features"][0]["geometry"]))
    port = transform(project("EPSG:4326", crs), PORT_WGS)
    along = line.project(port)
    if along < one_d.L_M:
        raise ValueError("Candidate centerline is shorter than downstream stage")
    reach = substring(line, along - one_d.L_M, along)
    return reach, port


def projected_cells(z, affine, reach, max_distance_m=900):
    rows, cols = np.where(np.isfinite(z))
    x = affine.c + (cols + .5) * affine.a
    y = affine.f + (rows + .5) * affine.e
    pts = shapely.points(x, y)
    distance = shapely.distance(reach, pts)
    take = distance <= max_distance_m
    rows, cols, distance = rows[take], cols[take], distance[take]
    along = shapely.line_locate_point(reach, pts[take])
    return rows, cols, along, distance


def hydrograph_samples():
    t = np.arange(-1500.0, 2500.0 + one_d.DT_S, one_d.DT_S)
    qin = one_d.triangular_hydrograph(t, one_d.V0_M3, one_d.PULSE_S)
    baseline = json.loads((one_d.OUT / "q4_baseline_summary.json").read_text(encoding="utf-8"))
    sigma_l = float(baseline["calibrated_sigma_l_s"])
    s = np.linspace(0, one_d.L_M, 143)
    qs = np.empty((len(s), len(TIMES)), float)
    peak = np.empty(len(s), float)
    for j, distance in enumerate(s):
        q = one_d.route(qin, t, float(distance), one_d.U_BASE_MPS, sigma_l)
        qs[j] = np.interp(TIMES, t, q)
        peak[j] = q.max()
    return s, qs, peak, float(qin.max()), sigma_l


def index_grid(shape2, rows, cols, along, lateral, s, q_profile, qin_peak, width_m):
    field = np.full(shape2, np.nan, np.float32)
    longitudinal = np.interp(along, s, q_profile) / qin_peak
    transverse = np.exp(-.5 * (lateral / width_m) ** 2)
    values = np.clip(longitudinal * transverse, 0, 1)
    field[rows, cols] = values.astype(np.float32)
    return field


def write_tif(path, field, affine, crs):
    out = np.where(np.isfinite(field), field, -9999).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", height=out.shape[0],
                       width=out.shape[1], count=1, dtype="float32",
                       crs=crs, transform=affine, nodata=-9999,
                       tiled=True, blockxsize=256, blockysize=256,
                       compress="deflate") as dst:
        dst.write(out, 1)
        dst.update_tags(1, meaning="Dimensionless conditional discharge-allocation index; not flow depth")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pilot_preview(path, field, reach, port, affine):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei"],
                         "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    extent = [affine.c, affine.c + field.shape[1] * affine.a,
              affine.f + field.shape[0] * affine.e, affine.f]
    display = np.ma.masked_where(~np.isfinite(field) | (field < .001), field)
    im = ax.imshow(display, extent=extent, origin="upper",
                   cmap="magma", vmin=0, vmax=.2)
    xy = np.asarray(reach.coords)
    ax.plot(xy[:, 0], xy[:, 1], color="#6bd3e9", lw=.8, label="候选传播线")
    ax.scatter([xy[0, 0], port.x], [xy[0, 1], port.y],
               c=["#e7c145", "#60db86"], s=35, zorder=5)
    ax.set(title="条件强度指数试跑：汇入口后300秒", xlabel="东西位置（米）", ylabel="南北位置（米）")
    fig.colorbar(im, ax=ax, shrink=.76, label="无量纲条件指数")
    ax.text(.01, .01, "仅为一维过程的二维投影；非流深或淹没结果",
            transform=ax.transAxes, fontsize=9,
            bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none"})
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(output_dir=None):
    global OUT
    if output_dir is not None:
        OUT = Path(output_dir).resolve()
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    z, quality, affine, crs = load_grid()
    reach, port = candidate_reach(crs)
    rows, cols, along, lateral = projected_cells(z, affine, reach)
    s, qs, peak, qin_peak, sigma_l = hydrograph_samples()
    if abs(reach.length - one_d.L_M) > .01:
        raise RuntimeError("Candidate downstream stage length mismatch")
    if args.pilot:
        field = index_grid(z.shape, rows, cols, along, lateral, s,
                           qs[:, 2], qin_peak, 120)
        if not np.all(np.isfinite(field[rows, cols])) or np.any(np.isfinite(field) & ~np.isfinite(z)):
            raise RuntimeError("Pilot index violates terrain validity mask")
        OUT.mkdir(parents=True, exist_ok=True)
        raster_path = OUT / "二维走廊投影试跑_300秒.tif"
        preview_path = OUT / "二维走廊投影试跑_300秒预览.png"
        write_tif(raster_path, field, affine, crs)
        pilot_preview(preview_path, field, reach, port, affine)
        origin = reach.interpolate(0)
        end = reach.interpolate(reach.length)
        lon, lat = crs_transform(crs, "EPSG:4326", [origin.x, end.x], [origin.y, end.y])
        native = quality[rows, cols]
        input_paths = {
            "terrain": DATA / "二维情景地形_8m含30m填洞_1500m.tif",
            "quality": DATA / "二维情景地形_质量标志_1500m.tif",
            "centerline": EXTERNAL / "river_centerline.geojson",
            "baseline_summary": one_d.OUT / "q4_baseline_summary.json",
        }
        report = {"pilot": True, "reach_length_m": reach.length,
                  "crs": crs.to_string(), "cell_m": 32,
                  "candidate_start_lon_lat": [lon[0], lat[0]],
                  "candidate_end_lon_lat": [lon[1], lat[1]],
                  "grid_shape": list(z.shape),
                  "candidate_cells_within_900m": len(rows),
                  "valid_terrain_cells": int(np.isfinite(z).sum()),
                  "candidate_hma_fraction_quantiles": {
                      "p0": float(np.nanpercentile(native, 0)),
                      "p10": float(np.nanpercentile(native, 10)),
                      "p50": float(np.nanpercentile(native, 50)),
                      "p90": float(np.nanpercentile(native, 90)),
                      "p100": float(np.nanpercentile(native, 100))},
                  "fill_dominated_fraction": float(np.mean(native < .5)),
                  "invalid_terrain_index_cells": int(np.count_nonzero(np.isfinite(field) & ~np.isfinite(z))),
                  "index_t300_max": float(np.nanmax(field)),
                  "index_t300_positive_cells": int(np.count_nonzero(field > 0)),
                  "median_hma_fraction_in_candidate": float(np.nanmedian(quality[rows, cols])),
                  "parameters": {"transverse_sigma_m": 120,
                                 "longitudinal_sigma_l_s": sigma_l,
                                 "input_peak_m3_s": qin_peak,
                                 "snapshot_s": 300,
                                 "candidate_band_max_distance_m": 900,
                                 "effective_volume_m3": one_d.V0_M3},
                  "input_sha256": {name: sha256(path) for name, path in input_paths.items()},
                  "raster": raster_path.name, "preview": preview_path.name,
                  "source_semantics": "36 Mm3 enters downstream Lende stage at distance-based proxy confluence",
                  "depth_claim": False}
        (OUT / "二维走廊投影试跑审计.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for width in WIDTHS:
        max_field = index_grid(z.shape, rows, cols, along, lateral, s,
                               peak, qin_peak, width)
        active = np.isfinite(max_field) & (max_field >= .03)
        rows_out.append({"transverse_sigma_m": width,
                         "index_threshold": .03,
                         "conditional_active_area_km2": float(active.sum() * 32 ** 2 / 1e6),
                         "active_cells": int(active.sum()),
                         "fill_dominated_fraction": float(np.mean(quality[active] < .5))
                         if active.any() else None,
                         "max_index": float(np.nanmax(max_field))})
        write_tif(OUT / f"二维条件强度_全时段峰值_宽度{width}.tif",
                  max_field, affine, crs)
        if width == 120:
            for idx, time in enumerate(TIMES):
                field = index_grid(z.shape, rows, cols, along, lateral, s,
                                   qs[:, idx], qin_peak, width)
                write_tif(OUT / f"二维条件强度_{time}秒.tif", field, affine, crs)
    with (OUT / "二维条件宽度敏感性.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    origin = reach.interpolate(0)
    lon, lat = crs_transform(crs, "EPSG:4326", [origin.x], [origin.y])
    report = {"model": "1D volume-conserving hydrograph with conditional 2D transverse Gaussian projection",
              "status": "exploratory spatial allocation, not 2D hydraulic simulation",
              "reach_length_m": reach.length, "candidate_upstream_lon_lat": [lon[0], lat[0]],
              "candidate_endpoint_is_surveyed_confluence": False,
              "width_sigma_m": list(WIDTHS), "snapshot_s": list(TIMES),
              "threshold": .03, "threshold_meaning": "dimensionless display threshold, not inundation boundary",
              "sigma_l_s": sigma_l, "input_peak_m3_s": qin_peak,
              "grid_cell_m": 32, "candidate_cells_within_900m": len(rows),
              "rows": rows_out,
              "limitations": ["candidate line not measured thalweg",
                              "lateral width is assumed, not inferred from flow hydraulics",
                              "index is not depth, speed, or inundation",
                              "same-event port hydrograph is calibrated, not independently predicted"]}
    (OUT / "二维条件投影审计.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
