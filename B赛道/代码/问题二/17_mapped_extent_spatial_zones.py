"""Describe terrain and historical glacier cover along mapped source-port extent.

Zones are thirds of minimum eight-neighbor distance inside the UNOSAT flood
extent. They are descriptive spatial supports, not an observed flow trajectory.
Run: D:\\python\\python.exe "B赛道\\代码\\问题二\\17_mapped_extent_spatial_zones.py"
"""
from __future__ import annotations

import csv
import heapq
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))

import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from pyogrio import raw
from shapely import wkb

ATT = ROOT / "原始数据" / "附件"
DEM = next(ATT.glob("（7）*/DEM.tif"))
LC_FILES = {year: next(ATT.glob(f"（5）*/jilong_LUCD_{year}.tif")) for year in range(2020, 2024)}
RGI = next(ATT.rglob("RGI_V6_JilongFlood_Buffer_200km.shp"))
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
OUT = ROOT / "处理后数据" / "问题二"
PORT = (85.37751083772079, 28.278553539886374)


def geom(layer):
    _, _, geoms, _ = raw.read(GDB, layer=layer, force_2d=True)
    if len(geoms) != 1:
        raise ValueError(f"Expected one geometry in {layer}; got {len(geoms)}")
    return wkb.loads(geoms[0])


def raster_mask(geometry, shape, transform):
    return rasterize([(geometry, 1)], out_shape=shape, transform=transform,
                     fill=0, dtype="uint8", all_touched=False).astype(bool)


def mask_distance(mask, seeds, dx, dy):
    ny, nx = mask.shape
    distance = np.full(mask.shape, np.inf, dtype=np.float64)
    heap = []
    for r, c in np.argwhere(mask & seeds):
        r, c = int(r), int(c)
        distance[r, c] = 0.0
        heap.append((0.0, r, c))
    heapq.heapify(heap)
    moves = [(dr, dc, float(np.hypot(dr * dy, dc * dx)))
             for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    while heap:
        d, r, c = heapq.heappop(heap)
        if d != distance[r, c]:
            continue
        for dr, dc, step in moves:
            rr, cc = r + dr, c + dc
            if 0 <= rr < ny and 0 <= cc < nx and mask[rr, cc]:
                nd = d + step
                if nd < distance[rr, cc]:
                    distance[rr, cc] = nd
                    heapq.heappush(heap, (nd, rr, cc))
    return distance


def summary(name, selection, z, slope, glacier, lc):
    zz = z[selection & np.isfinite(z)]
    ss = slope[selection & np.isfinite(slope)]
    codes = lc[selection & (lc != 0)]
    return {
        "zone": name, "pixels": int(selection.sum()),
        "elevation_valid_pixels": int(zz.size),
        "elevation_median_m": float(np.median(zz)) if zz.size else None,
        "elevation_p10_m": float(np.quantile(zz, .1)) if zz.size else None,
        "elevation_p90_m": float(np.quantile(zz, .9)) if zz.size else None,
        "slope_valid_pixels": int(ss.size),
        "slope_median_deg": float(np.median(ss)) if ss.size else None,
        "slope_p10_deg": float(np.quantile(ss, .1)) if ss.size else None,
        "slope_p90_deg": float(np.quantile(ss, .9)) if ss.size else None,
        "slope_over_30_pct": float(100 * np.mean(ss > 30)) if ss.size else None,
        "rgi6_glacier_pixels": int((selection & glacier).sum()),
        "rgi6_glacier_fraction_pct": float(100 * np.mean(glacier[selection])) if selection.any() else None,
        "landcover_2023_valid_pixels": int(codes.size),
        "landcover_2023_code_counts": json.dumps(dict(sorted(Counter(map(int, codes)).items())), ensure_ascii=False),
    }


def main():
    source = geom("UNOSAT_Landsat9_20260826_DetachmentZone")
    flood = geom("UNOSAT_Multisensor_20260826_20260828_FloodExtent")
    with rasterio.open(DEM) as ds:
        if ds.crs.to_epsg() != 4326:
            raise ValueError(f"Unexpected DEM CRS: {ds.crs}")
        transform, shape, bounds = ds.transform, (ds.height, ds.width), ds.bounds
        z = ds.read(1).astype(np.float32)
        z[~np.isfinite(z) | (z == ds.nodata)] = np.nan
        port_rc = ds.index(*PORT)
        phi = np.deg2rad((bounds.bottom + bounds.top) / 2)
        a, e2 = 6378137.0, 6.69437999014e-3
        den = np.sqrt(1 - e2 * np.sin(phi) ** 2)
        dx = np.pi / 180 * abs(transform.a) * a / den * np.cos(phi)
        dy = np.pi / 180 * abs(transform.e) * a * (1 - e2) / den ** 3
        gy, gx = np.gradient(z, dy, dx)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        lc = np.zeros(shape, dtype=np.uint16)
        with rasterio.open(LC_FILES[2023]) as lc_ds:
            reproject(source=rasterio.band(lc_ds, 1), destination=lc,
                      src_transform=lc_ds.transform, src_crs=lc_ds.crs,
                      src_nodata=lc_ds.nodata, dst_transform=transform, dst_crs=ds.crs,
                      dst_nodata=0, resampling=Resampling.nearest)

    source_mask = raster_mask(source, shape, transform)
    flood_mask = raster_mask(flood, shape, transform)
    if not flood_mask[port_rc] or not (source_mask & flood_mask).any():
        raise RuntimeError("Port or source not on mapped flood raster")
    _, _, glacier_geoms, _ = raw.read(str(RGI), bbox=tuple(bounds), force_2d=True)
    glacier = rasterize(((wkb.loads(g), 1) for g in glacier_geoms if g is not None),
                        out_shape=shape, transform=transform, fill=0,
                        dtype="uint8", all_touched=False).astype(bool)

    distance = mask_distance(flood_mask, source_mask, dx, dy)
    port_distance = float(distance[port_rc])
    if not np.isfinite(port_distance):
        raise RuntimeError("Source and port disconnected in eight-neighbor mapped raster")
    # 纳入源区至口岸源距范围内的已制图像元，
    # 包括侧支；这些带状区域不视为实测沟道。
    corridor = flood_mask & np.isfinite(distance) & (distance <= port_distance)
    bins = [0, port_distance / 3, 2 * port_distance / 3, port_distance]
    zones = {
        "源区侧三分段": corridor & (distance < bins[1]),
        "中间三分段": corridor & (distance >= bins[1]) & (distance < bins[2]),
        "口岸侧三分段": corridor & (distance >= bins[2]),
    }
    rows = [summary(name, mask, z, slope, glacier, lc) for name, mask in zones.items()]
    rows.insert(0, summary("UNOSAT宽源区", source_mask, z, slope, glacier, lc))
    rows.append(summary("源区至口岸映射范围", corridor, z, slope, glacier, lc))

    coverage_by_year = {}
    for year, path in LC_FILES.items():
        if year == 2023:
            lc_year = lc
        else:
            lc_year = np.zeros(shape, dtype=np.uint16)
            with rasterio.open(path) as lc_ds:
                reproject(source=rasterio.band(lc_ds, 1), destination=lc_year,
                          src_transform=lc_ds.transform, src_crs=lc_ds.crs,
                          src_nodata=lc_ds.nodata, dst_transform=transform, dst_crs="EPSG:4326",
                          dst_nodata=0, resampling=Resampling.nearest)
        coverage_by_year[str(year)] = {
            name: {"valid_pixels": int((mask & (lc_year != 0)).sum()),
                   "support_pixels": int(mask.sum()),
                   "coverage_pct": float(100 * np.mean(lc_year[mask] != 0)) if mask.any() else None}
            for name, mask in {"宽源区": source_mask, "源区至口岸映射范围": corridor}.items()
        }

    OUT.mkdir(parents=True, exist_ok=True)
    table = OUT / "UNOSAT源区口岸空间分段描述.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {
        "hypothesis": "Terrain and historical glacier cover vary along mapped source-port extent",
        "distance_method": "Eight-neighbor raster shortest distance within post-event UNOSAT mapped flood extent, from all broad-source pixels",
        "zone_definition": "Equal thirds of source-to-port mapped-mask distance; includes lateral mapped branches before the port distance",
        "port_distance_m": port_distance,
        "distance_bin_edges_m": bins,
        "dem_approx_pixel_m": [dx, dy],
        "rgi6_features_in_dem_bbox": len(glacier_geoms),
        "landcover_note": "2023 attachment codes are reported numerically; no verified class legend in local metadata",
        "landcover_coverage_2020_2023": coverage_by_year,
        "limitations": "Post-event mapped extent is used only for case description, not pre-event prediction; RGI6 is historical; DEM slope is local central-difference approximation; zones are not independent validation samples",
        "rows": rows,
    }
    (OUT / "UNOSAT源区口岸空间分段描述.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
