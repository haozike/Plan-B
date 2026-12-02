"""Audit whether mapped UNOSAT flood pixels connect the broad source and port.

The product is post-event flood/affected extent, not a measured debris-flow path.
Run: D:\\python\\python.exe "B赛道\\代码\\问题二\\16_unosat_connectivity_audit.py"
"""
from __future__ import annotations

import json
import sys
import heapq
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))

import rasterio
from rasterio.features import rasterize
from scipy import ndimage
from pyogrio import raw
from shapely import wkb
from shapely.geometry import Point

DEM = next((ROOT / "原始数据" / "附件").glob("（7）*/DEM.tif"))
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
OUT = ROOT / "处理后数据" / "问题二" / "UNOSAT源区至口岸连通性审计.json"
PORT = (85.37751083772079, 28.278553539886374)


def read_one(layer: str):
    _, _, geoms, _ = raw.read(GDB, layer=layer, force_2d=True)
    if len(geoms) != 1:
        raise ValueError(f"Expected one geometry in {layer}; found {len(geoms)}")
    return wkb.loads(geoms[0])


def shortest_mask_distance(mask: np.ndarray, target: np.ndarray, start: tuple[int, int],
                           dx: float, dy: float):
    """Minimum eight-neighbor distance inside a mapped mask, not a flow path."""
    ny, nx = mask.shape
    dist = np.full(mask.shape, np.inf, dtype=np.float64)
    visited = np.zeros(mask.shape, dtype=bool)
    dist[start] = 0.0
    heap = [(0.0, start[0], start[1])]
    moves = [(dr, dc, float(np.hypot(dr * dy, dc * dx)))
             for dr in (-1, 0, 1) for dc in (-1, 0, 1) if dr or dc]
    while heap:
        d, r, c = heapq.heappop(heap)
        if visited[r, c]:
            continue
        visited[r, c] = True
        if target[r, c]:
            return float(d), (int(r), int(c)), int(visited.sum())
        for dr, dc, weight in moves:
            rr, cc = r + dr, c + dc
            if 0 <= rr < ny and 0 <= cc < nx and mask[rr, cc] and not visited[rr, cc]:
                nd = d + weight
                if nd < dist[rr, cc]:
                    dist[rr, cc] = nd
                    heapq.heappush(heap, (nd, rr, cc))
    return None, None, int(visited.sum())


def main():
    source = read_one("UNOSAT_Landsat9_20260826_DetachmentZone")
    flood = read_one("UNOSAT_Multisensor_20260826_20260828_FloodExtent")
    with rasterio.open(DEM) as ds:
        shape = (ds.height, ds.width)
        transform = ds.transform
        dem = ds.read(1)
        row, col = ds.index(*PORT)
        pixel_width_m = abs(transform.a) * 111_320 * np.cos(np.deg2rad(PORT[1]))
        pixel_height_m = abs(transform.e) * 110_540

    masks = {}
    for name, geom in (("source", source), ("flood", flood)):
        masks[name] = rasterize(
            [(geom, 1)], out_shape=shape, transform=transform,
            fill=0, dtype="uint8", all_touched=False,
        ).astype(bool)

    labels, n_components = ndimage.label(masks["flood"], structure=np.ones((3, 3), dtype=np.uint8))
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    port_label = int(labels[row, col]) if 0 <= row < shape[0] and 0 <= col < shape[1] else 0
    source_labels, counts = np.unique(labels[masks["source"]], return_counts=True)
    overlap = {str(int(k)): int(v) for k, v in zip(source_labels, counts) if k != 0}
    source_flood = masks["source"] & masks["flood"]
    port_connected_source_pixels = int(np.count_nonzero(masks["source"] & (labels == port_label))) if port_label else 0

    # 四邻域结果用于检查连通性是否仅由对角相接造成。
    labels4, n_components4 = ndimage.label(masks["flood"], structure=ndimage.generate_binary_structure(2, 1))
    port_label4 = int(labels4[row, col])
    overlap4 = int(np.count_nonzero(masks["source"] & (labels4 == port_label4))) if port_label4 else 0

    # 像元中心栅格化可能漏掉狭窄多边形带，需报告其敏感性。
    touched_flood = rasterize([(flood, 1)], out_shape=shape, transform=transform,
                              fill=0, dtype="uint8", all_touched=True).astype(bool)
    touched_labels, touched_n = ndimage.label(touched_flood, structure=np.ones((3, 3), dtype=np.uint8))
    touched_port_label = int(touched_labels[row, col])
    touched_overlap = int(np.count_nonzero(masks["source"] & (touched_labels == touched_port_label))) if touched_port_label else 0

    path_m, closest_source_cell, visited_count = shortest_mask_distance(
        masks["flood"], masks["source"], (row, col), pixel_width_m, pixel_height_m
    ) if port_connected_source_pixels else (None, None, 0)
    closest_source_elevation = float(dem[closest_source_cell]) if closest_source_cell else None

    # 另行检查多边形几何，以识别栅格边界影响。
    port_point = Point(*PORT)
    result = {
        "hypothesis": "UNOSAT post-event mapped extent forms one raster-connected region from broad source to port",
        "data_semantics": "UNOSAT flood/affected extent, not a measured debris-flow centerline or a pre-event predictor",
        "rasterization": "Contest DEM grid; pixel-center inclusion; eight-neighbor connectivity; no gap filling",
        "dem_shape": list(shape),
        "approx_pixel_size_m_at_port": {"east_west": float(pixel_width_m), "north_south": float(pixel_height_m)},
        "source_pixels": int(masks["source"].sum()),
        "flood_pixels": int(masks["flood"].sum()),
        "source_flood_overlap_pixels": int(source_flood.sum()),
        "flood_component_count": int(n_components),
        "largest_component_pixels": int(sizes.max()),
        "port": {"lon": PORT[0], "lat": PORT[1], "row": int(row), "col": int(col),
                 "dem_elevation_m": float(dem[row, col]), "in_flood_polygon": bool(flood.covers(port_point)),
                 "raster_component": port_label},
        "source_intersecting_component_pixels": overlap,
        "source_pixels_in_port_component": port_connected_source_pixels,
        "source_to_port_raster_connected": bool(port_connected_source_pixels),
        "minimum_distance_inside_mapped_extent_m": path_m,
        "minimum_distance_meaning": "Eight-neighbor raster shortest distance from port to any broad-source pixel; not an observed trajectory",
        "closest_source_raster_cell": list(closest_source_cell) if closest_source_cell else None,
        "closest_source_dem_elevation_m": closest_source_elevation,
        "port_to_closest_source_dem_drop_m": closest_source_elevation - float(dem[row, col]) if closest_source_cell else None,
        "shortest_distance_search_visited_pixels": visited_count,
        "sensitivity": {
            "four_neighbor_component_count": int(n_components4),
            "four_neighbor_source_pixels_in_port_component": overlap4,
            "four_neighbor_connected": bool(overlap4),
            "all_touched_flood_pixels": int(touched_flood.sum()),
            "all_touched_eight_neighbor_component_count": int(touched_n),
            "all_touched_source_pixels_in_port_component": touched_overlap,
            "all_touched_eight_neighbor_connected": bool(touched_overlap),
        },
        "limitation": "Connectivity of mapped flood pixels does not prove a single physical flow path or timing; the source polygon is broad and post-event interpreted.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
