"""Audit downloaded HydroRIVERS topology against UNOSAT source and port.

No automatic stream burning or model training. River geometry and topology are
coarse reference data; a connected route is not proof of the 2026 flow path.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))

import pyogrio
from pyogrio import raw
from shapely import wkb
from shapely.geometry import Point
from shapely.ops import transform as geom_transform

SHAPE = next((ROOT / "外部数据" / "问题2").rglob("HydroRIVERS_v10_as.shp"))
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
OUT = ROOT / "处理后数据" / "问题二" / "HydroRIVERS源区口岸拓扑核验.json"
PORT = Point(85.37751083772079, 28.278553539886374)
BBOX = (85.15, 28.20, 85.75, 28.65)


def source_geom():
    _, _, geoms, _ = raw.read(GDB, layer="UNOSAT_Landsat9_20260826_DetachmentZone", force_2d=True)
    if len(geoms) != 1:
        raise ValueError("Expected one UNOSAT source geometry")
    return wkb.loads(geoms[0])


def main():
    info = pyogrio.read_info(SHAPE)
    if info["crs"] != "EPSG:4326":
        raise ValueError(f"Unexpected HydroRIVERS CRS: {info['crs']}")
    meta, _, geometries, fields = raw.read(SHAPE, bbox=BBOX, force_2d=True,
                                       columns=["HYRIV_ID", "NEXT_DOWN", "UPLAND_SKM", "ORD_STRA", "LENGTH_KM"])
    # pyogrio保留源数据字段顺序，而非请求的列顺序。
    cols = dict(zip(meta["fields"], fields))
    # 局部切平面距离足以用于此范围内的端点匹配。
    phi = np.deg2rad(28.4)
    a, e2 = 6378137.0, 6.69437999014e-3
    den = np.sqrt(1 - e2 * np.sin(phi) ** 2)
    mx = np.pi / 180 * a / den * np.cos(phi)
    my = np.pi / 180 * a * (1 - e2) / den ** 3

    def to_m(x, y, z=None):
        return ((x - 85.5) * mx, (y - 28.4) * my)
    source = geom_transform(to_m, source_geom())
    port = geom_transform(to_m, PORT)
    reaches = {}
    for i, blob in enumerate(geometries):
        if blob is None:
            continue
        rid = int(cols["HYRIV_ID"][i])
        line = geom_transform(to_m, wkb.loads(blob))
        reaches[rid] = {
            "down": int(cols["NEXT_DOWN"][i]),
            "upland_km2": float(cols["UPLAND_SKM"][i]),
            "strahler": int(cols["ORD_STRA"][i]),
            "length_km": float(cols["LENGTH_KM"][i]),
            "source_distance_m": float(line.distance(source)),
            "port_distance_m": float(line.distance(port)),
            "intersects_source_polygon": bool(line.intersects(source)),
        }

    source_rank = sorted(reaches, key=lambda k: reaches[k]["source_distance_m"])
    port_rank = sorted(reaches, key=lambda k: reaches[k]["port_distance_m"])
    candidates = []
    source_candidates = [k for k in source_rank if reaches[k]["source_distance_m"] <= 500]
    for src in source_candidates:
        seen = set()
        chain = []
        current = src
        while current in reaches and current not in seen:
            chain.append(current)
            seen.add(current)
            current = reaches[current]["down"]
        for pos, rid in enumerate(chain):
            if reaches[rid]["port_distance_m"] <= 300:
                candidates.append({
                    "source_reach": src, "port_reach": rid,
                    "source_offset_m": reaches[src]["source_distance_m"],
                    "port_offset_m": reaches[rid]["port_distance_m"],
                    "combined_offset_m": reaches[src]["source_distance_m"] + reaches[rid]["port_distance_m"],
                    "path_reaches": pos + 1,
                    "path_length_km_sum": float(sum(reaches[x]["length_km"] for x in chain[:pos + 1])),
                    "source_upstream_km2": reaches[src]["upland_km2"],
                    "port_upstream_km2": reaches[rid]["upland_km2"],
                    "reach_ids": chain[:pos + 1],
                })
    candidates.sort(key=lambda x: (x["combined_offset_m"], x["path_length_km_sum"]))
    best = candidates[0] if candidates else None
    nearest_port_alternatives = []
    for rid in port_rank[:3]:
        options = [c for c in candidates if c["port_reach"] == rid]
        best_option = min(options, key=lambda c: (c["combined_offset_m"], c["path_length_km_sum"])) if options else None
        nearest_port_alternatives.append({
            "port_reach": rid,
            "port_offset_m": reaches[rid]["port_distance_m"],
            "port_upstream_km2": reaches[rid]["upland_km2"],
            "connected_to_source_candidate": bool(options),
            "best_source_offset_m": best_option["source_offset_m"] if best_option else None,
            "best_connected_path_km": best_option["path_length_km_sum"] if best_option else None,
        })
    result = {
        "input_shapefile": str(SHAPE.relative_to(ROOT)),
        "hydrorivers_full_feature_count": int(info["features"]),
        "bbox_lonlat": BBOX,
        "bbox_reaches": len(reaches),
        "source_match_tolerance_m": 500,
        "port_match_tolerance_m": 300,
        "distance_coordinates": "Local WGS84 tangent-plane approximation at 28.4N; meters",
        "nearest_source_reaches": [dict(id=k, **reaches[k]) for k in source_rank[:5]],
        "nearest_port_reaches": [dict(id=k, **reaches[k]) for k in port_rank[:5]],
        "connected_candidate_count": len(candidates),
        "best_connected_candidate_by_endpoint_offset": best,
        "nearest_port_reach_ambiguity": nearest_port_alternatives,
        "interpretation_limit": "HydroRIVERS is a regional river network with source channels potentially omitted. Nearest reach matching and NEXT_DOWN connection are topology checks, not observed 2026 debris-flow route or duration.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("nearest_source_reaches", "nearest_port_reaches")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
