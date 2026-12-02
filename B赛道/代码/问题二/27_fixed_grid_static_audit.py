"""Fixed-grid audit of the static index; the post-event source only locates the case.

Run: python B赛道/代码/问题二/27_fixed_grid_static_audit.py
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
from pyogrio import raw
from shapely import wkb

DEM = next((ROOT / "原始数据" / "附件").glob("（7）*/DEM.tif"))
SCORE = ROOT / "处理后数据" / "问题二" / "静态条件基线_相对指数.tif"
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
OUT = ROOT / "处理后数据" / "问题二" / "固定网格静态条件边界敏感性.json"


def main() -> None:
    with rasterio.open(DEM) as ds:
        z = ds.read(1)
        transform = ds.transform
        shape = z.shape
        assert np.isfinite(z).all() and (z != ds.nodata).all()
        latitude = (ds.bounds.top + ds.bounds.bottom) / 2
    with rasterio.open(SCORE) as ds:
        assert ds.shape == shape and ds.transform == transform
        score = ds.read(1)
        assert np.isfinite(score).all()
    _, _, geoms, _ = raw.read(GDB, layer="UNOSAT_Landsat9_20260826_DetachmentZone", force_2d=True)
    assert len(geoms) == 1
    centroid = wkb.loads(geoms[0]).centroid
    source_row, source_col = rasterio.transform.rowcol(transform, centroid.x, centroid.y)
    assert 0 <= source_row < shape[0] and 0 <= source_col < shape[1]

    # 像元尺寸近似值仅用于选取整数瓦片大小。
    dx = abs(transform.a) * 111_320 * np.cos(np.deg2rad(latitude))
    dy = abs(transform.e) * 111_132
    records = []
    for side_m in (1000, 2000, 3000):
        height = round(side_m / dy)
        width = round(side_m / dx)
        for row_shift, col_shift in ((0, 0), (height // 2, width // 2)):
            # 格网原点由DEM边界决定，不依赖事件源区。
            tiles = []
            for r0 in range(-row_shift, shape[0], height):
                for c0 in range(-col_shift, shape[1], width):
                    r1, c1 = min(r0 + height, shape[0]), min(c0 + width, shape[1])
                    rr, cc = max(r0, 0), max(c0, 0)
                    if (r1 - rr) * (c1 - cc) < 0.8 * height * width:
                        continue
                    tiles.append({
                        "mean_score": float(score[rr:r1, cc:c1].mean()),
                        "mean_elevation_m": float(z[rr:r1, cc:c1].mean()),
                        "case_centroid_inside": r0 <= source_row < r1 and c0 <= source_col < c1,
                    })
            case = [tile for tile in tiles if tile["case_centroid_inside"]]
            assert len(case) == 1, (side_m, row_shift, col_shift, len(case))
            case = case[0]
            all_scores = np.asarray([tile["mean_score"] for tile in tiles])
            matched = {}
            for tolerance_m in (250, 500):
                matched_scores = np.asarray([
                    tile["mean_score"] for tile in tiles
                    if abs(tile["mean_elevation_m"] - case["mean_elevation_m"]) <= tolerance_m
                ])
                matched[str(tolerance_m)] = {
                    "n_tiles": len(matched_scores),
                    "case_tile_percentile": float(100 * np.mean(matched_scores <= case["mean_score"])),
                }
            records.append({
                "tile_side_nominal_m": side_m,
                "tile_shape_pixels": [height, width],
                "origin_shift_pixels": [row_shift, col_shift],
                "n_full_tiles": len(tiles),
                "case_tile_mean_score": case["mean_score"],
                "case_tile_mean_elevation_m": case["mean_elevation_m"],
                "case_tile_percentile_all_tiles": float(100 * np.mean(all_scores <= case["mean_score"])),
                "elevation_matched_comparisons": matched,
            })
    result = {
        "hypothesis": "The case-location static rank should not depend entirely on the traced source boundary",
        "method": "Fixed DEM-origin square grids; tile mean score; compare with all tiles and those within 250/500m of case tile mean elevation. Source polygon is used only to locate the retrospective case centroid.",
        "source_centroid_lonlat": [centroid.x, centroid.y],
        "input_time_limit": "DEM original acquisition date unknown; not an operational pre-event forecast",
        "not_model_validation": True,
        "input_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in (DEM, SCORE)},
        "records": records,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(records, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
