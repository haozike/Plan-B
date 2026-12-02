"""Check ESA WorldCover 2021 coverage of UNOSAT source and flood extent.

Land cover is a 2021 historical proxy, not 2026 mobile sediment volume.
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
from rasterio.features import rasterize
from rasterio.windows import from_bounds, transform as window_transform
from pyogrio import raw
from shapely import wkb

WORLD = next((ROOT / "外部数据" / "问题2").glob("ESA_WorldCover_10m_2021_v200_N27E084_Map*.tif"))
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
OUT = ROOT / "处理后数据" / "问题二" / "WorldCover2021源区影响范围覆盖审计.json"


def read_one(layer):
    _, _, geoms, _ = raw.read(GDB, layer=layer, force_2d=True)
    if len(geoms) != 1:
        raise ValueError(f"Expected one geometry in {layer}")
    return wkb.loads(geoms[0])


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def summarize(ds, geometry):
    win = from_bounds(*geometry.bounds, transform=ds.transform).round_offsets().round_lengths()
    win = win.intersection(rasterio.windows.Window(0, 0, ds.width, ds.height))
    data = ds.read(1, window=win)
    mask = rasterize([(geometry, 1)], out_shape=data.shape,
                     transform=window_transform(win, ds.transform),
                     fill=0, dtype="uint8", all_touched=False).astype(bool)
    values = data[mask]
    valid = values[values != ds.nodata]
    unique, counts = np.unique(valid, return_counts=True)
    return {"support_pixels": int(mask.sum()), "valid_pixels": int(valid.size),
            "valid_pct": float(100 * valid.size / mask.sum()) if mask.any() else None,
            "class_code_counts": {str(int(k)): int(v) for k, v in zip(unique, counts)},
            "bare_sparse_pct_of_valid": float(100 * np.mean(valid == 60)) if valid.size else None,
            "snow_ice_pct_of_valid": float(100 * np.mean(valid == 70)) if valid.size else None,
            "pixel_center_rule": True}


def main():
    source = read_one("UNOSAT_Landsat9_20260826_DetachmentZone")
    flood = read_one("UNOSAT_Multisensor_20260826_20260828_FloodExtent")
    with rasterio.open(WORLD) as ds:
        if ds.crs.to_epsg() != 4326 or ds.nodata != 0 or ds.count != 1:
            raise ValueError("Unexpected WorldCover grid/NoData")
        tags = ds.tags()
        if tags.get("product_tile") != "N27E084" or tags.get("product_version") != "V2.0.0":
            raise ValueError("Unexpected WorldCover product/tile")
        result = {
            "source_file": str(WORLD.relative_to(ROOT)),
            "source_size_bytes": WORLD.stat().st_size,
            "sha256": sha256(WORLD),
            "product": {"title": tags.get("title"), "time_start": tags.get("time_start"),
                        "time_end": tags.get("time_end"), "tile": tags.get("product_tile"),
                        "version": tags.get("product_version"), "bounds": list(ds.bounds),
                        "shape": list(ds.shape), "nodata": ds.nodata,
                        "legend": tags.get("legend")},
            "supports": {
                "UNOSAT宽源区": summarize(ds, source),
                "UNOSAT洪水影响范围": summarize(ds, flood),
            },
            "limitation": "WorldCover 2021 is historical categorical land cover; bare/sparse vegetation is not measured erodible volume. UNOSAT geometries are post-event and used only for spatial audit.",
        }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"supports": result["supports"], "sha256": result["sha256"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
