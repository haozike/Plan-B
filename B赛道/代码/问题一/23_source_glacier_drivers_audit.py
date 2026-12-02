#!/usr/bin/env python
"""Audit supplied 30 m static glacier drivers over the Q1 broad source zone.

Run: python B赛道/代码/问题一/23_source_glacier_drivers_audit.py
These are descriptive historical/background layers, not 2026 trigger observations.
AI-assisted draft; team review required for competition use.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
sys.path.insert(0, str(B / "环境" / "b_deps"))
import h5py  # noqa: E402
from rasterio.features import geometry_mask  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402
from shapely.geometry import mapping, shape  # noqa: E402

spec = importlib.util.spec_from_file_location("source_audit", HERE / "05_source_dhdt_audit.py")
source_audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(source_audit)

OUT = B / "处理后数据" / "问题一" / "16_源区冰川地形动力背景"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(values: np.ndarray) -> dict:
    return {
        "valid_pixels": int(values.size),
        "median": float(np.median(values)) if values.size else None,
        "mean": float(values.mean()) if values.size else None,
        "q10": float(np.quantile(values, 0.1)) if values.size else None,
        "q90": float(np.quantile(values, 0.9)) if values.size else None,
        "minimum": float(values.min()) if values.size else None,
        "maximum": float(values.max()) if values.size else None,
    }


def main() -> None:
    files = list((B / "原始数据" / "附件").rglob("*.nc"))
    if len(files) != 1:
        raise RuntimeError(f"Expected one attachment-4 NetCDF, got {len(files)}")
    nc = files[0]
    polygon, source_info = source_audit.read_polygon()
    source = shape(polygon)
    annulus = source.buffer(2000).difference(source)
    rows = []
    with h5py.File(nc, "r") as ds:
        x = np.asarray(ds["x"][:], dtype=float)
        y = np.asarray(ds["y"][:], dtype=float)
        dx, dy = float(np.median(np.diff(x))), float(np.median(np.diff(y)))
        if not (np.isclose(dx, 30) and np.isclose(dy, -30)):
            raise ValueError(f"Unexpected grid spacing {dx}, {dy}")
        transform = from_origin(x[0] - dx / 2, y[0] - dy / 2, dx, -dy)
        grid_shape = (len(y), len(x))
        inside_source = geometry_mask([polygon], out_shape=grid_shape, transform=transform,
                                      invert=True, all_touched=False)
        inside_ring = geometry_mask([mapping(annulus)], out_shape=grid_shape, transform=transform,
                                    invert=True, all_touched=False)
        ice = np.asarray(ds["glacier_mask"][:], dtype=float)
        ice_valid = np.isfinite(ice) & np.isclose(ice, 1)
        supports = {"宽源区全部": inside_source,
                    "宽源区冰川": inside_source & ice_valid,
                    "周边2km冰川": inside_ring & ice_valid,
                    "周边2km全部": inside_ring}
        for support_name, support_mask in supports.items():
            for field in ("dem", "slope", "thickness", "v"):
                values = np.asarray(ds[field][:], dtype=float)
                valid = support_mask & np.isfinite(values)
                rows.append({"support": support_name, "field": field,
                             "support_pixels": int(support_mask.sum()),
                             "coverage_fraction": float(valid.sum() / support_mask.sum()) if support_mask.sum() else None,
                             "unit": str(ds[field].attrs.get("units", "")), **summarize(values[valid])})
    result = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "source_static_drivers.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "input_nc": str(nc), "input_sha256": sha256(nc),
        "source_polygon": source_info, "source_polygon_name": source_audit.LAYER,
        "crs": "EPSG:32645", "grid_m": 30,
        "supports": "Pixel-center within UNOSAT broad interpreted source; its intersection with attachment-4 RGI6 mask; 2 km buffer excluding source, all on supplied NetCDF grid.",
        "source_center_pixels": int(inside_source.sum()),
        "source_glacier_center_pixels": int((inside_source & ice_valid).sum()),
        "limit": "Source polygon not validated failure perimeter. Thickness is Farinotti et al. 2019 consensus and speed is 2014-2024 climatology; ring is spatially correlated and grid-limited; no causal significance or collapse volume.",
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result[["support", "field", "support_pixels", "valid_pixels", "coverage_fraction", "median", "q10", "q90"]].to_string(index=False))


if __name__ == "__main__":
    main()
