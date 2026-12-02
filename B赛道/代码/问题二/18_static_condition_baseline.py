"""Uncalibrated static-condition baseline from contest DEM and historical RGI6.

Run: D:\\python\\python.exe "B赛道\\代码\\问题二\\18_static_condition_baseline.py"
Post-event UNOSAT geometry is used only for descriptive case comparison.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))

import rasterio
from rasterio.features import rasterize
from scipy import ndimage
from pyogrio import raw
from shapely import wkb

ATT = ROOT / "原始数据" / "附件"
DEM = next(ATT.glob("（7）*/DEM.tif"))
RGI = next(ATT.rglob("RGI_V6_JilongFlood_Buffer_200km.shp"))
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
OUT = ROOT / "处理后数据" / "问题二"
WEIGHTS = np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)
SCALES = {"slope_deg": 45.0, "relief_1km_m": 1000.0, "glacier_fraction_1km": 0.5}


def case_geometry(layer):
    _, _, geoms, _ = raw.read(GDB, layer=layer, force_2d=True)
    if len(geoms) != 1:
        raise ValueError(f"Expected one geometry for {layer}")
    return wkb.loads(geoms[0])


def describe(values):
    return {"n_pixels": int(values.size), "median": float(np.median(values)),
            "q10": float(np.quantile(values, .1)), "q90": float(np.quantile(values, .9))}


def main():
    with rasterio.open(DEM) as ds:
        profile = ds.profile.copy()
        transform, shape, bounds = ds.transform, (ds.height, ds.width), ds.bounds
        z = ds.read(1).astype(np.float32)
        valid = np.isfinite(z) & (z != ds.nodata)
        phi = np.deg2rad((bounds.bottom + bounds.top) / 2)
        a, e2 = 6378137.0, 6.69437999014e-3
        den = np.sqrt(1 - e2 * np.sin(phi) ** 2)
        dx = np.pi / 180 * abs(transform.a) * a / den * np.cos(phi)
        dy = np.pi / 180 * abs(transform.e) * a * (1 - e2) / den ** 3
    if not valid.all():
        raise ValueError("This baseline expects the fully valid contest DEM; audit missing cells first")
    window = int(round(1000.0 / np.sqrt(dx * dy)))
    if window % 2 == 0:
        window += 1
    gy, gx = np.gradient(z, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    relief = ndimage.maximum_filter(z, size=window, mode="nearest") - ndimage.minimum_filter(z, size=window, mode="nearest")

    _, _, glacier_geoms, _ = raw.read(str(RGI), bbox=tuple(bounds), force_2d=True)
    glacier = rasterize(((wkb.loads(g), 1) for g in glacier_geoms if g is not None),
                        out_shape=shape, transform=transform, fill=0,
                        dtype="uint8", all_touched=False).astype(np.float32)
    glacier_frac = ndimage.uniform_filter(glacier, size=window, mode="nearest")

    factors = np.stack([
        np.clip(slope / SCALES["slope_deg"], 0, 1),
        np.clip(relief / SCALES["relief_1km_m"], 0, 1),
        np.clip(glacier_frac / SCALES["glacier_fraction_1km"], 0, 1),
    ])
    source = rasterize([(case_geometry("UNOSAT_Landsat9_20260826_DetachmentZone"), 1)],
                       out_shape=shape, transform=transform, fill=0,
                       dtype="uint8", all_touched=False).astype(bool)
    flood = rasterize([(case_geometry("UNOSAT_Multisensor_20260826_20260828_FloodExtent"), 1)],
                      out_shape=shape, transform=transform, fill=0,
                      dtype="uint8", all_touched=False).astype(bool)
# 比较背景排除空间相邻像元。
    exclude = ndimage.binary_dilation(source | flood, iterations=67)
    source_z = z[source]
    matched = (~exclude) & (z >= np.quantile(source_z, .1)) & (z <= np.quantile(source_z, .9))
    if source.sum() < 100 or matched.sum() < 100:
        raise RuntimeError("Too few source or elevation-matched comparison pixels")

    def evaluate(weights):
        score = np.tensordot(weights, factors, axes=(0, 0)).astype(np.float32)
        source_median = float(np.median(score[source]))
        return score, {
            "source": describe(score[source]),
            "matched_background": describe(score[matched]),
            "source_median_percentile_vs_matched_background": float(100 * np.mean(score[matched] <= source_median)),
        }

    score, baseline = evaluate(WEIGHTS)
    sensitivity = []
    for factor in range(3):
        for multiplier in (0.8, 1.2):
            w = WEIGHTS.copy()
            w[factor] *= multiplier
            w /= w.sum()
            _, check = evaluate(w)
            sensitivity.append({"factor": ["坡度", "1公里地形起伏", "1公里冰川比例"][factor],
                                "multiplier": multiplier, "weights": w.tolist(),
                                "source_median_percentile_vs_matched_background": check["source_median_percentile_vs_matched_background"]})
    ablation = {}
    for name, weights in {
        "仅坡度": [1.0, 0.0, 0.0],
        "仅地形起伏": [0.0, 1.0, 0.0],
        "仅冰川比例": [0.0, 0.0, 1.0],
        "无冰川_坡度起伏等权": [0.5, 0.5, 0.0],
    }.items():
        _, check = evaluate(np.array(weights, dtype=float))
        ablation[name] = check
    OUT.mkdir(parents=True, exist_ok=True)
    profile.update(dtype="float32", count=1, compress="deflate", nodata=-9999.0)
    tif = OUT / "静态条件基线_相对指数.tif"
    with rasterio.open(tif, "w", **profile) as dst:
        dst.write(score, 1)
        dst.update_tags(1, meaning="Uncalibrated relative static-condition index; not probability or hazard threshold")
    result = {
        "hypothesis": "The mapped broad source has elevated static terrain/cryosphere conditions compared with elevation-matched background",
        "input_time_scope": "Contest DEM acquisition timing not verified; RGI6 historical glacier outline; no UNOSAT geometry in score factors, but DEM cannot yet be claimed as prospectively available",
        "factors": ["slope/45deg capped at 1", "1km local relief/1000m capped at 1", "1km RGI6 glacier fraction/0.5 capped at 1"],
        "scale_constants_are_not_trigger_thresholds": SCALES,
        "weights": WEIGHTS.tolist(), "window_pixels": window,
        "background_definition": "DEM pixels within source elevation P10-P90, excluding source/flood masks dilated by 67 pixels (about 2km); comparison only, not verified non-events",
        "source_pixels": int(source.sum()), "matched_background_pixels": int(matched.sum()),
        "baseline": baseline, "weight_sensitivity": sensitivity, "factor_ablation": ablation,
        "limitation": "No dated occurrence/non-occurrence labels, no train/test accuracy, no calibrated probability; post-event source used only to compare ranks",
        "raster": str(tif.relative_to(ROOT)),
    }
    (OUT / "静态条件基线_运行结果.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
