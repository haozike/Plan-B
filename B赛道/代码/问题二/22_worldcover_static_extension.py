"""Compare the preserved three-factor index with a WorldCover bare-cover extension.

This is an uncalibrated case-description sensitivity experiment. No event labels.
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
from rasterio.warp import reproject, Resampling
from scipy import ndimage
from pyogrio import raw
from shapely import wkb

ATT = ROOT / "原始数据" / "附件"
DEM = next(ATT.glob("（7）*/DEM.tif"))
WORLD = next((ROOT / "外部数据" / "问题2").glob("ESA_WorldCover_10m_2021_v200_N27E084_Map*.tif"))
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
OUT = ROOT / "处理后数据" / "问题二"
OLD_RASTER = OUT / "静态条件基线_相对指数.tif"
OLD_RESULT = OUT / "静态条件基线_运行结果.json"


def geom(name):
    _, _, geoms, _ = raw.read(GDB, layer=name, force_2d=True)
    return wkb.loads(geoms[0])


def main():
    old_meta = json.loads(OLD_RESULT.read_text(encoding="utf-8"))
    with rasterio.open(DEM) as dem_ds, rasterio.open(OLD_RASTER) as score_ds, rasterio.open(WORLD) as lc_ds:
        if dem_ds.shape != score_ds.shape or dem_ds.transform != score_ds.transform:
            raise ValueError("Baseline and DEM grids differ")
        old = score_ds.read(1)
        z = dem_ds.read(1)
        shape, transform = dem_ds.shape, dem_ds.transform
        lc = np.zeros(shape, dtype=np.uint8)
        reproject(source=rasterio.band(lc_ds, 1), destination=lc,
                  src_transform=lc_ds.transform, src_crs=lc_ds.crs, src_nodata=0,
                  dst_transform=transform, dst_crs=dem_ds.crs, dst_nodata=0,
                  resampling=Resampling.nearest)
        profile = score_ds.profile.copy()
    if (lc == 0).any():
        raise ValueError("WorldCover has NoData on DEM grid; define valid supports before scoring")
    source = rasterize([(geom("UNOSAT_Landsat9_20260826_DetachmentZone"), 1)],
                       out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)
    flood = rasterize([(geom("UNOSAT_Multisensor_20260826_20260828_FloodExtent"), 1)],
                      out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)
    exclude = ndimage.binary_dilation(source | flood, iterations=67)
    source_z = z[source]
    matched = (~exclude) & (z >= np.quantile(source_z, .1)) & (z <= np.quantile(source_z, .9))
    if source.sum() != old_meta["source_pixels"] or matched.sum() != old_meta["matched_background_pixels"]:
        raise ValueError("Comparison support changed from preserved baseline")
    bare_frac = ndimage.uniform_filter((lc == 60).astype(np.float32), size=35, mode="nearest")
    bare_factor = np.clip(bare_frac / .5, 0, 1)

    def rank(score):
        source_median = float(np.median(score[source]))
        return {"source_median": source_median,
                "background_median": float(np.median(score[matched])),
                "source_median_percentile_vs_matched_background": float(100 * np.mean(score[matched] <= source_median))}

    variants = {}
    for bare_weight in (0.0, 0.1, 0.25, 0.4, 1.0):
        score = ((1 - bare_weight) * old + bare_weight * bare_factor).astype(np.float32)
        variants[str(bare_weight)] = rank(score)
        if bare_weight == 0.25:
            expanded = score
    tif = OUT / "静态条件扩展_WorldCover2021相对指数.tif"
    with rasterio.open(tif, "w", **profile) as dst:
        dst.write(expanded, 1)
        dst.update_tags(1, meaning="Uncalibrated four-factor static descriptor; 2021 bare/sparse vegetation is not sediment volume")
    result = {
        "hypothesis": "A 2021 bare/sparse vegetation proxy changes source ranking relative to the preserved three-factor baseline",
        "baseline_raster": str(OLD_RASTER.relative_to(ROOT)),
        "worldcover": str(WORLD.relative_to(ROOT)),
        "code_60_meaning": "Bare/sparse vegetation per original WorldCover TIFF legend",
        "bare_factor": "1km fraction of code 60 divided by 0.5 and capped at 1; 0.5 is a scaling constant, not trigger threshold",
        "source_pixels": int(source.sum()), "matched_background_pixels": int(matched.sum()),
        "worldcover_dem_grid_valid_pct": float(100 * np.mean(lc != 0)),
        "worldcover_source_code60_pct_on_dem_grid": float(100 * np.mean(lc[source] == 60)),
        "variants_bare_weight": variants,
        "four_factor_equivalent": "bare_weight=0.25; previous three equal-weighted factors each become 0.25",
        "limitation": "Post-event UNOSAT used only for case ranking; contest DEM original acquisition time unverified; historical land cover is not measured sediment volume; no train/test accuracy or probability",
        "output_raster": str(tif.relative_to(ROOT)),
    }
    (OUT / "静态条件扩展_WorldCover2021运行结果.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
