"""Compute an auditable first-pass slope summary from the competition DEM.

The source raster is geographic (EPSG:4326); derivatives use local WGS84 metric
pixel spacing at the DEM's mean latitude. This creates summary tables only, not
an analysis-ready projected slope raster.
Run from contest root:
    python "B赛道/代码/问题二/03_dem_slope_screen.py"
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "处理后数据" / "问题二"
DEM = next((ROOT / "原始数据" / "附件").glob("（7）*DEM数据/DEM.tif"))
# USGS ComCat滑坡事件坐标仅作候选锚点。
ANCHOR_LAT, ANCHOR_LON = 28.271, 85.515
# TPDC事件专题给出的灾害核心区及口岸位置。
PORT_LAT, PORT_LON = 28.2785, 85.3766
A = 6378137.0
E2 = 6.69437999014e-3
DEG = np.pi / 180.0

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def metric_spacing(lat_deg: float, dlon: float, dlat: float) -> tuple[float, float]:
    phi = np.deg2rad(lat_deg)
    den = np.sqrt(1.0 - E2*np.sin(phi)**2)
    prime_vertical = A/den
    meridional = A*(1.0-E2)/(den**3)
    return (DEG*dlon*prime_vertical*np.cos(phi), DEG*dlat*meridional)

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with Image.open(DEM) as im:
        raw = np.asarray(im, dtype=np.float64)
        tags = im.tag_v2
        model_scale = tags.get(33550)
        tiepoint = tags.get(33922)
        nodata = float(tags.get(42113, -32767))
        width, height = im.size
    if raw.ndim != 2 or model_scale is None or tiepoint is None:
        raise ValueError("Expected one-band georeferenced TIFF with scale/tiepoint tags")
    dlon, dlat = float(model_scale[0]), float(model_scale[1])
    lon0, lat0 = float(tiepoint[3]), float(tiepoint[4])
    valid = np.isfinite(raw) & (raw != nodata) & (raw > -1000)
    dem = np.where(valid, raw, np.nan)
    mean_lat = lat0 - (height/2)*dlat
    dx, dy = metric_spacing(mean_lat, dlon, dlat)
    # 使用中心差分，仅保留四个导数相邻像元均有效的位置。
    dzdx = (dem[1:-1, 2:] - dem[1:-1, :-2])/(2*dx)
    dzdy = (dem[2:, 1:-1] - dem[:-2, 1:-1])/(2*dy)
    interior_ok = (valid[1:-1, 2:] & valid[1:-1, :-2] & valid[2:, 1:-1] & valid[:-2, 1:-1])
    slope_interior = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    slope_valid = interior_ok & np.isfinite(slope_interior)
    slope_grid = np.full(raw.shape, np.nan, dtype=np.float32)
    slope_grid[1:-1, 1:-1][slope_valid] = slope_interior[slope_valid]
    slope = slope_grid[np.isfinite(slope_grid)]
    if not slope.size:
        raise ValueError("No valid slope pixels")
    qs = np.quantile(slope, [0,.05,.25,.5,.75,.90,.95,.99,1])
    stats = {"dem_path": str(DEM.relative_to(ROOT)), "dem_sha256": sha256(DEM),
             "width": width, "height": height, "band_count": 1, "dtype": str(raw.dtype),
             "crs": "EPSG:4326 (GeoTIFF GeoKeyDirectory EPSG code 4326)",
             "nodata": nodata, "pixel_size_deg": {"lon": dlon, "lat": dlat},
             "valid_elevation_pixels": int(valid.sum()), "valid_elevation_fraction": float(valid.mean()),
             "elevation_min_m": float(np.nanmin(dem)), "elevation_median_m": float(np.nanmedian(dem)),
             "elevation_max_m": float(np.nanmax(dem)), "mean_latitude_deg": float(mean_lat),
             "approx_metric_pixel_spacing_m": {"east_west": float(dx), "north_south": float(dy)},
             "slope_derivative_pixels": int(slope.size),
             "slope_quantiles_deg": {str(p): float(v) for p,v in zip([0,.05,.25,.5,.75,.90,.95,.99,1],qs)},
             "slope_area_fraction_pct": {f">{cut}_deg": float((slope>cut).mean()*100) for cut in [15,30,45,60]},
             "method_note": "Approximate local WGS84 tangent-plane metric spacing at mean latitude; central differences only; no hydrologic conditioning, reprojection or source-area mask. Summary is exploratory.",
             "anchor_note": "USGS landslide catalog point is a candidate anchor, not a verified source-scar polygon."}
    # 地理配准点对应像元(0,0)；像元中心偏移0.5格。
    col = int(np.rint((ANCHOR_LON-lon0)/dlon - .5))
    row = int(np.rint((lat0-ANCHOR_LAT)/dlat - .5))
    inside = 0 <= row < height and 0 <= col < width
    anchor = {"anchor_source": "USGS ComCat us7000tbwb", "anchor_lat": ANCHOR_LAT, "anchor_lon": ANCHOR_LON,
              "pixel_row": row, "pixel_col": col, "inside_dem": bool(inside),
              "dem_center_lat": float(lat0-(row+.5)*dlat) if inside else None,
              "dem_center_lon": float(lon0+(col+.5)*dlon) if inside else None,
              "elevation_m": float(raw[row,col]) if inside and valid[row,col] else None}
    for radius_m in [90,300,1000]:
        ry, rx = int(np.ceil(radius_m/dy)), int(np.ceil(radius_m/dx))
        r0,r1=max(0,row-ry),min(height,row+ry+1); c0,c1=max(0,col-rx),min(width,col+rx+1)
        block = dem[r0:r1,c0:c1]
        slope_block = slope_grid[r0:r1,c0:c1]
        anchor[f"elevation_median_within_{radius_m}m_bbox"] = float(np.nanmedian(block)) if np.isfinite(block).any() else None
        anchor[f"elevation_range_within_{radius_m}m_bbox_m"] = float(np.nanmax(block)-np.nanmin(block)) if np.isfinite(block).any() else None
        anchor[f"slope_median_within_{radius_m}m_bbox_deg"] = float(np.nanmedian(slope_block)) if np.isfinite(slope_block).any() else None
        anchor[f"slope_p90_within_{radius_m}m_bbox_deg"] = float(np.nanquantile(slope_block, .90)) if np.isfinite(slope_block).any() else None
        anchor[f"fraction_slope_gt30_within_{radius_m}m_bbox_pct"] = float(np.nanmean(slope_block > 30)*100) if np.isfinite(slope_block).any() else None
    port_col = int(np.rint((PORT_LON-lon0)/dlon - .5))
    port_row = int(np.rint((lat0-PORT_LAT)/dlat - .5))
    port_inside = 0 <= port_row < height and 0 <= port_col < width
    port = {"anchor_source": "TPDC interpreted disaster-core/port location",
            "anchor_lat": PORT_LAT, "anchor_lon": PORT_LON,
            "pixel_row": port_row, "pixel_col": port_col, "inside_dem": bool(port_inside),
            "dem_center_lat": float(lat0-(port_row+.5)*dlat) if port_inside else None,
            "dem_center_lon": float(lon0+(port_col+.5)*dlon) if port_inside else None,
            "elevation_m": float(raw[port_row,port_col]) if port_inside and valid[port_row,port_col] else None}
    for radius_m in [90,300,1000]:
        ry, rx = int(np.ceil(radius_m/dy)), int(np.ceil(radius_m/dx))
        r0,r1=max(0,port_row-ry),min(height,port_row+ry+1); c0,c1=max(0,port_col-rx),min(width,port_col+rx+1)
        block = dem[r0:r1,c0:c1]
        slope_block = slope_grid[r0:r1,c0:c1]
        port[f"elevation_median_within_{radius_m}m_bbox"] = float(np.nanmedian(block)) if np.isfinite(block).any() else None
        port[f"elevation_range_within_{radius_m}m_bbox_m"] = float(np.nanmax(block)-np.nanmin(block)) if np.isfinite(block).any() else None
        port[f"slope_median_within_{radius_m}m_bbox_deg"] = float(np.nanmedian(slope_block)) if np.isfinite(slope_block).any() else None
        port[f"slope_p90_within_{radius_m}m_bbox_deg"] = float(np.nanquantile(slope_block,.90)) if np.isfinite(slope_block).any() else None
        port[f"fraction_slope_gt30_within_{radius_m}m_bbox_pct"] = float(np.nanmean(slope_block>30)*100) if np.isfinite(slope_block).any() else None
    hist, edges = np.histogram(slope, bins=np.arange(0,91,5))
    hist_df = pd.DataFrame({"slope_bin_lower_deg": edges[:-1], "slope_bin_upper_deg": edges[1:],
                            "pixel_count": hist, "fraction_pct": hist/slope.size*100})
    hist_df.to_csv(OUT/"DEM坡度分布.csv", index=False, encoding="utf-8-sig")
    (OUT/"DEM坡度首轮审计.json").write_text(json.dumps({"stats":stats,"source_candidate":anchor,"port_core":port},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"stats":stats,"source_candidate":anchor,"port_core":port},ensure_ascii=False,indent=2))

if __name__ == "__main__":
    main()
