"""Align existing Q1 thermal results to the Q2 10:00 BJT case cutoff.

No melt volume or triggering probability is inferred from 2m air temperature.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import h5py
from pyogrio import raw
from shapely import wkb

Q1 = ROOT / "处理后数据" / "问题一"
OUT = ROOT / "处理后数据" / "问题二"
RAW = ROOT / "外部数据" / "OpenMeteo_空间敏感性_问题一"
TPCSM = next((ROOT / "外部数据" / "问题2" / "TPCSM").rglob("t2_20260822-0826.nc"))
GDB = ROOT / "外部数据" / "UNOSAT_FL20260826NPL" / "FL20260826NPL.gdb"
CUTOFF = datetime(2026, 8, 26, 10)
HIGH_CELLS = (2, 5, 8)


def source_centroid():
    _, _, geoms, _ = raw.read(GDB, layer="UNOSAT_Landsat9_20260826_DetachmentZone", force_2d=True)
    return wkb.loads(geoms[0]).centroid


def tpcsm_source():
    center = source_centroid()
    with h5py.File(TPCSM, "r") as ds:
        lon, lat = np.asarray(ds["XLONG"][:]), np.asarray(ds["XLAT"][:])
        metric = np.hypot((lon - center.x) * np.cos(np.deg2rad(center.y)), lat - center.y)
        row, col = np.unravel_index(np.argmin(metric), metric.shape)
        xt = ds["XTIME"]
        units = xt.attrs["units"]
        units = units.decode() if isinstance(units, bytes) else str(units)
        base = datetime.strptime(units.removeprefix("minutes since "), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        times = [(base + timedelta(minutes=float(x))).astimezone(timezone(timedelta(hours=8))).replace(tzinfo=None) for x in xt[:]]
        vals = np.asarray(ds["T2"][:, row, col], dtype=float) - 273.15
    series = pd.Series(vals, index=pd.DatetimeIndex(times))
    if series.index.has_duplicates:
        raise ValueError("TPCSM duplicate times")
    out = {"grid_lon_lat": [float(lon[row, col]), float(lat[row, col])],
           "distance_to_source_centroid_km": float(metric[row, col] * 111),
           "temperature_at_10_c": float(series.loc[CUTOFF])}
    for hours in (24, 72):
        expected = pd.date_range(CUTOFF - timedelta(hours=hours-1), CUTOFF, freq="h")
        data = series.reindex(expected)
        out[f"mean_{hours}h_c"] = float(data.mean()) if data.notna().all() else None
        out[f"above_zero_{hours}h_hours"] = int((data > 0).sum()) if data.notna().all() else None
    return out


def high_altitude_proxy():
    rows = []
    for index in HIGH_CELLS:
        reference = []
        case = None
        metadata = None
        for year in range(2021, 2027):
            path = RAW / f"era5land_t2m_01deg_{year}.json"
            item = json.loads(path.read_text(encoding="utf-8"))[index]
            if metadata is None:
                metadata = {"grid_lon_lat": [item["longitude"], item["latitude"]],
                            "model_elevation_m": item["elevation"]}
            elif item["elevation"] != metadata["model_elevation_m"]:
                raise ValueError("High-cell model elevation changed")
            data = pd.Series(item["hourly"]["temperature_2m"],
                             index=pd.to_datetime(item["hourly"]["time"]), dtype=float)
            offsets = (0,) if year == 2026 else range(-14, 15)
            for offset in offsets:
                anchor = datetime(year, 8, 26, 10) + timedelta(days=offset)
                expected = pd.date_range(anchor - timedelta(hours=167), anchor, freq="h")
                vals = data.reindex(expected)
                if vals.isna().any():
                    raise ValueError(f"Incomplete high-cell 168h window {year} {index}")
                count = int((vals > 0).sum())
                if year == 2026:
                    case = count
                else:
                    reference.append(count)
        ref = np.asarray(reference)
        rows.append({"cell": index, **metadata, "case_above_zero_hours_168h": case,
                     "history_n": int(ref.size), "history_median_hours": float(np.median(ref)),
                     "history_midrank_percentile": float(100 * ((ref < case).sum() + .5 * (ref == case).sum()) / ref.size),
                     "history_equal_case_count": int((ref == case).sum())})
    return rows


def main():
    t = pd.read_csv(Q1 / "07_源区热力背景" / "event_temperature_summary.csv")
    q1_temp = t[(t["location"] == "源区附近ERA5Land格点") & (t["anchor_hour_bjt"] == 10)]
    if set(q1_temp["window_h"]) != {72, 168}:
        raise ValueError("Missing Q1 source-temperature 10:00 rows")
    r = pd.read_csv(Q1 / "09_源区短波辐射核查" / "shortwave_results.csv")
    q1_rad = r[r["support"].isin(["cell_4", "九格均值", "station_Rsd", "station_Rn"])]
    if len(q1_rad) != 4:
        raise ValueError("Missing Q1 24h radiation results")
    anomaly = pd.read_csv(Q1 / "02_案例异常" / "case_anomaly_ranking.csv")
    station_temp = anomaly[anomaly["feature"] == "air_temperature_72h"]
    if len(station_temp) != 1:
        raise ValueError("Missing station 72h temperature")
    data = {
        "analysis_cutoff_bjt": CUTOFF.isoformat(sep=" "),
        "station_2m_temperature_72h": station_temp[["case_value", "historical_percentile", "reference_valid_windows"]].iloc[0].to_dict(),
        "era5land_source_2m_temperature": q1_temp[["window_h", "event_temperature_c", "historical_median_c", "historical_percentile", "history_windows", "grid_elevation_m"]].to_dict(orient="records"),
        "shortwave_24h": q1_rad[["support", "case_Wh_m2", "historical_median_Wh_m2", "seasonal_percentile", "historical_n"]].to_dict(orient="records"),
        "tpcsm_source_2m_temperature": tpcsm_source(),
        "high_altitude_era5land_above_zero_proxy_168h": high_altitude_proxy(),
        "timing": "Station 72h ends at 09:00 hour label (09:00-10:00 interval); ERA5-Land temperature instantaneous samples through 10:00; ERA5 shortwave preceding-hour energy through 10:00; TPCSM instantaneous samples through 10:00.",
        "limitations": "All temperature fields are 2m air/model values, not measured ice/rock surface or liquid-water flux. High-altitude ERA5-Land grid elevations are model metadata and must not be used to estimate source melt volume. Q1 historical windows are overlapping same-season ±14d and not event labels. TPCSM file is postprocessed after the case.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "事件前水热证据对齐.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(data, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
