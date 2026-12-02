#!/usr/bin/env python
"""Question 1: matched-year source and tower-near ERA5-Land air-temperature audit.

Run: python B赛道/代码/问题一/09_source_temperature_era5land.py
Air temperature is an instantaneous 2 m grid-cell value; this is environmental context,
not a measurement of ice melt, fracture temperature, or slope failure probability.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "外部数据" / "OpenMeteo_ERA5Land_问题一"
OUT = ROOT / "处理后数据" / "问题一" / "07_源区热力背景"
YEARS = range(2021, 2027)
LOCATIONS = ("源区附近ERA5Land格点", "塔站附近ERA5Land格点")
WINDOWS = (72, 168)
ANCHOR_HOURS_BJT = (9, 10)
SEASON_OFFSETS = range(-14, 15)


def load_year(year: int) -> list[dict]:
    path = RAW / f"era5land_t2m_{year}.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != 2:
        raise ValueError(f"Expected two locations in {path}")
    data = []
    for label, record in zip(LOCATIONS, records):
        if record.get("timezone") != "Asia/Shanghai" or record.get("utc_offset_seconds") != 28800:
            raise ValueError(f"Unexpected timezone for {label}, {year}")
        if record.get("hourly_units", {}).get("temperature_2m") != "°C":
            raise ValueError(f"Unexpected temperature unit for {label}, {year}")
        times = pd.DatetimeIndex(pd.to_datetime(record["hourly"]["time"]))
        values = np.array(record["hourly"]["temperature_2m"], dtype=float)
        if len(times) != len(values) or times.has_duplicates or not times.is_monotonic_increasing:
            raise ValueError(f"Bad hourly index for {label}, {year}")
        if not np.isfinite(values).all():
            raise ValueError(f"Missing temperature for {label}, {year}")
        if not (times.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
            raise ValueError(f"Hourly gaps for {label}, {year}")
        data.append({"label": label, "latitude": record["latitude"],
                     "longitude": record["longitude"], "grid_elevation_m": record["elevation"],
                     "series": pd.Series(values, index=times),
                     "hour_count": len(times), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return data


def window_mean(series: pd.Series, anchor: pd.Timestamp, hours: int) -> float:
    first = anchor - pd.Timedelta(hours=hours - 1)
    subset = series.loc[first:anchor]
    if len(subset) != hours or not (subset.index[0] == first and subset.index[-1] == anchor):
        raise ValueError(f"Incomplete {hours} h window ending {anchor}")
    return float(subset.mean())


def main() -> None:
    by_year = {year: load_year(year) for year in YEARS}
    for location_index in range(2):
        points = {(round(items[location_index]["latitude"], 5), round(items[location_index]["longitude"], 5),
                   round(items[location_index]["grid_elevation_m"], 1))
                  for items in by_year.values()}
        if len(points) != 1:
            raise ValueError(f"Grid location shifted across years: {points}")
    rows = []
    for year, locations in by_year.items():
        for hour in ANCHOR_HOURS_BJT:
            for offset in SEASON_OFFSETS:
                anchor = pd.Timestamp(year, 8, 26, hour) + pd.Timedelta(days=offset)
                for item in locations:
                    for hours in WINDOWS:
                        rows.append({"year": year, "offset_days": offset, "anchor_bjt": anchor.isoformat(),
                                     "anchor_hour_bjt": hour, "location": item["label"],
                                     "grid_latitude": item["latitude"], "grid_longitude": item["longitude"],
                                     "grid_elevation_m": item["grid_elevation_m"],
                                     "window_h": hours,
                                     "temperature_c": window_mean(item["series"], anchor, hours)})
    windows = pd.DataFrame(rows)
    summary = []
    for location in LOCATIONS:
        for hours in WINDOWS:
            for hour in ANCHOR_HOURS_BJT:
                selection = windows[windows.location.eq(location) & windows.window_h.eq(hours)
                                    & windows.anchor_hour_bjt.eq(hour)]
                event = selection[selection.year.eq(2026) & selection.offset_days.eq(0)]
                baseline = selection[selection.year.lt(2026)]
                event_value = float(event.temperature_c.iloc[0])
                values = baseline.temperature_c.to_numpy()
                central = baseline[baseline.offset_days.eq(0)].temperature_c.to_numpy()
                summary.append({
                    "location": location, "window_h": hours, "anchor_hour_bjt": hour,
                    "grid_elevation_m": float(event.grid_elevation_m.iloc[0]),
                    "event_temperature_c": event_value, "history_windows": len(values),
                    "historical_median_c": float(np.median(values)),
                    "historical_percentile": float(((values < event_value).sum() + .5 * (values == event_value).sum()) / len(values)),
                    "high_tail_fraction": float((1 + (values >= event_value).sum()) / (len(values) + 1)),
                    "same_day_year_count": len(central),
                    "same_day_percentile": float(((central < event_value).sum() + .5 * (central == event_value).sum()) / len(central)),
                })
    OUT.mkdir(parents=True, exist_ok=True)
    windows.to_csv(OUT / "matched_temperature_windows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(OUT / "event_temperature_summary.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "product": "Open-Meteo Historical Weather API; models=era5_land; 0.1 degree ERA5-Land 2 m temperature",
        "endpoint": "https://archive-api.open-meteo.com/v1/archive",
        "query": {"latitude": "28.289,28.86", "longitude": "85.52,85.29", "start_date": "YYYY-08-05",
                  "end_date": "YYYY-09-10", "hourly": "temperature_2m", "models": "era5_land",
                  "timezone": "Asia/Shanghai", "cell_selection": "nearest", "elevation": "nan,nan"},
        "input_years": {str(year): {item["label"]: {"grid_latitude": item["latitude"],
                                                       "grid_longitude": item["longitude"],
                                                       "grid_elevation_m": item["grid_elevation_m"],
                                                       "hour_count": item["hour_count"], "file_sha256": item["sha256"]}
                                    for item in by_year[year]} for year in YEARS},
        "window_definition": "Instantaneous hourly temperatures, 72h or 168h ending at 09:00 BJT main anchor; 10:00 BJT sensitivity; historical anchors same hour +/-14 calendar days in 2021-2025",
        "limitations": "0.1 degree air temperature is not slope, ice, bed, meltwater, or fracture temperature; neighbouring matched windows overlap; percentile is descriptive, not an independent-sample p-value; model values may be revised."
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
