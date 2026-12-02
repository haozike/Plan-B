#!/usr/bin/env python
"""Question 1: compare source and tower-near ERA5 precipitation in matched pre-event windows.

Run: python B赛道/代码/问题一/08_source_precip_era5.py
Input JSON is archived from Open-Meteo's explicitly selected ERA5 model, not ERA5-Land.
Hourly precipitation is the sum for the PRECEDING hour; 10:00 BJT closes [09:00,10:00).
The gridded estimate is a regional sensitivity check and not slope-scale rainfall truth.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "外部数据" / "OpenMeteo_ERA5_问题一"
OUT = ROOT / "处理后数据" / "问题一" / "06_源区降水对照"
YEARS = range(2021, 2027)
LOCATIONS = ("源区附近ERA5格点", "塔站附近ERA5格点")
END_HOUR_BJT = 10
WINDOWS = (24, 72)
SEASON_OFFSETS = range(-14, 15)


def load_year(year: int) -> list[dict]:
    path = RAW / f"era5_precip_{year}.json"
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) != 2:
        raise ValueError(f"Expected two locations in {path}")
    data = []
    for label, record in zip(LOCATIONS, records):
        if record.get("timezone") != "Asia/Shanghai" or record.get("utc_offset_seconds") != 28800:
            raise ValueError(f"Unexpected timezone for {label}, {year}")
        if record.get("hourly_units", {}).get("precipitation") != "mm":
            raise ValueError(f"Unexpected precipitation unit for {label}, {year}")
        times = pd.DatetimeIndex(pd.to_datetime(record["hourly"]["time"]))
        values = np.array(record["hourly"]["precipitation"], dtype=float)
        if len(times) != len(values) or times.has_duplicates or not times.is_monotonic_increasing:
            raise ValueError(f"Bad hourly index for {label}, {year}")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Missing or negative precipitation for {label}, {year}")
        if not (times.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
            raise ValueError(f"Hourly gaps for {label}, {year}")
        data.append({"label": label, "latitude": record["latitude"],
                     "longitude": record["longitude"], "series": pd.Series(values, index=times),
                     "hour_count": len(times), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    return data


def window_sum(series: pd.Series, anchor: pd.Timestamp, hours: int) -> float:
    first = anchor - pd.Timedelta(hours=hours - 1)
    subset = series.loc[first:anchor]
    if len(subset) != hours or not (subset.index[0] == first and subset.index[-1] == anchor):
        raise ValueError(f"Incomplete {hours} h window ending {anchor}")
    return float(subset.sum())


def main() -> None:
    by_year = {year: load_year(year) for year in YEARS}
    for location_index in range(2):
        points = {(round(items[location_index]["latitude"], 5), round(items[location_index]["longitude"], 5))
                  for items in by_year.values()}
        if len(points) != 1:
            raise ValueError(f"Grid location shifted across years: {points}")
    rows = []
    for year, locations in by_year.items():
        for offset in SEASON_OFFSETS:
            anchor = pd.Timestamp(year, 8, 26, END_HOUR_BJT) + pd.Timedelta(days=offset)
            for item in locations:
                for hours in WINDOWS:
                    rows.append({"year": year, "offset_days": offset, "anchor_end_bjt": anchor.isoformat(),
                                 "location": item["label"], "grid_latitude": item["latitude"],
                                 "grid_longitude": item["longitude"], "window_h": hours,
                                 "precipitation_mm": window_sum(item["series"], anchor, hours)})
    windows = pd.DataFrame(rows)
    summary = []
    for location in LOCATIONS:
        for hours in WINDOWS:
            selection = windows[windows.location.eq(location) & windows.window_h.eq(hours)]
            event = selection[selection.year.eq(2026) & selection.offset_days.eq(0)]
            baseline = selection[selection.year.lt(2026)]
            event_value = float(event.precipitation_mm.iloc[0])
            values = baseline.precipitation_mm.to_numpy()
            central = baseline[baseline.offset_days.eq(0)].precipitation_mm.to_numpy()
            summary.append({
                "location": location, "window_h": hours, "anchor_end_bjt": event.anchor_end_bjt.iloc[0],
                "event_mm": event_value, "history_windows": len(values),
                "historical_median_mm": float(np.median(values)),
                "historical_percentile": float(((values < event_value).sum() + .5 * (values == event_value).sum()) / len(values)),
                "high_tail_fraction": float((1 + (values >= event_value).sum()) / (len(values) + 1)),
                "same_day_year_count": len(central),
                "same_day_percentile": float(((central < event_value).sum() + .5 * (central == event_value).sum()) / len(central)),
            })
    OUT.mkdir(parents=True, exist_ok=True)
    windows.to_csv(OUT / "matched_precip_windows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(OUT / "event_precip_summary.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "product": "Open-Meteo Historical Weather API; models=era5; 0.25 degree ERA5 reanalysis",
        "endpoint": "https://archive-api.open-meteo.com/v1/archive",
        "query": {"latitude": "28.289,28.86", "longitude": "85.52,85.29", "start_date": "YYYY-08-09",
                  "end_date": "YYYY-09-10", "hourly": "precipitation", "models": "era5",
                  "timezone": "Asia/Shanghai", "cell_selection": "nearest", "elevation": "nan,nan"},
        "input_years": {str(year): {item["label"]: {"grid_latitude": item["latitude"],
                                                       "grid_longitude": item["longitude"],
                                                       "hour_count": item["hour_count"], "file_sha256": item["sha256"]}
                                    for item in by_year[year]} for year in YEARS},
        "window_definition": "Precipitation at timestamp t is sum over [t-1h,t); case ends 2026-08-26 10:00 BJT; historical anchors same hour +/-14 calendar days in 2021-2025",
        "limitations": "0.25 degree regional precipitation is not source-slope truth; nearby 29-day baseline windows overlap and tail fraction is descriptive, not an independent-sample p-value; this is not the original ERA5-Land or IMERG product."
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
