#!/usr/bin/env python
"""Question 1: fixed 3x3 grid sensitivity for antecedent precipitation and temperature.

Run: python B赛道/代码/问题一/11_spatial_support_audit.py
Each grid cell and the fixed nine-cell mean are compared with their OWN matched history.
This audit tests regional representativeness; it does not infer a rupture trigger.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "外部数据" / "OpenMeteo_空间敏感性_问题一"
OUT = ROOT / "处理后数据" / "问题一" / "08_气象空间稳健性"
YEARS = range(2021, 2027)
OFFSETS = range(-14, 15)
PRODUCTS = (
    {"name": "ERA5降水", "slug": "era5_precip_025deg", "variable": "precipitation",
     "unit": "mm", "operation": "sum", "anchor_hour": 10, "windows": (24, 72),
     "expected_coords": [(lat, lon) for lat in (28.0, 28.25, 28.5) for lon in (85.25, 85.5, 85.75)]},
    {"name": "ERA5-Land气温", "slug": "era5land_t2m_01deg", "variable": "temperature_2m",
     "unit": "°C", "operation": "mean", "anchor_hour": 9, "windows": (72, 168),
     "expected_coords": [(lat, lon) for lat in (28.2, 28.3, 28.4) for lon in (85.4, 85.5, 85.6)]},
)


def load_year(spec: dict, year: int) -> tuple[pd.DataFrame, list[dict], str]:
    path = RAW / f"{spec['slug']}_{year}.json"
    raw = path.read_bytes()
    records = json.loads(raw)
    if not isinstance(records, list) or len(records) != 9:
        raise ValueError(f"Expected nine cells in {path}")
    columns, metadata = {}, []
    reference_index = None
    for index, (record, expected) in enumerate(zip(records, spec["expected_coords"])):
        lat, lon = float(record["latitude"]), float(record["longitude"])
        if abs(lat - expected[0]) > 0.001 or abs(lon - expected[1]) > 0.001:
            raise ValueError(f"Unexpected cell {index}: {lat}, {lon}, expected {expected}")
        if record.get("timezone") != "Asia/Shanghai" or record.get("utc_offset_seconds") != 28800:
            raise ValueError(f"Bad time zone in {path}")
        if record.get("hourly_units", {}).get(spec["variable"]) != spec["unit"]:
            raise ValueError(f"Bad unit for {spec['variable']} in {path}")
        times = pd.DatetimeIndex(pd.to_datetime(record["hourly"]["time"]))
        values = np.array(record["hourly"][spec["variable"]], dtype=float)
        if len(times) != len(values) or times.has_duplicates or not times.is_monotonic_increasing:
            raise ValueError(f"Bad hourly index for cell {index} in {path}")
        if reference_index is None:
            reference_index = times
            if not (times.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
                raise ValueError(f"Hourly gaps in {path}")
        elif not reference_index.equals(times):
            raise ValueError(f"Cell times differ in {path}")
        if not np.isfinite(values).all() or (spec["operation"] == "sum" and (values < 0).any()):
            raise ValueError(f"Missing or invalid values in {path}")
        columns[f"cell_{index}"] = values
        metadata.append({"index": index, "latitude": lat, "longitude": lon,
                         "grid_elevation_m": float(record["elevation"])})
    return pd.DataFrame(columns, index=reference_index), metadata, hashlib.sha256(raw).hexdigest()


def compute_window(frame: pd.DataFrame, anchor: pd.Timestamp, hours: int, operation: str) -> np.ndarray:
    first = anchor - pd.Timedelta(hours=hours - 1)
    subset = frame.loc[first:anchor]
    if len(subset) != hours or subset.index[0] != first or subset.index[-1] != anchor:
        raise ValueError(f"Incomplete {hours} h window ending {anchor}")
    result = subset.sum(axis=0) if operation == "sum" else subset.mean(axis=0)
    return result.to_numpy(dtype=float)


def main() -> None:
    matched_rows, result_rows, file_hashes, cell_metadata = [], [], {}, {}
    for spec in PRODUCTS:
        frames = {}
        for year in YEARS:
            frame, metadata, file_hash = load_year(spec, year)
            frames[year] = frame
            file_hashes[f"{spec['slug']}_{year}"] = file_hash
            if spec["name"] not in cell_metadata:
                cell_metadata[spec["name"]] = metadata
            elif metadata != cell_metadata[spec["name"]]:
                raise ValueError(f"Grid metadata changed across years: {spec['name']}")
        for year, frame in frames.items():
            for offset in OFFSETS:
                anchor = pd.Timestamp(year, 8, 26, spec["anchor_hour"]) + pd.Timedelta(days=offset)
                for hours in spec["windows"]:
                    values = compute_window(frame, anchor, hours, spec["operation"])
                    for index, value in enumerate(values):
                        matched_rows.append({"product": spec["name"], "year": year, "offset_days": offset,
                                             "anchor_bjt": anchor.isoformat(), "window_h": hours,
                                             "support": f"cell_{index}", "value": float(value)})
                    matched_rows.append({"product": spec["name"], "year": year, "offset_days": offset,
                                         "anchor_bjt": anchor.isoformat(), "window_h": hours,
                                         "support": "九格均值", "value": float(values.mean())})
    matched = pd.DataFrame(matched_rows)
    for (product, hours, support), one in matched.groupby(["product", "window_h", "support"], sort=False):
        event = one[one.year.eq(2026) & one.offset_days.eq(0)]
        baseline = one[one.year.lt(2026)]
        if len(event) != 1 or len(baseline) != 145:
            raise ValueError(f"Unexpected sample count for {product}, {hours}, {support}")
        event_value = float(event.value.iloc[0])
        values = baseline.value.to_numpy()
        annual = baseline[baseline.offset_days.eq(0)].value.to_numpy()
        metadata = None if support == "九格均值" else cell_metadata[product][int(support.split("_")[1])]
        result_rows.append({"product": product, "window_h": hours, "support": support,
                            "latitude": metadata["latitude"] if metadata else None,
                            "longitude": metadata["longitude"] if metadata else None,
                            "grid_elevation_m": metadata["grid_elevation_m"] if metadata else None,
                            "event_value": event_value, "historical_median": float(np.median(values)),
                            "seasonal_percentile": float(((values < event_value).sum() + .5 * (values == event_value).sum()) / len(values)),
                            "same_day_percentile": float(((annual < event_value).sum() + .5 * (annual == event_value).sum()) / len(annual))})
    OUT.mkdir(parents=True, exist_ok=True)
    matched.to_csv(OUT / "matched_spatial_windows.csv", index=False, encoding="utf-8-sig")
    results = pd.DataFrame(result_rows).sort_values(["product", "window_h", "support"])
    results.to_csv(OUT / "spatial_support_results.csv", index=False, encoding="utf-8-sig")
    manifest = {"hypothesis": "Are source-nearest precipitation and temperature anomaly ranks stable across a fixed 3x3 neighbourhood?",
                "input": "Open-Meteo explicit ERA5 precipitation and ERA5-Land 2m temperature, 2021-2026 archived JSON",
                "download_manifest": str(RAW / "download_manifest.json"), "sha256": file_hashes,
                "supports": "Nine fixed grid cells plus arithmetic mean of nine cell metrics at EACH historical anchor; each support ranked against its own 145-window 2021-2025 baseline",
                "time": "Precipitation ends 10:00 BJT (preceding-hour sums); temperature uses instantaneous samples through 09:00 BJT; +/-14 calendar days in each historical year",
                "limits": "Neighbouring cells and overlapping historical windows are dependent; 3x3 mean is a regional sensitivity support, not a source-slope average or independent replication; percentiles are descriptive, not p-values."}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
