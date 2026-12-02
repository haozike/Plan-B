#!/usr/bin/env python
"""Question 1: station and 3x3 ERA5 downward shortwave, 24 h matched history.

Run: python B赛道/代码/问题一/14_source_shortwave_audit.py
Hypothesis: the station radiation anomaly also appears in source-near
downward shortwave. Each support is ranked against its own fixed history.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "外部数据" / "OpenMeteo_辐射_问题一"
INPUT = ROOT / "处理后数据" / "问题一" / "prepared_hourly.csv"
OUT = ROOT / "处理后数据" / "问题一" / "09_源区短波辐射核查"
COORDS = [(lat, lon) for lat in (28.0, 28.25, 28.5) for lon in (85.25, 85.5, 85.75)]
CASE_YEAR = 2026
HOURS = 24


def get_era5() -> tuple[dict[int, pd.DataFrame], dict[str, str], list[dict]]:
    years, hashes, metadata = {}, {}, []
    for year in range(2021, 2027):
        path = RAW / f"era5_shortwave_025deg_{year}.json"
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        records = json.loads(raw)
        if not isinstance(records, list) or len(records) != 9:
            raise ValueError(f"Expected 9 ERA5 cells: {path}")
        columns, times0, current_meta = {}, None, []
        for i, (record, expected) in enumerate(zip(records, COORDS)):
            loc = (float(record["latitude"]), float(record["longitude"]))
            if any(abs(a-b) > 0.001 for a, b in zip(loc, expected)):
                raise ValueError(f"Unexpected grid cell {i}: {loc}")
            if record.get("timezone") != "Asia/Shanghai" or record.get("utc_offset_seconds") != 28800:
                raise ValueError(f"Unexpected timezone: {path}")
            if record["hourly_units"].get("shortwave_radiation") != "W/m²":
                raise ValueError(f"Unexpected unit: {path}")
            times = pd.DatetimeIndex(pd.to_datetime(record["hourly"]["time"]))
            values = np.asarray(record["hourly"]["shortwave_radiation"], dtype=float)
            if len(times) != len(values) or times.has_duplicates or not times.is_monotonic_increasing:
                raise ValueError(f"Bad hourly index: {path}, cell {i}")
            if not (times.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
                raise ValueError(f"Hourly gaps: {path}, cell {i}")
            if times0 is None:
                times0 = times
            elif not times.equals(times0):
                raise ValueError(f"Inconsistent cell times: {path}")
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"Missing or negative shortwave: {path}, cell {i}")
            columns[f"cell_{i}"] = values
            current_meta.append({"support": f"cell_{i}", "latitude": loc[0], "longitude": loc[1],
                                 "grid_elevation_m": float(record["elevation"])})
        if not metadata:
            metadata = current_meta
        elif metadata != current_meta:
            raise ValueError("Grid metadata changed across years")
        years[year] = pd.DataFrame(columns, index=times0)
    return years, hashes, metadata


def get_station() -> tuple[pd.DataFrame, str]:
    names = ["Timestamp", "RADM__Rsd(W/m2)", "RADM__QC_Rsd", "RADM__Rsu(W/m2)",
             "RADM__QC_rsu", "RADM__Rld(W/m2)", "RADM__QC_rld", "RADM__Rlu(W/m2)", "RADM__QC_rlu"]
    frame = pd.read_csv(INPUT, usecols=names, low_memory=False)
    if set(names) != set(frame.columns):
        raise ValueError("Missing station radiation columns")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="raise")
    if frame["Timestamp"].duplicated().any():
        raise ValueError("Duplicate station timestamps")
    frame = frame.set_index("Timestamp").sort_index()
    pairs = [("RADM__Rsd(W/m2)", "RADM__QC_Rsd"), ("RADM__Rsu(W/m2)", "RADM__QC_rsu"),
             ("RADM__Rld(W/m2)", "RADM__QC_rld"), ("RADM__Rlu(W/m2)", "RADM__QC_rlu")]
    for value, qc in pairs:
        frame[value] = frame[value].where(frame[qc].eq(0))
    frame["station_Rsd"] = frame[pairs[0][0]]
    frame["station_Rn"] = frame[pairs[0][0]] - frame[pairs[1][0]] + frame[pairs[2][0]] - frame[pairs[3][0]]
    return frame[["station_Rsd", "station_Rn"]], hashlib.sha256(INPUT.read_bytes()).hexdigest()


def integral(series: pd.Series, anchor: pd.Timestamp) -> tuple[float, int]:
    expected = pd.date_range(anchor - pd.Timedelta(hours=HOURS-1), anchor, freq="h")
    samples = series.reindex(expected)
    n = int(samples.notna().sum())
    return (float(samples.sum()) if n == HOURS else np.nan, n)


def main() -> None:
    grids, hashes, metadata = get_era5()
    station, station_hash = get_station()
    rows = []
    for year in range(2021, 2027):
        frame = grids[year]
        for offset in range(-14, 15):
# API辐射时间标记指前一小时末，站点标记指该小时初。
            grid_anchor = pd.Timestamp(year, 8, 26, 10) + pd.Timedelta(days=offset)
            station_anchor = grid_anchor - pd.Timedelta(hours=1)
            for support in frame.columns:
                value, valid = integral(frame[support], grid_anchor)
                rows.append({"year": year, "offset_days": offset, "support": support,
                             "end_bjt": grid_anchor.isoformat(), "value_Wh_m2": value, "valid_hours": valid})
            mean_value, mean_n = integral(frame.mean(axis=1), grid_anchor)
            rows.append({"year": year, "offset_days": offset, "support": "九格均值",
                         "end_bjt": grid_anchor.isoformat(), "value_Wh_m2": mean_value, "valid_hours": mean_n})
            for support in station.columns:
                value, valid = integral(station[support], station_anchor)
                rows.append({"year": year, "offset_days": offset, "support": support,
                             "end_bjt": grid_anchor.isoformat(), "value_Wh_m2": value, "valid_hours": valid})
    windows = pd.DataFrame(rows)
    result = []
    for support, one in windows.groupby("support", sort=False):
        case = one[(one.year == CASE_YEAR) & (one.offset_days == 0)]
        historical = one[one.year < CASE_YEAR].dropna(subset=["value_Wh_m2"])
        if len(case) != 1 or not np.isfinite(case.value_Wh_m2.iloc[0]) or len(historical) < 100:
            raise ValueError(f"Incomplete case/history for {support}")
        value = float(case.value_Wh_m2.iloc[0])
        prior = historical.value_Wh_m2.to_numpy()
        same_day = historical[historical.offset_days.eq(0)].value_Wh_m2.to_numpy()
        location = next((m for m in metadata if m["support"] == support), {})
        result.append({"support": support, **{k: location.get(k) for k in ("latitude", "longitude", "grid_elevation_m")},
                       "case_Wh_m2": value, "valid_hours": int(case.valid_hours.iloc[0]),
                       "historical_n": len(prior), "historical_median_Wh_m2": float(np.median(prior)),
                       "seasonal_percentile": float(((prior < value).sum() + .5*(prior == value).sum()) / len(prior)),
                       "same_day_percentile": float(((same_day < value).sum() + .5*(same_day == value).sum()) / len(same_day))})
    results = pd.DataFrame(result)
# 交叉核对前次站点审计中的净辐射结果。
    old = pd.read_csv(ROOT / "处理后数据" / "问题一" / "02_案例异常" / "case_anomaly_ranking.csv")
    previous = old[old.feature.eq("net_radiation_24h")].iloc[0]
    now = results[results.support.eq("station_Rn")].iloc[0]
    if abs(float(previous.case_value) - float(now.case_Wh_m2)) > 1e-6 or abs(float(previous.historical_percentile) - float(now.seasonal_percentile)) > 1e-9:
        raise ValueError("Station net-radiation result changed unexpectedly")
    OUT.mkdir(parents=True, exist_ok=True)
    windows.to_csv(OUT / "matched_shortwave_windows.csv", index=False, encoding="utf-8-sig")
    results.to_csv(OUT / "shortwave_results.csv", index=False, encoding="utf-8-sig")
    manifest = {"hypothesis": "Station radiation anomaly appears in source-near downward shortwave",
                "input": "Open-Meteo explicit ERA5 hourly shortwave_radiation at fixed 3x3 cells; paired-QC=0 station Rsd and four-component Rn",
                "raw_sha256": hashes, "prepared_station_sha256": station_hash,
                "historical_reference": "2021-2025 Aug 26 +/-14 days, same local clock hour; 145 overlapping windows per support",
                "integration": "24 one-hour means in W/m2 summed as Wh/m2; ERA5 preceding-hour END timestamp 10:00 BJT; station hour START timestamp 09:00 BJT",
                "missingness": "All 24 hourly observations required; no interpolation; at least 100 historical windows required",
                "crosscheck": "Station Rn case value and percentile agree with 02_case_anomaly.py",
                "limits": "ERA5 0.25 degree horizontal downwelling shortwave is not slope or ice-surface net energy balance; supports and overlapping windows are dependent; descriptive percentiles only"}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
