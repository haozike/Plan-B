"""Compare tower and source-near ERA5-Land positive-degree-day proxies.

Run: python B赛道/代码/问题二/33_q2_pdd_cross_source.py
Air-temperature proxies only; no melt flux or ice-surface temperature inference.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "处理后数据" / "问题二"


def window(series: pd.Series, end: pd.Timestamp, hours: int) -> np.ndarray:
    labels = pd.date_range(end - pd.Timedelta(hours=hours - 1), end, freq="h")
    values = series.reindex(labels)
    if len(values) != hours or values.isna().any():
        raise ValueError(f"Incomplete {hours}h window ending {end}")
    return values.to_numpy(dtype=float)


def main() -> None:
    tower = pd.read_csv(ROOT / "处理后数据" / "问题一" / "prepared_hourly.csv",
                        usecols=["Timestamp", "MET__Ta_2m(degree C)", "MET__QC_Ta_2m"],
                        parse_dates=["Timestamp"])
    tower_temp = pd.to_numeric(tower["MET__Ta_2m(degree C)"], errors="coerce")
    tower_temp = tower_temp.where(tower["MET__QC_Ta_2m"].eq(0))
    station = pd.Series(tower_temp.to_numpy(), index=tower["Timestamp"]).sort_index()

    source_file = ROOT / "外部数据" / "OpenMeteo_ERA5Land_问题一" / "era5land_t2m_2026.json"
    candidates = json.loads(source_file.read_text(encoding="utf-8"))
    source = next(x for x in candidates if abs(x["latitude"] - 28.3) < .01 and
                  abs(x["longitude"] - 85.5) < .01)
    assert source["elevation"] == 4167.0
    era = pd.Series(source["hourly"]["temperature_2m"],
                    index=pd.to_datetime(source["hourly"]["time"]), dtype=float).sort_index()

    rows = []
    for name, series, altitude, endpoint in (
        ("吉隆塔站QC0", station, 4140., pd.Timestamp("2026-08-26 09:00")),
        ("近源ERA5-Land", era, 4167., pd.Timestamp("2026-08-26 10:00")),
    ):
        for hours in (72, 168, 504):
            air = window(series, endpoint, hours)
            for lapse in (5.5, 6.5, 7.5):
                at_5000 = air - lapse * (5000 - altitude) / 1000
                rows.append({"数据源": name, "参考高程_m": altitude,
                             "窗口小时": hours, "末时刻_北京时间": endpoint.isoformat(sep=" "),
                             "递减率_C每km": lapse,
                             "5000m正积温_C天": round(float(np.maximum(at_5000, 0).sum() / 24), 3),
                             "5000m正温小时": int(np.sum(at_5000 > 0)),
                             "有效小时": len(air)})
    table = OUT / "论文表_问题二近源正积温交叉检查.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {"hypothesis": "Station-derived and source-near air-temperature PDD should be compared under identical target height and lapse assumptions",
               "case": "2026-08-26", "target_height_m": 5000,
               "station_timestamp": "hour-start label; last complete 09:00–10:00 interval",
               "era5land_timestamp": "instantaneous value through 10:00",
               "source_grid_lon_lat": [source["longitude"], source["latitude"]],
               "source_grid_elevation_m": source["elevation"],
               "rows": rows,
               "scope": "Positive-degree-day proxy from 2m air temperatures, not measured ice-surface melting or pore pressure"}
    (OUT / "问题二近源正积温交叉检查.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        if row["递减率_C每km"] == 6.5:
            print(row)


if __name__ == "__main__":
    main()
