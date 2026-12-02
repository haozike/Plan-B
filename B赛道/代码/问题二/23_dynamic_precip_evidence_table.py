"""Align pre-event rainfall evidence without conflating model and observation.

Cutoff 2026-08-26 10:00 BJT for hourly sources. GFS last prior valid time is
08:00 BJT and is shown separately; it cannot fill the 08:00-10:00 gap.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "处理后数据" / "问题二"
CUTOFF = datetime(2026, 8, 26, 10)
WINDOWS = (1, 3, 6, 12, 24)


def hourly_windows(df, time_col, value_col, label_semantics="start"):
    df = df.copy()
    df["time"] = pd.to_datetime(df[time_col])
    df = df.set_index("time").sort_index()
    if df.index.has_duplicates:
        raise ValueError("Duplicate hourly labels")
    sums = {}
    counts = {}
    for hours in WINDOWS:
        first_label = CUTOFF - timedelta(hours=hours)
        if label_semantics == "end":
            first_label += timedelta(hours=1)
        elif label_semantics != "start":
            raise ValueError(label_semantics)
        expected = pd.date_range(first_label, periods=hours, freq="h")
        vals = pd.to_numeric(df[value_col].reindex(expected), errors="coerce")
        counts[hours] = int(vals.notna().sum())
        sums[hours] = float(vals.sum()) if vals.notna().all() else None
    return sums, counts


def record(name, role, spatial, endpoint, sums, counts, note, source_file):
    row = {"data_source": name, "role": role, "spatial_support": spatial,
           "window_end_bjt": endpoint, "source_file": source_file,
           "interpretation": note}
    for h in WINDOWS:
        row[f"prior_{h}h_mm"] = sums.get(h)
        row[f"valid_hours_{h}h"] = counts.get(h)
    return row


def main():
    rows = []
    station_file = OUT / "站点小时候选特征.csv"
    station = pd.read_csv(station_file)
    station = station[station["time_start_bjt"].str.startswith("2026-")]
    station.loc[~station["precip_observed_unqc"].astype(bool), "precip_mm_unqc"] = float("nan")
    station_sums, station_counts = hourly_windows(station, "time_start_bjt", "precip_mm_unqc")
    rows.append(record("吉隆县城塔站", "原位观测；降水无配套QC", "县城，距宽源区约65公里",
                       CUTOFF.isoformat(sep=" "), station_sums, station_counts,
                       "整小时标签为起点；24个观测小时完整；不能代表源坡局地降水",
                       str(station_file.relative_to(ROOT))))

    era_file = OUT / "再分析格点小时数据.csv"
    era = pd.read_csv(era_file)
    era = era[(era["product"] == "ERA5_precip_2grid") &
              (era["grid_id"] == "28.250000_85.500000") &
              (era["time_start_bjt"].str.startswith("2026-")) &
              (era["variable"] == "precipitation")]
    era_sums, era_counts = hourly_windows(era, "time_start_bjt", "value", label_semantics="end")
    rows.append(record("ERA5近源格点", "再分析；事后可得", "85.50°E，28.25°N；粗格点",
                       CUTOFF.isoformat(sep=" "), era_sums, era_counts,
                       "Open-Meteo降水为此前1小时累计；CSV列名time_start_bjt对本变量不准确，10:00标签对应09:00–10:00；不是事件时业务预报",
                       str(era_file.relative_to(ROOT))))

    tpcsm_file = OUT / "TPCSM事件前降水窗口.json"
    tpcsm = json.loads(tpcsm_file.read_text(encoding="utf-8"))
    for key, name in (("UNOSAT_source_centroid", "TPCSM近源格点"),
                      ("TPDC_port_point", "TPCSM近口岸格点"),
                      ("Gyirong_tower", "TPCSM近塔站格点")):
        data = tpcsm["places"][key]
        sums = {h: data[f"prior_{h}h_total_mm"] for h in WINDOWS}
        counts = {h: h if sums[h] is not None else 0 for h in WINDOWS}
        xy = data["nearest_grid_lon_lat"]
        spatial = f"{xy[0]:.3f}°E，{xy[1]:.3f}°N；距目标约{data['distance_approx_km']:.2f}公里；约5.56公里网格"
        rows.append(record(name, "模式逐时差分；灾后制作文件", spatial,
                           CUTOFF.isoformat(sep=" "), sums, counts,
                           "RAINNC经CDO差分为逐时增量；截至整点的小时值；不能称现场雨量或事件时已可用预报",
                           str(tpcsm_file.relative_to(ROOT))))

    gfs_file = OUT / "GFS候选源区全网格时间线.json"
    gfs = json.loads(gfs_file.read_text(encoding="utf-8"))
    series = gfs["datasets"]["precip"]["series"]
    f24 = next(x for x in series if x["forecast_hour"] == 24)
    if f24["valid_time_bjt"] != "2026-08-26 08:00:00":
        raise ValueError("Unexpected latest pre-cutoff GFS valid time")
    gfs_sums = {6: float(f24["total_precipitation_6h"]),
                24: float(f24["total_precipitation_since_initialization"])}
    rows.append(record("GFS近源格点", "2026-08-25 08:00 BJT 起报的业务预报",
                       "85.50°E，28.25°N；粗格点", f24["valid_time_bjt"],
                       gfs_sums, {6: 6, 24: 24},
                       "仅有6小时时次；08:00为最后灾前有效时刻，08:00–10:00无GFS新时次；24h为起报以来累计值，不能与10:00截止窗口直接等同",
                       str(gfs_file.relative_to(ROOT))))

    table = OUT / "事件前多源降水统一窗口.csv"
    with table.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    manifest = {"hypothesis": "Spatially distinct sources jointly constrain whether broad-scale pre-event rain was strong",
                "cutoff_bjt_hourly": CUTOFF.isoformat(sep=" "),
                "window_definition": "Station labels are interval starts in [cutoff-D,cutoff); Open-Meteo ERA5 precipitation and TPCSM hourly increments are interval ends in (cutoff-D,cutoff]. GFS uses separate 08:00 valid time.",
                "comparison_limit": "Sources have different grid scales, locations and production times; cross-product agreement cannot exclude source-slope local rainfall or estimate event recall/false-alarm rate.",
                "rows": rows}
    (OUT / "事件前多源降水统一窗口.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
