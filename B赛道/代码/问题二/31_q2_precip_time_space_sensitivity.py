"""Sensitivity of retrospective ERA5 rain to cutoff hour and 3x3 grid support.

Run: python B赛道/代码/问题二/31_q2_precip_time_space_sensitivity.py
Open-Meteo precipitation timestamps denote the END of the preceding hour.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "处理后数据" / "问题二"


def total(series: pd.Series, end: datetime, hours: int) -> float:
    labels = pd.date_range(end - timedelta(hours=hours - 1), periods=hours, freq="h")
    values = series.reindex(labels)
    if values.isna().any():
        raise ValueError(f"Incomplete {hours}h at {end}")
    return float(values.sum())


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    frame = pd.read_csv(DATA / "再分析格点小时数据.csv")
    frame = frame[(frame["variable"] == "precipitation") &
                  (frame["time_start_bjt"].str.startswith("2026-"))].copy()
    frame["time"] = pd.to_datetime(frame["time_start_bjt"])
    center = frame[(frame["product"] == "ERA5_precip_2grid") &
                   (frame["grid_id"] == "28.250000_85.500000")]
    assert len(center) > 0 and not center["time"].duplicated().any()
    series = center.set_index("time")["value"].sort_index()
    temporal = [{"截止时间_北京时间": end.isoformat(sep=" "),
                 "前6小时_mm": total(series, end, 6), "前24小时_mm": total(series, end, 24)}
                for end in (datetime(2026, 8, 26, h) for h in (8, 9, 10))]

    nine = frame[frame["product"] == "ERA5_precip_9grid"]
    assert nine["grid_id"].nunique() == 9
    spatial = []
    for grid_id, part in nine.groupby("grid_id"):
        assert not part["time"].duplicated().any()
        s = part.set_index("time")["value"].sort_index()
        spatial.append({"网格编号": grid_id, "纬度": float(part["latitude"].iloc[0]),
                        "经度": float(part["longitude"].iloc[0]),
                        "前6小时_mm": total(s, datetime(2026, 8, 26, 10), 6),
                        "前24小时_mm": total(s, datetime(2026, 8, 26, 10), 24)})
    spatial.sort(key=lambda r: (r["纬度"], r["经度"]))
    summary = {
        "hypothesis": "Case rain interpretation should be checked against one-hour cutoff shifts and neighboring coarse grid cells",
        "data_role": "retrospective ERA5 reanalysis, not an operational 10:00 forecast",
        "hour_label_semantics": "end of preceding-hour precipitation sum",
        "temporal_center_grid": temporal,
        "spatial_3x3_at_10": spatial,
        "spatial_range_6h_mm": [min(r["前6小时_mm"] for r in spatial), max(r["前6小时_mm"] for r in spatial)],
        "spatial_range_24h_mm": [min(r["前24小时_mm"] for r in spatial), max(r["前24小时_mm"] for r in spatial)],
        "limit": "Nine coarse cells are alternative spatial supports, not nine independent event validation samples",
    }
    write_rows(DATA / "论文表_问题二降水截止时刻敏感性.csv", temporal)
    write_rows(DATA / "论文表_问题二降水九格空间敏感性.csv", spatial)
    (DATA / "问题二降水时空敏感性.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"temporal": temporal, "range_6h": summary["spatial_range_6h_mm"],
                      "range_24h": summary["spatial_range_24h_mm"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
