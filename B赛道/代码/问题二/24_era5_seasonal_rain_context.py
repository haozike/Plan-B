"""Place 2026 pre-10:00 rainfall in same-season ERA5 historical windows.

Reference days 10 Aug–10 Sep in 2021–2025, always ending 10:00 BJT.
These are weather-context percentiles, not debris-flow trigger thresholds.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "处理后数据" / "问题二"
INPUT = OUT / "再分析格点小时数据.csv"
END = datetime(2026, 8, 26, 10)
WINDOWS = (1, 3, 6, 12, 24)


def window_sum(series, end, hours):
    # Open-Meteo降水为前一小时累计量，时间标签位于区间末。
    labels = pd.date_range(end - timedelta(hours=hours-1), periods=hours, freq="h")
    vals = series.reindex(labels)
    return float(vals.sum()) if vals.notna().all() else None


def main():
    df = pd.read_csv(INPUT)
    df = df[(df["product"] == "ERA5_precip_2grid") &
            (df["grid_id"] == "28.250000_85.500000") &
            (df["variable"] == "precipitation")].copy()
    df["time"] = pd.to_datetime(df["time_start_bjt"])
    if df["time"].duplicated().any():
        raise ValueError("Duplicate ERA5 source grid hours")
    series = pd.Series(df["value"].astype(float).to_numpy(), index=df["time"]).sort_index()
    rows = []
    for hours in WINDOWS:
        event = window_sum(series, END, hours)
        ref = []
        for year in range(2021, 2026):
            for day in pd.date_range(f"{year}-08-10", f"{year}-09-10", freq="D"):
                val = window_sum(series, day.to_pydatetime().replace(hour=10), hours)
                if val is not None:
                    ref.append(val)
        if event is None or not ref:
            raise ValueError(f"Missing event or reference windows for {hours}h")
        x = np.array(ref, dtype=float)
        rows.append({
            "hours": hours, "event_mm": event, "reference_windows": int(x.size),
            "reference_years": "2021-2025", "reference_daily_cutoff_bjt": "10:00",
            "reference_p50_mm": float(np.quantile(x, .5)),
            "reference_p90_mm": float(np.quantile(x, .9)),
            "reference_p95_mm": float(np.quantile(x, .95)),
            "event_midrank_percentile": float(100 * (np.sum(x < event) + .5 * np.sum(x == event)) / x.size),
            "reference_equal_event_count": int(np.sum(x == event)),
        })
    result = {
        "hypothesis": "Recent rainfall is not in the high tail of local same-season ERA5 background",
        "source": str(INPUT.relative_to(ROOT)),
        "grid_lon_lat": [85.5, 28.25],
        "event_end_bjt": END.isoformat(sep=" "),
        "label_semantics": "Open-Meteo hourly precipitation is preceding-hour sum; 10:00 label is 09:00–10:00 BJT. The normalized CSV column time_start_bjt is misnamed for this variable.",
        "reference": "Aug 10–Sep 10, daily non-overlapping 24h endpoints at 10:00 BJT, 2021–2025; shorter D-hour windows at same endpoints",
        "tie_method": "midrank: (number lower + 0.5 number equal)/N",
        "rows": rows,
        "limitation": "ERA5 retrospective coarse-grid climatological context only. Reference windows are not independent debris-flow/non-event labels; percentile is not predictive skill or a trigger threshold.",
    }
    (OUT / "ERA5近源灾前降水同季节背景.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(OUT / "ERA5近源灾前降水同季节背景.csv", index=False, encoding="utf-8-sig")
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
