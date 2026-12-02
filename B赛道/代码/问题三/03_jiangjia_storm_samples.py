"""Build event-aligned storm alerts from Mayiping observations.

One simulated alert is issued per observed storm when cumulative rainfall first
reaches ALERT_MM. The target is the first Jiangjia observation-section arrival
in the following 24 hours. Missing instrument uptime is not inferred as zero.
"""

from datetime import timedelta
from pathlib import Path
import argparse
import csv

import pandas as pd


ROOT = Path(__file__).resolve().parents[2] / "处理后数据" / "问题三" / "蒋家沟"
RAIN = ROOT / "mayiping_rain_observations.csv"
EVENTS = ROOT / "jiangjia_event_arrivals.csv"
GAP_HOURS = 6
HORIZON_HOURS = 24
parser = argparse.ArgumentParser()
parser.add_argument("--alert-mm", type=float, default=2.0)
args = parser.parse_args()
ALERT_MM = args.alert_mm

rain = pd.read_csv(RAIN, parse_dates=["time_bjt"])
rain = rain.loc[(rain.rain_mm > 0) & (rain.time_bjt.dt.year >= 1998)].copy()
rain = rain.sort_values("time_bjt").reset_index(drop=True)
rain["gap_hours"] = rain.time_bjt.diff().dt.total_seconds().div(3600)
rain["storm_id"] = (rain.gap_hours.isna() | (rain.gap_hours >= GAP_HOURS)).cumsum()
events = pd.read_csv(EVENTS, dtype={"event_id": str}, parse_dates=["arrival_time_bjt"])
events = events[events.arrival_time_bjt.dt.year >= 1998].sort_values("arrival_time_bjt")

rows = []
for storm_id, group in rain.groupby("storm_id", sort=True):
    cumulative = group.rain_mm.cumsum()
    reached = group.loc[cumulative >= ALERT_MM]
    if reached.empty:
        continue
    first = reached.iloc[0]
    alert = first.time_bjt
    start = group.iloc[0].time_bjt
    end = group.iloc[-1].time_bjt
# 特征仅使用告警时点已可获得的观测。
    past = rain.loc[(rain.time_bjt <= alert) & (rain.time_bjt > alert - timedelta(hours=72))]
    recent_1 = past.loc[past.time_bjt > alert - timedelta(hours=1)]
    recent_6 = past.loc[past.time_bjt > alert - timedelta(hours=6)]
    recent_24 = past.loc[past.time_bjt > alert - timedelta(hours=24)]
    future = events.loc[
        (events.arrival_time_bjt > alert)
        & (events.arrival_time_bjt <= alert + timedelta(hours=HORIZON_HOURS))
    ]
    event = future.iloc[0] if len(future) else None
    rows.append(
        {
            "storm_id": int(storm_id),
            "year": alert.year,
            "storm_start_bjt": start.isoformat(sep=" "),
            "simulated_alert_bjt": alert.isoformat(sep=" "),
            "storm_end_bjt": end.isoformat(sep=" "),
            "rain_at_alert_mm": float(cumulative.loc[first.name]),
            "rain_1h_mm": float(recent_1.rain_mm.sum()),
            "rain_6h_mm": float(recent_6.rain_mm.sum()),
            "rain_24h_mm": float(recent_24.rain_mm.sum()),
            "rain_72h_mm": float(past.rain_mm.sum()),
            "elapsed_storm_hours": (alert - start).total_seconds() / 3600,
            "event_within_24h": int(event is not None),
            "first_event_id": event.event_id if event is not None else "",
            "first_arrival_bjt": (
                event.arrival_time_bjt.isoformat(sep=" ") if event is not None else ""
            ),
            "lead_hours": (
                (event.arrival_time_bjt - alert).total_seconds() / 3600
                if event is not None
                else ""
            ),
        }
    )

output = ROOT / f"mayiping_storm_alerts_{ALERT_MM:g}mm_6hgap.csv"
with output.open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

frame = pd.DataFrame(rows)
print("rain_storms_reaching_threshold", ALERT_MM, len(frame))
print("positive_alerts", int(frame.event_within_24h.sum()))
print("unique_event_ids", frame.loc[frame.event_within_24h == 1, "first_event_id"].nunique())
for name, years in [
    ("train", (1998, 2001)),
    ("calibration", (2002, 2007)),
    ("test", (2008, 2024)),
    ("external_2025", (2025, 2025)),
]:
    part = frame.loc[frame.year.between(*years)]
    print(name, years, "storms", len(part), "positive", int(part.event_within_24h.sum()))
print("output", output)
