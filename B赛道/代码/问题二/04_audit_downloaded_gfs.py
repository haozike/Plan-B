"""Audit the completed local GFS CSV exports for Q2; no model fitting is done."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "外部数据" / "问题2"
OUT = Path(__file__).resolve().parents[2] / "处理后数据" / "问题二"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "precip": next(ROOT.rglob("*_地表与整层_县界内格点.csv")),
    "convection": next(ROOT.rglob("*_强对流与模式雷达反射率*_县界内格点.csv")),
}
EVENT = (85.50, 28.27)  # 仅为临时锚点，不代表准确源区崩塌位置。
VARS = {
    "precip": ["precipitation_rate", "total_precipitation_6h", "total_precipitation_since_initialization", "precipitable_water", "total_cloud_cover"],
    "convection": ["composite_reflectivity", "surface_cape", "surface_cin", "surface_wind_gust"],
}

def num(v):
    try:
        x = float(v)
        return x if x == x and abs(x) != float("inf") else None
    except (TypeError, ValueError):
        return None

summary, rows_out = {}, []
for kind, path in FILES.items():
    grouped = defaultdict(list)
    all_rows = 0
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        for row in reader:
            all_rows += 1
            grouped[row["valid_time_beijing"]].append(row)
    times = sorted(grouped, key=lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S"))
    summary[kind] = {"file": str(path.relative_to(ROOT)), "rows": all_rows, "columns": fields,
                     "time_count": len(times), "first_bjt": times[0] if times else None,
                     "last_bjt": times[-1] if times else None}
    for t in times:
        group = grouped[t]
        nearest = min(group, key=lambda r: (num(r["longitude"]) - EVENT[0])**2 + (num(r["latitude"]) - EVENT[1])**2)
        out = {"dataset": kind, "valid_time_beijing": t,
               "forecast_hour": nearest.get("forecast_hour"),
               "nearest_lon": nearest.get("longitude"), "nearest_lat": nearest.get("latitude"),
               "distance_deg": ((num(nearest["longitude"])-EVENT[0])**2 + (num(nearest["latitude"])-EVENT[1])**2)**0.5}
        for var in VARS[kind]:
            vals = [num(r.get(var)) for r in group]
            vals = [x for x in vals if x is not None]
            out[f"county_mean_{var}"] = sum(vals)/len(vals) if vals else None
            out[f"county_max_{var}"] = max(vals) if vals else None
            out[f"nearest_{var}"] = num(nearest.get(var))
        rows_out.append(out)

(OUT / "GFS首轮核验摘要.json").write_text(json.dumps({
    "status": "exploratory; GFS forecast fields, not observed radar; no predictive validation",
    "event_anchor_lon_lat": EVENT,
    "files": summary,
    "caveat": "nearest point uses 0.25-degree grid and the anchor is approximate; do not interpret as site measurement",
}, ensure_ascii=False, indent=2), encoding="utf-8")
with (OUT / "GFS逐时县域与近点摘要.csv").open("w", encoding="utf-8-sig", newline="") as f:
    fieldnames = list(dict.fromkeys(key for row in rows_out for key in row))
    writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
    writer.writeheader(); writer.writerows(rows_out)
print(json.dumps(summary, ensure_ascii=False, indent=2))
print(f"Wrote {OUT / 'GFS首轮核验摘要.json'} and {OUT / 'GFS逐时县域与近点摘要.csv'}")
