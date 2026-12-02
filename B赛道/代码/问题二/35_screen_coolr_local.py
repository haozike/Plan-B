"""Screen a saved NASA COOLR report-layer response around the case source.

Input is a public ArcGIS REST query response saved under 外部数据/问题2/NASA_GLC.
This script counts catalog reports; it does not turn them into verified trigger labels.
"""
from __future__ import annotations

import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "外部数据" / "问题2" / "NASA_GLC"
OUT = ROOT / "处理后数据" / "问题二"
SOURCE = (85.515, 28.271)  # 经度、纬度；问题二案例锚点。
QUERY_URL = (
    "https://gis.earthdata.nasa.gov/portal/rest/services/Landslides/"
    "COOLR_Reports_Points/MapServer/0/query"
)
BOX = [84.5, 27.5, 86.5, 29.0]


def distance_km(lon: float, lat: float) -> float:
    lon1, lat1 = map(math.radians, SOURCE)
    lon2, lat2 = map(math.radians, (lon, lat))
    a = math.sin((lat2 - lat1) / 2) ** 2
    a += math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def main() -> None:
    raw = json.loads((DATA / "COOLR_Reports_Points_local.json").read_text(encoding="utf-8-sig"))
    if "error" in raw or "features" not in raw:
        raise ValueError("Invalid COOLR API response")
    rows = []
    for feature in raw["features"]:
        a = feature["attributes"]
        when = a.get("event_date")
        rows.append({
            "objectid": a["objectid"],
            "distance_km": round(distance_km(a["longitude"], a["latitude"]), 2),
            "event_date_utc": datetime.fromtimestamp(when / 1000, timezone.utc).date().isoformat() if when else "",
            "event_time_as_catalogued": a.get("event_time") or "",
            "category": a.get("landslide_category") or "",
            "trigger": a.get("landslide_trigger") or "",
            "location_accuracy": a.get("location_accuracy") or "",
            "longitude": a["longitude"],
            "latitude": a["latitude"],
            "title": a.get("event_title") or "",
            "source_link": a.get("source_link") or "",
        })
    rows.sort(key=lambda x: x["distance_km"])
    counts = {}
    for radius in (10, 25, 50, 100):
        subset = [r for r in rows if r["distance_km"] <= radius]
        counts[str(radius)] = {
            "report_rows": len(subset),
            "date_present": sum(bool(r["event_date_utc"]) for r in subset),
            "approximate_time_present": sum(r["event_time_as_catalogued"] not in ("", "unknown") for r in subset),
            "debris_flow_category": sum(r["category"] == "debris_flow" for r in subset),
            "categories": {category: sum(r["category"] == category for r in subset)
                           for category in sorted({r["category"] for r in subset})},
        }
    summary = {
        "source": QUERY_URL,
        "api_bbox_lonlat": BOX,
        "case_anchor_lonlat": SOURCE,
        "bbox_report_rows": len(rows),
        "radius_counts": counts,
        "scope": "Catalog reports are not verified local debris-flow/non-event labels; date may lack onset time.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "COOLR吉隆邻近事件筛查.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    with (OUT / "COOLR吉隆邻近事件_50km.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(r for r in rows if r["distance_km"] <= 50)
    print(json.dumps(summary["radius_counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
