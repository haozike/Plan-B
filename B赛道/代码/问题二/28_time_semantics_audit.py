"""Audit event-time labels and availability separately; no model is fitted.

Run: python B赛道/代码/问题二/28_time_semantics_audit.py
"""
from __future__ import annotations

import csv
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import h5py

DATA = ROOT / "处理后数据" / "问题二"
OUT = DATA / "问题二时间标签与可用性审计.json"
CUTOFF = datetime(2026, 8, 26, 10)


def row_at(path: Path, key: str, when: str, filters: dict[str, str] | None = None) -> dict:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row[key] == when and all(row[k] == v for k, v in (filters or {}).items())]
    if len(rows) != 1:
        raise ValueError((path, when, len(rows)))
    return rows[0]


def main() -> None:
    stamp = CUTOFF.strftime("%Y-%m-%d %H:%M:%S")
    station = row_at(DATA / "站点小时候选特征.csv", "time_start_bjt", stamp)
    station_prior = row_at(DATA / "站点小时候选特征.csv", "time_start_bjt",
                           (CUTOFF - timedelta(hours=1)).strftime("%Y-%m-%d %H:%M:%S"))
    assert station["time_end_bjt"] == "2026-08-26 11:00:00"
    assert station_prior["time_end_bjt"] == stamp
    era = row_at(DATA / "再分析格点小时数据.csv", "time_start_bjt", stamp,
                 {"product": "ERA5_precip_2grid", "grid_id": "28.250000_85.500000",
                  "variable": "precipitation"})
    tpcsm = json.loads((DATA / "TPCSM事件前降水窗口.json").read_text(encoding="utf-8"))
    assert tpcsm["cutoff_bjt"].startswith("2026-08-26T10:00:00")
    assert "ending at XTIME" in tpcsm["derivation"]
    tpcsm_nc = next((ROOT / "外部数据" / "问题2" / "TPCSM").rglob("dpre_20260822-0827.nc"))
    with h5py.File(tpcsm_nc, "r") as ds:
        history = ds.attrs["history"]
        history = history.decode() if isinstance(history, bytes) else str(history)
    assert history.startswith("Sat Aug 29 14:43:07 2026: cdo -cat")
    dem_xml = next((ROOT / "原始数据" / "附件").glob("（7）*/DEM.tif.xml"))
    xml_text = dem_xml.read_text(encoding="utf-8")
    assert 'ToolSource="c:\\program files (x86)\\arcgis' in xml_text
    assert 'Date="20260826" Time="171843"' in xml_text
    gfs = json.loads((DATA / "GFS候选源区全网格时间线.json").read_text(encoding="utf-8"))
    valid = [datetime.fromisoformat(r["valid_time_bjt"])
             for r in gfs["datasets"]["precip"]["series"]]
    last_gfs = max(t for t in valid if t <= CUTOFF)
    assert last_gfs == datetime(2026, 8, 26, 8)
    result = {
        "analysis_cutoff_bjt": stamp,
        "station": {
            "10_label_interval_bjt": [stamp, station["time_end_bjt"]],
            "last_complete_label_bjt": station_prior["time_start_bjt"],
            "10_label_excluded_at_cutoff": True,
            "timestamp_convention_evidence": "Processed table explicitly maps Timestamp to start/end; native station data dictionary not independently located. Treat as working convention.",
            "real_time_delivery_latency": "unknown",
        },
        "era5_precipitation": {
            "10_label_interval_bjt": ["2026-08-26 09:00:00", stamp],
            "10_label_mm": float(era["value"]),
            "10_label_included_at_cutoff": True,
            "source_definition": "https://open-meteo.com/en/docs/historical-weather-api — preceding-hour sum",
            "normalized_csv_column_caution": "time_start_bjt is a generic column name and is inaccurate for this variable",
            "available_in_real_time_at_10": False,
            "role": "retrospective reanalysis context",
        },
        "tpcsm_precipitation": {
            "10_label_interval_bjt": ["2026-08-26 09:00:00", stamp],
            "10_label_included_at_cutoff": True,
            "postprocessed_history_date": history[:24],
            "available_in_real_time_at_10": False,
            "role": "retrospective model context",
        },
        "gfs_forecast": {
            "initialization_bjt": gfs["forecast_initialization_bjt"],
            "last_available_valid_time_at_or_before_10_bjt": last_gfs.isoformat(sep=" "),
            "08_to_10_gap_h": 2,
            "issue_delivery_latency": "unknown; initialization precedes event but local operational receipt unverified",
        },
        "static_dem": {
            "raw_acquisition_date": "unknown",
            "clip_processing_bjt": "2026-08-26 17:18:43 (ArcGIS metadata)",
            "prospective_10am_use_verified": False,
        },
        "conclusion": "Valid-time inclusion differs by source; retrospective values cannot be equated with data available for a 10:00 operational warning.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
