"""Extract pre-event WRF hourly forecast fields near the Gyirong source/port."""

from datetime import datetime, timedelta
from pathlib import Path
import csv
import json

import numpy as np
from scipy.io import netcdf_file


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "外部数据" / "问题2"
OUT = ROOT / "处理后数据" / "问题三" / "吉隆"
OUT.mkdir(parents=True, exist_ok=True)
POINTS = {
    "source": (28.271, 85.515),
    "port": (28.2785, 85.3766),
}
AS_OF_BJT = datetime(2026, 8, 26, 10)


def km_distance(lat: np.ndarray, lon: np.ndarray, target: tuple[float, float]) -> np.ndarray:
    return np.sqrt(((lat - target[0]) * 111.2) ** 2 + ((lon - target[1]) * 98.2) ** 2)


rows = []
audit = {"source_files": [], "time_assumption": "WRF Times interpreted as UTC, converted to Beijing UTC+8"}
for path in sorted(SOURCE.glob("wrfout_*.nc")):
    with netcdf_file(str(path), "r", mmap=True) as ds:
        domain = "d01" if "d01" in path.name else "d02"
        times_utc = [datetime.strptime(bytes(item).decode(), "%Y-%m-%d_%H:%M:%S") for item in ds.variables["Times"][:]]
        lat = np.asarray(ds.variables["XLAT"][0], dtype=float)
        lon = np.asarray(ds.variables["XLONG"][0], dtype=float)
        rain = sum(
            np.asarray(ds.variables[name][:], dtype=float)
            for name in ("RAINC", "RAINNC", "RAINSH")
            if name in ds.variables
        )
        rain_hourly = np.diff(rain, axis=0, prepend=rain[[0]])
        t2 = np.asarray(ds.variables["T2"][:], dtype=float) - 273.15
        sw = np.asarray(ds.variables["SWDOWN"][:], dtype=float)
        entry = {
            "domain": domain,
            "file": path.name,
            "dx_m": float(ds.DX),
            "time_count": len(times_utc),
            "first_valid_utc": times_utc[0].isoformat(),
            "last_valid_utc": times_utc[-1].isoformat(),
            "rain_min_hourly_mm": float(np.nanmin(rain_hourly)),
            "points": {},
        }
        for label, target in POINTS.items():
            distance = km_distance(lat, lon, target)
            y, x = np.unravel_index(np.argmin(distance), distance.shape)
            entry["points"][label] = {
                "row": int(y), "column": int(x), "distance_km": float(distance[y, x]),
                "grid_lat": float(lat[y, x]), "grid_lon": float(lon[y, x]),
            }
            for i, utc in enumerate(times_utc):
                bjt = utc + timedelta(hours=8)
                if not (datetime(2026, 8, 25) <= bjt <= datetime(2026, 8, 28, 8)):
                    continue
                tile = rain_hourly[i, max(y - 1, 0): y + 2, max(x - 1, 0): x + 2]
                rows.append(
                    {
                        "domain": domain,
                        "point": label,
                        "valid_utc": utc.isoformat(sep=" "),
                        "valid_bjt": bjt.isoformat(sep=" "),
                        "relative_to_asof_h": (bjt - AS_OF_BJT).total_seconds() / 3600,
                        "grid_distance_km": float(distance[y, x]),
                        "rain_1h_mm": float(rain_hourly[i, y, x]),
                        "rain_1h_3x3_max_mm": float(np.nanmax(tile)),
                        "t2_c": float(t2[i, y, x]),
                        "swdown_w_m2": float(sw[i, y, x]),
                    }
                )
        audit["source_files"].append(entry)

csv_path = OUT / "wrf_source_port_hourly_forecast.csv"
with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

audit_path = OUT / "wrf_source_port_audit.json"
audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(audit, ensure_ascii=False, indent=2))
