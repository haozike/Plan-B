"""Prepare auditable Q2 inputs. Run: python B赛道/代码/问题二/01_prepare_problem2.py"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "原始数据" / "附件"
EXTERNAL = ROOT / "外部数据"
OUT = ROOT / "处理后数据" / "问题二"
PLAN = EXTERNAL / "问题2" / "问题二所需数据清单.md"
HOURLY = ROOT / "处理后数据" / "01_数据整理" / "小时数据.csv"
START = pd.Timestamp("2021-04-26 00:00:00")
EVENT = pd.Timestamp("2026-08-26 10:30:00")  # 口岸受灾时刻，非源区启动时刻

ATTACHMENTS = {
    "5b09afd1-d11b-4150-a291-50f0484dddf1": "（1）",
    "94d1bc8e-b912-413e-bd2b-851f2ff8f8f7": "（2）",
    "f94c33c4-f521-4247-80ec-55dfa2dd453a": "（3）",
    "c2875b3e-7fd4-4b38-9814-fef64193d1a4": "（4）",
    "4e1e74fb-dcee-4ce4-8b07-ec3f3109eabe": "（5）",
    "db142594-2819-403b-8da0-5ebb2a0ca951": "（6）",
    "88b5ab22-19a1-480f-bcdc-cec41776ab46": "（7）",
    "8662c472-43d6-4e92-bff8-e26923970642": "（8）",
}

VARIABLES = {
    "air_temp_2m_c": ("MET__Ta_2m(degree C)", "MET__QC_Ta_2m"),
    "air_rh_2m_pct": ("MET__RH_2m(%)", "MET__QC_RH_2m"),
    "shortwave_down_wm2": ("RADM__Rsd(W/m2)", "RADM__QC_Rsd"),
    "soil_temp_01m_c": ("SOIL__soilT_0.1m(degree C)", "SOIL__QC_soilT_0.1m"),
    "soil_vwc_01m_m3m3": ("SOIL__VWC_0.1m(m3/m3)", "SOIL__QC_VWC_0.1m"),
    "soil_vwc_02m_m3m3": ("SOIL__VWC_0.2m(m3/m3)", "SOIL__QC_VWC_0.2m"),
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def inventory() -> pd.DataFrame:
    rows = []
    for line in PLAN.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| ") or "https://www.tpdc.ac.cn/zh-hans/data/" not in line:
            continue
        parts = [x.strip() for x in line.strip().strip("|").split("|")]
        match = re.search(r"/data/([0-9a-f-]{36})", line)
        if not match:
            continue
        uid = match.group(1)
        prefix = ATTACHMENTS.get(uid)
        found = next((p for p in RAW.iterdir() if p.is_dir() and p.name.startswith(prefix)), None) if prefix else None
        rows.append({"dataset": parts[0], "tpdc_id": uid, "url": match.group(0),
                     "local_status": "competition_attachment" if found else "link_only_not_local",
                     "local_path": str(found.relative_to(ROOT)) if found else "",
                     "q2_use": parts[2] if len(parts) > 2 else ""})
    table = pd.DataFrame(rows).drop_duplicates("tpdc_id")
    table.to_csv(OUT / "数据可用性清单.csv", index=False, encoding="utf-8-sig")
    return table


def spatial_inventory() -> int:
    rows = []
    roles = {"（3）": "glacier_change_and_boundaries", "（4）": "source_glacier_netcdf",
             "（5）": "landcover_class_raster", "（6）": "historical_disaster_locations",
             "（7）": "terrain_dem", "（8）": "population_exposure"}
    for top in RAW.iterdir():
        if not top.is_dir():
            continue
        prefix = top.name[:3]
        if prefix not in roles:
            continue
        for path in top.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in {".tif", ".nc", ".shp"}:
                continue
            rows.append({"attachment": prefix, "role": roles[prefix],
                         "path": str(path.relative_to(ROOT)), "format": path.suffix.lower(),
                         "bytes": path.stat().st_size,
                         "status": "indexed_raw_not_reprojected_or_feature_extracted",
                         "temporal_caution": "historical_event_time_unconfirmed" if prefix == "（6）" else
                             "acquisition_or_reference_date_verify_before_warning_use"})
    table = pd.DataFrame(rows).sort_values(["attachment", "path"])
    table.to_csv(OUT / "空间原始文件索引.csv", index=False, encoding="utf-8-sig")
    return len(table)


def station() -> dict:
    cols = ["Timestamp", "MET__Precip(mm)"] + [c for pair in VARIABLES.values() for c in pair]
    df = pd.read_csv(HOURLY, usecols=cols, parse_dates=["Timestamp"])
    if df.Timestamp.duplicated().any() or not df.Timestamp.is_monotonic_increasing:
        raise ValueError("Station timestamps must be unique and sorted")
    df = df[df.Timestamp >= START].copy().reset_index(drop=True)
    out = pd.DataFrame({"time_start_bjt": df.Timestamp,
                        "time_end_bjt": df.Timestamp + pd.Timedelta(hours=1),
                        "station": "Gyirong county tower"})
    precip = pd.to_numeric(df["MET__Precip(mm)"], errors="coerce")
    precip = precip.mask(precip.eq(9999.9) | precip.lt(0))
    out["precip_mm_unqc"] = precip
    out["precip_observed_unqc"] = precip.notna()
    for name, (value, qc) in VARIABLES.items():
        v = pd.to_numeric(df[value], errors="coerce").replace(9999.9, np.nan)
        q = pd.to_numeric(df[qc], errors="coerce")
        out[name] = v.where(q.eq(0))
        out[name + "_qc"] = q.astype("Int64")
    measurement_cols = ["precip_mm_unqc", *VARIABLES]
    valid_any = out[measurement_cols].notna().any(axis=1)
    if not valid_any.any():
        raise ValueError("No valid station measurements")
    last_valid = out.loc[valid_any, "time_start_bjt"].max()
    out = out.loc[out.time_start_bjt.le(last_valid)].copy()
    precip = out["precip_mm_unqc"]
    for hours in (3, 6, 24):
        out[f"precip_{hours}h_mm_unqc"] = precip.rolling(hours, min_periods=hours).sum()
    # 10:00—11:00记录与10:30事件重叠，不作严格灾前输入。
    out["strictly_before_port_impact"] = out.time_end_bjt.le(EVENT)
    out["overlaps_port_impact_hour"] = (out.time_start_bjt.le(EVENT) & out.time_end_bjt.gt(EVENT))
    out.to_csv(OUT / "站点小时候选特征.csv", index=False, encoding="utf-8-sig")
    return {"rows": len(out), "start": str(out.time_start_bjt.min()),
            "end": str(out.time_start_bjt.max()),
            "missing_precip": int(out.precip_mm_unqc.isna().sum()),
            "last_strict_prior_hour": str(out.loc[out.strictly_before_port_impact, "time_start_bjt"].max()),
            "event_overlap_rows": int(out.overlaps_port_impact_hour.sum())}


def reanalysis() -> dict:
    patterns = {
        "ERA5_precip_2grid": ("OpenMeteo_ERA5_问题一", "era5_precip_*.json"),
        "ERA5Land_temp_2grid": ("OpenMeteo_ERA5Land_问题一", "era5land_t2m_*.json"),
        "ERA5_precip_9grid": ("OpenMeteo_空间敏感性_问题一", "era5_precip_025deg_*.json"),
        "ERA5Land_temp_9grid": ("OpenMeteo_空间敏感性_问题一", "era5land_t2m_01deg_*.json"),
        "ERA5_shortwave_9grid": ("OpenMeteo_辐射_问题一", "era5_shortwave_025deg_*.json"),
    }
    records, meta = [], []
    for product, (directory, glob) in patterns.items():
        files = sorted((EXTERNAL / directory).glob(glob))
        for path in files:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                raise ValueError(f"Expected a list of locations: {path}")
            for loc in payload:
                if loc.get("timezone") != "Asia/Shanghai" or loc.get("utc_offset_seconds") != 28800:
                    raise ValueError(f"Unexpected timezone: {path}")
                block = loc["hourly"]
                names = [k for k in block if k != "time"]
                if len(names) != 1 or len(block["time"]) != len(block[names[0]]):
                    raise ValueError(f"Unexpected hourly fields/lengths: {path}")
                variable = names[0]
                ts = pd.to_datetime(block["time"], errors="raise")
                if ts.has_duplicates or not ts.is_monotonic_increasing:
                    raise ValueError(f"Duplicate or unordered timestamps: {path}")
                values = pd.to_numeric(pd.Series(block[variable]), errors="coerce")
                unit = loc.get("hourly_units", {}).get(variable, "")
                lat, lon = loc["latitude"], loc["longitude"]
                loc_id = f"{lat:.6f}_{lon:.6f}"
                records.append(pd.DataFrame({"product": product, "grid_id": loc_id,
                    "latitude": lat, "longitude": lon, "time_start_bjt": ts,
                    "variable": variable, "value": values, "unit": unit,
                    "source_file": str(path.relative_to(ROOT))}))
                meta.append({"product": product, "grid_id": loc_id, "latitude": lat,
                    "longitude": lon, "elevation_m_api": loc.get("elevation"),
                    "timezone": loc.get("timezone"), "utc_offset_seconds": loc.get("utc_offset_seconds"),
                    "variable": variable, "unit": unit, "rows": len(ts),
                    "start": str(ts.min()), "end": str(ts.max()),
                    "missing": int(values.isna().sum()),
                    "source_file": str(path.relative_to(ROOT)), "sha256": digest(path)})
    if not records:
        raise FileNotFoundError("No local Open-Meteo JSON inputs")
    data = pd.concat(records, ignore_index=True)
    if data.duplicated(["product", "grid_id", "time_start_bjt", "variable"]).any():
        raise ValueError("Duplicate grid-hour-variable within a product")
    data.to_csv(OUT / "再分析格点小时数据.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(meta).to_csv(OUT / "再分析来源与覆盖.csv", index=False, encoding="utf-8-sig")
    return {"rows": len(data), "source_files": sum(len(list((EXTERNAL / d).glob(g))) for d, g in patterns.values()),
            "product_count": data["product"].nunique(), "missing_values": int(data.value.isna().sum()),
            "event_day_rows": int(data.time_start_bjt.between("2026-08-26", "2026-08-26 23:00").sum())}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    available = inventory()
    stats = {"station": station(), "reanalysis": reanalysis(),
             "spatial_raw_indexed": spatial_inventory(),
             "tpdc_listed": len(available),
             "competition_attachments_matched": int(available.local_status.eq("competition_attachment").sum()),
             "note": "No event labels, calibrated thresholds, forecasts, or model scores produced.",
             "source_hashes": {str(p.relative_to(ROOT)): digest(p) for p in (PLAN, HOURLY)}}
    (OUT / "运行记录.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
