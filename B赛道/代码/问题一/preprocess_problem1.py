#!/usr/bin/env python
"""Reproducible, conservative preparation for track B question 1.

Usage (from competition workspace):
    python B赛道/代码/问题一/preprocess_problem1.py

Only the explicit numeric missing sentinel 9999.9 is masked. QC columns and
original observations are preserved. A separate QC=0 analysis view is built
by qc_alignment.py.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


B_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = B_ROOT / "原始数据" / "附件" / "（1）西藏吉隆高寒山区地气相互作用逐小时综合观测数据集（2021–2026）"
OUT = B_ROOT / "处理后数据" / "问题一"
TYPES = ("MET", "RADM", "SOIL", "FLUX")
SENTINEL = 9999.9
EVENT = pd.Timestamp("2026-08-26 10:30")  # 数据时间均为北京时间（UTC+8）。


def numeric_values(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.mask(values.eq(SENTINEL))


def inspect_file(path: Path, typ: str, year: int) -> tuple[pd.DataFrame, list[dict], dict]:
    raw = pd.read_csv(path, low_memory=False)
    if "Timestamp" not in raw:
        raise ValueError(f"Missing Timestamp column: {path}")
    timestamp = pd.to_datetime(raw["Timestamp"], format="mixed", errors="coerce")
    invalid_ts = int(timestamp.isna().sum())
    work = raw.copy()
    work["Timestamp"] = timestamp
    dup_count = int(timestamp.duplicated(keep=False).sum())
    parse_rows = []
    for column in raw.columns:
        if column == "Timestamp":
            continue
        source = raw[column]
        values = pd.to_numeric(source, errors="coerce")
        is_qc = column.startswith("QC")
        cleaned = values if is_qc else numeric_values(source)
        parse_rows.append({
            "type": typ, "year": year, "variable": column,
            "rows": len(raw), "parse_missing": int(values.isna().sum()),
            "sentinel_9999_9": 0 if is_qc else int(values.eq(SENTINEL).sum()),
            "usable_after_sentinel_mask": int(cleaned.notna().sum()),
            "usable_fraction": float(cleaned.notna().mean()) if len(raw) else np.nan,
            "qc_column": is_qc,
        })
        work[column] = cleaned
    work["_type"] = typ
    work["_year"] = year
    time_index = pd.DatetimeIndex(timestamp.dropna()).sort_values()
    if len(time_index):
        expected = pd.date_range(time_index.min(), time_index.max(), freq="h")
        unique = time_index.unique()
        absent = int(len(expected.difference(unique)))
        first, last = str(time_index.min()), str(time_index.max())
    else:
        absent, first, last = 0, None, None
    audit = {
        "type": typ, "year": year, "file": path.name, "rows": len(raw),
        "timestamp_first": first, "timestamp_last": last,
        "invalid_timestamps": invalid_ts,
        "duplicate_timestamp_rows_including_repeats": dup_count,
        "missing_hour_slots_between_first_last": absent,
    }
    return work, parse_rows, audit


def main() -> None:
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f"Expected extracted attachment folder not found: {DATA_ROOT}")
    OUT.mkdir(parents=True, exist_ok=True)
    parts: dict[str, list[pd.DataFrame]] = {typ: [] for typ in TYPES}
    audits: list[dict] = []
    variables: list[dict] = []
    for typ in TYPES:
        for year in range(2021, 2027):
            path = DATA_ROOT / f"{typ}_Gyirong_{year}.csv"
            if not path.is_file():
                raise FileNotFoundError(path)
            frame, rows, audit = inspect_file(path, typ, year)
            parts[typ].append(frame)
            variables.extend(rows)
            audits.append(audit)
    # 连接前为列名加来源前缀，并保留原质量码列。
    combined: pd.DataFrame | None = None
    for typ, frames in parts.items():
        block = pd.concat(frames, ignore_index=True)
        block = block.drop(columns=["_type", "_year"])
        non_time = [c for c in block.columns if c != "Timestamp"]
        block = block.rename(columns={c: f"{typ}__{c}" for c in non_time})
        if block["Timestamp"].duplicated().any():
            raise ValueError(f"Duplicate timestamps within {typ}; inspect audit before joining")
        combined = block if combined is None else combined.merge(block, on="Timestamp", how="outer", validate="one_to_one")
    assert combined is not None
    combined = combined.sort_values("Timestamp").reset_index(drop=True)
    combined.to_csv(OUT / "prepared_hourly.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audits).to_csv(OUT / "file_time_audit.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(variables).to_csv(OUT / "variable_coverage.csv", index=False, encoding="utf-8-sig")

    # 小时标签t对应区间[t, t+1小时)。
    # 10:00记录与10:30口岸受灾时段重叠，不是严格的灾前输入。
    center = EVENT.floor("h")
    window = combined.loc[combined["Timestamp"].between(center - pd.Timedelta(hours=72), center + pd.Timedelta(hours=24))].copy()
    window.insert(1, "interval_end_exclusive", window["Timestamp"] + pd.Timedelta(hours=1))
    window.insert(2, "strictly_pre_port_impact", window["interval_end_exclusive"].le(EVENT))
    window.insert(3, "overlaps_port_impact", window["Timestamp"].le(EVENT) & window["interval_end_exclusive"].gt(EVENT))
    window.to_csv(OUT / "event_window_prepared.csv", index=False, encoding="utf-8-sig")
    met_precip = "MET__Precip(mm)"
    precip_pre_window = None
    if met_precip in combined:
        # 取截至10:00的24个完整小时，距口岸受灾约30分钟。
        selected = combined.loc[combined["Timestamp"].between(center - pd.Timedelta(hours=24), center - pd.Timedelta(hours=1)), met_precip]
        precip_pre_window = float(selected.sum(min_count=1)) if selected.notna().all() and len(selected) == 24 else None

    meta = {
        "data_root": str(DATA_ROOT), "rows_hourly_union": len(combined),
        "timestamp_min": str(combined["Timestamp"].min()), "timestamp_max": str(combined["Timestamp"].max()),
        "sentinel_masked": SENTINEL, "qc_policy": "QC columns preserved in this raw-cleaned table. TPDC defines 0 correct, 1 suspicious, 2 erroneous, 4 imputed, 8 missing, 9 unchecked. See qc0_only_provisional.csv for a separate QC=0 view of paired variables.",
        "interpolation": "None", "event_time_assumption": str(EVENT),
        "event_time_note": "Dataset timestamps are Beijing time (UTC+8) per TPDC description. User confirms each timestamp starts [t,t+1h); 10:00 overlaps the 10:30 reported port impact. This is not source initiation time.",
        "strict_pre_impact_last_hour_label": str(center - pd.Timedelta(hours=1)),
        "station_precip_sum_24_complete_hours_ending_10_00_mm": precip_pre_window,
        "precipitation_caveat": "Precip(mm) per-record accumulation semantics are not independently documented; the sum is exploratory station context.",
        "source_immutable": True,
    }
    (OUT / "preprocessing_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("Files written: prepared_hourly.csv, file_time_audit.csv, variable_coverage.csv, event_window_prepared.csv, preprocessing_manifest.json")


if __name__ == "__main__":
    main()
