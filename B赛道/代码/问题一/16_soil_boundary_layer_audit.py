#!/usr/bin/env python
"""Question 1: fixed soil profile, near-surface structure and FLUX quality audit.

Run: python B赛道/代码/问题一/16_soil_boundary_layer_audit.py
QC-paired soil/MET candidates and unpaired-QC FLUX diagnostics remain separate.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "处理后数据" / "问题一" / "prepared_hourly.csv"
OUT = ROOT / "处理后数据" / "问题一" / "11_土壤边界层候选核查"
DEPTHS = ("0.1", "0.2", "0.4", "0.8", "1.6")
SHIFTS = (0, 6, 12, 24)
FLUX = {"H": "FLUX__H(W/m2)", "LE": "FLUX__LE(W/m2)",
        "USTAR": "FLUX__USTAR(m/s)", "TKE": "FLUX__TKE(m2/s2)"}
MET = {
    "T2": ("MET__Ta_2m(degree C)", "MET__QC_Ta_2m"),
    "T20": ("MET__Ta_20m(degree C)", "MET__QC_Ta_20m"),
    "WS2": ("MET__WS_2m(m/s)", "MET__QC_WS_2m"),
    "WS20": ("MET__WS_20m(m/s)", "MET__QC_WS_20m"),
}


def load_hourly() -> tuple[pd.DataFrame, list[dict]]:
    pairs = [(label, value, qc, None) for label, (value, qc) in MET.items()]
    for depth in DEPTHS:
        pairs.extend([
            (f"VWC{depth}", f"SOIL__VWC_{depth}m(m3/m3)", f"SOIL__QC_VWC_{depth}m", "vwc"),
            (f"ST{depth}", f"SOIL__soilT_{depth}m(degree C)", f"SOIL__QC_soilT_{depth}m", None),
        ])
    needed = ["Timestamp"] + [x for _, val, qc, _ in pairs for x in (val, qc)] + list(FLUX.values())
    raw = pd.read_csv(INPUT, usecols=needed, low_memory=False)
    if set(raw.columns) != set(needed):
        raise ValueError(f"Missing input columns: {sorted(set(needed)-set(raw.columns))}")
    raw.Timestamp = pd.to_datetime(raw.Timestamp, errors="raise")
    if raw.Timestamp.duplicated().any():
        raise ValueError("Duplicate hour")
    raw = raw.set_index("Timestamp").sort_index()
    frame = pd.DataFrame(index=raw.index)
    for label, value, qc, kind in pairs:
        series = raw[value].where(raw[qc].eq(0))
        if kind == "vwc":
            series = series.where(series.between(0, 1))
        if label.startswith("WS"):
            series = series.where(series.ge(0))
        frame[label] = series
    frame["temp_gradient"] = frame["T20"] - frame["T2"]
    frame["inversion"] = frame["T20"].gt(frame["T2"]).astype(float).where(frame[["T20", "T2"]].notna().all(axis=1))
    frame["wind_difference"] = frame["WS20"] - frame["WS2"]
    for label, name in FLUX.items():
        values = pd.to_numeric(raw[name], errors="coerce")
        values = values.where(np.isfinite(values))
        if label in ("USTAR", "TKE"):
            values = values.where(values.ge(0))
        frame[f"FLUX_{label}"] = values
    metadata = [{"label": label, "value_column": value, "qc_column": qc} for label, value, qc, _ in pairs]
    return frame, metadata


def specifications() -> list[dict]:
    specs = []
    for depth in DEPTHS:
        specs.extend([
            {"metric": f"soil_vwc_{depth}_mean72", "series": f"VWC{depth}", "hours": 72,
             "kind": "mean", "direction": "high", "tier": "QC0候选"},
            {"metric": f"soil_vwc_{depth}_change72", "series": f"VWC{depth}", "hours": 72,
             "kind": "change", "direction": "high", "tier": "QC0候选"},
            {"metric": f"soil_temp_{depth}_mean72", "series": f"ST{depth}", "hours": 72,
             "kind": "mean", "direction": "high", "tier": "QC0候选"},
        ])
    specs.extend([
        {"metric": "temp_gradient_mean24", "series": "temp_gradient", "hours": 24,
         "kind": "mean", "direction": "two_sided", "tier": "QC0候选"},
        {"metric": "inversion_fraction24", "series": "inversion", "hours": 24,
         "kind": "mean", "direction": "high", "tier": "QC0候选"},
        {"metric": "wind20_mean24", "series": "WS20", "hours": 24,
         "kind": "mean", "direction": "high", "tier": "QC0候选"},
        {"metric": "wind_difference_mean24", "series": "wind_difference", "hours": 24,
         "kind": "mean", "direction": "high", "tier": "QC0候选"},
    ])
    for label in FLUX:
        specs.append({"metric": f"flux_{label}_mean24", "series": f"FLUX_{label}", "hours": 24,
                      "kind": "mean", "direction": "high", "tier": "无配对QC探索"})
    return specs


def mean_window(series: pd.Series, anchor: pd.Timestamp, hours: int) -> tuple[float, int]:
    expected = pd.date_range(anchor - pd.Timedelta(hours=hours-1), anchor, freq="h")
    block = series.reindex(expected)
    n = int(block.notna().sum())
    required = int(np.ceil(.9*hours))
    return (float(block.mean()) if n >= required else np.nan, n)


def value_at(frame: pd.DataFrame, anchor: pd.Timestamp, cfg: dict) -> tuple[float, int, int]:
    current, n = mean_window(frame[cfg["series"]], anchor, cfg["hours"])
    if cfg["kind"] != "change":
        return current, n, 0
    previous, prev_n = mean_window(frame[cfg["series"]], anchor-pd.Timedelta(hours=cfg["hours"]), cfg["hours"])
    return (current - previous if np.isfinite(current) and np.isfinite(previous) else np.nan, n, prev_n)


def main() -> None:
    frame, metadata = load_hourly()
    specs = specifications()
    rows = []
    for shift in SHIFTS:
        for year in range(2021, 2027):
            for offset in range(-14, 15):
                anchor = pd.Timestamp(year, 8, 26, 9) - pd.Timedelta(hours=shift) + pd.Timedelta(days=offset)
                for cfg in specs:
                    value, n, previous_n = value_at(frame, anchor, cfg)
                    rows.append({"shift_hours_earlier": shift, "year": year, "offset_days": offset,
                                 "last_hour_label_bjt": anchor.isoformat(), "metric": cfg["metric"],
                                 "value": value, "valid_hours": n, "previous_valid_hours": previous_n})
    windows = pd.DataFrame(rows)
    results = []
    for cfg in specs:
        for shift in SHIFTS:
            one = windows[(windows.metric.eq(cfg["metric"])) & (windows.shift_hours_earlier.eq(shift))]
            case = one[(one.year.eq(2026)) & (one.offset_days.eq(0))].iloc[0]
            hist = one[one.year.lt(2026)].value.dropna().to_numpy()
            same_day = one[(one.year.lt(2026)) & (one.offset_days.eq(0))].value.dropna().to_numpy()
            case_value = float(case.value)
            percentile = float(((hist < case_value).sum() + .5*(hist == case_value).sum())/len(hist)) if np.isfinite(case_value) and len(hist) else np.nan
            same_day_percentile = float(((same_day < case_value).sum() + .5*(same_day == case_value).sum())/len(same_day)) if np.isfinite(case_value) and len(same_day) else np.nan
            if np.isfinite(case_value) and len(hist):
                if cfg["direction"] == "two_sided":
                    deviation = abs(case_value - np.median(hist))
                    tail = float((1 + (np.abs(hist-np.median(hist)) >= deviation).sum())/(len(hist)+1))
                else:
                    tail = float((1 + (hist >= case_value).sum())/(len(hist)+1))
            else:
                tail = np.nan
            if cfg["tier"] == "QC0候选" and (not np.isfinite(case_value) or len(hist) < 100):
                raise ValueError(f"Insufficient QC0 case/history: {cfg['metric']}, {shift}")
            results.append({"metric": cfg["metric"], "tier": cfg["tier"], "shift_hours_earlier": shift,
                            "case_value": case_value, "case_valid_hours": int(case.valid_hours),
                            "previous_valid_hours": int(case.previous_valid_hours), "historical_n": len(hist),
                            "same_day_n": len(same_day), "same_day_percentile": same_day_percentile,
                            "historical_median": float(np.median(hist)) if len(hist) else np.nan,
                            "historical_q10": float(np.quantile(hist, .1)) if len(hist) else np.nan,
                            "historical_q90": float(np.quantile(hist, .9)) if len(hist) else np.nan,
                            "historical_percentile": percentile, "tail_fraction": tail})
    results = pd.DataFrame(results)
    # 用相同变量、输入与时段复现首次审计。
    first = pd.read_csv(ROOT / "处理后数据" / "问题一" / "02_案例异常" / "case_anomaly_ranking.csv")
    matches = {"soil_vwc_0.1_mean72": "soil_moisture_72h", "soil_temp_0.1_mean72": "soil_temperature_72h",
               "temp_gradient_mean24": "temperature_gradient_24h", "wind20_mean24": "wind_speed_24h"}
    for now_name, old_name in matches.items():
        now = results[(results.metric.eq(now_name)) & (results.shift_hours_earlier.eq(0))].iloc[0]
        old = first[first.feature.eq(old_name)].iloc[0]
        if abs(now.case_value-old.case_value) > 1e-8 or abs(now.historical_percentile-old.historical_percentile) > 1e-9:
            raise ValueError(f"Prior-result mismatch: {now_name}")
    quality = []
    season = frame[(frame.index.year.isin(range(2021, 2026))) & (frame.index.month.isin((8, 9))) &
                   (((frame.index.month == 8) & (frame.index.day >= 9)) | ((frame.index.month == 9) & (frame.index.day <= 10)))]
    for label in list(frame.columns):
        vals = season[label].dropna()
        event = frame[label].reindex(pd.date_range("2026-08-23 10:00", "2026-08-26 09:00", freq="h"))
        quality.append({"series": label, "tier": "无配对QC探索" if label.startswith("FLUX_") else "QC0候选",
                        "historical_season_valid_fraction": float(len(vals)/len(season)),
                        "case_72h_valid_hours": int(event.notna().sum()),
                        "historical_min": float(vals.min()) if len(vals) else np.nan,
                        "historical_q01": float(vals.quantile(.01)) if len(vals) else np.nan,
                        "historical_median": float(vals.median()) if len(vals) else np.nan,
                        "historical_q99": float(vals.quantile(.99)) if len(vals) else np.nan,
                        "historical_max": float(vals.max()) if len(vals) else np.nan})
    OUT.mkdir(parents=True, exist_ok=True)
    windows.to_csv(OUT / "matched_candidate_windows.csv", index=False, encoding="utf-8-sig")
    results.to_csv(OUT / "candidate_results.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(quality).to_csv(OUT / "data_quality.csv", index=False, encoding="utf-8-sig")
    manifest = {"hypothesis": "Are QC-paired station soil wetting, soil temperature and near-surface structure unusual and time-stable before the event?",
                "input": str(INPUT), "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                "variables": metadata, "fixed_depths_m": list(DEPTHS), "shifts_hours": list(SHIFTS),
                "historical_reference": "2021-2025 Aug 26 +/-14 days, same local clock hour, up to 145 windows; overlapping descriptive reference",
                "window_policy": "72h soil means and soil moisture change from preceding 72h, 24h near-surface/flux means; each mean >=90% valid, no imputation",
                "qc": "MET and SOIL paired QC=0; VWC in [0,1], winds nonnegative; FLUX has no paired QC and is diagnostic only",
                "multiple_comparison": "All five depths reported; prespecified 0.1m is primary shallow-soil interpretation, do not select the most extreme depth post hoc",
                "crosscheck": "Four preexisting 0h station candidate case values and percentiles reproduced exactly",
                "limits": "Station is distant from source; FLUX quality and sign/averaging conventions unresolved; descriptive anomaly not causal association"}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(results[results.shift_hours_earlier.eq(0)][["metric", "tier", "case_value", "historical_n", "historical_percentile", "tail_fraction"]].to_string(index=False))
    print("Wrote matched_candidate_windows.csv, candidate_results.csv, data_quality.csv, run_manifest.json")


if __name__ == "__main__":
    main()
