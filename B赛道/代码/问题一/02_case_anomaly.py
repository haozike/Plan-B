#!/usr/bin/env python
"""Question 1: reproducible pre-impact case anomalies, not disaster causality.

Run from any directory: python B赛道/代码/问题一/02_case_anomaly.py
Uses only pandas and numpy. AI assistance was used to draft this analysis code;
the team must verify methods, results, and competition disclosure.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


B_ROOT = Path(__file__).resolve().parents[2]
INPUT = B_ROOT / "处理后数据" / "问题一" / "prepared_hourly.csv"
OUT = B_ROOT / "处理后数据" / "问题一" / "02_案例异常"
EVENT_ANCHOR = pd.Timestamp("2026-08-26 09:00:00")
HIST_YEARS = range(2021, 2026)
# 锚点对应最后一个完整小时区间，即[09:00, 10:00)。
# 历史锚点取前后14天内相同的本地时刻。
ANCHOR_DAY_OFFSETS = range(-14, 15)

FEATURES = {
    "air_temperature_72h": {"label": "2m气温72小时均值", "unit": "°C", "hours": 72, "kind": "mean", "column": "MET__Ta_2m(degree C)", "tail": "high", "evidence": "paired_qc_0"},
    "temperature_gradient_24h": {"label": "20m与2m温差24小时均值", "unit": "°C", "hours": 24, "kind": "mean", "column": "temperature_gradient", "tail": "two_sided", "evidence": "paired_qc_0"},
    "wind_speed_24h": {"label": "20m风速24小时均值", "unit": "m/s", "hours": 24, "kind": "mean", "column": "MET__WS_20m(m/s)", "tail": "high", "evidence": "paired_qc_0"},
    "relative_humidity_24h": {"label": "2m相对湿度24小时均值", "unit": "%", "hours": 24, "kind": "mean", "column": "MET__RH_2m(%)", "tail": "high", "evidence": "paired_qc_0"},
    "net_radiation_24h": {"label": "净辐射24小时积分", "unit": "Wh/m²", "hours": 24, "kind": "sum", "column": "net_radiation", "tail": "high", "evidence": "paired_qc_0"},
    "soil_temperature_72h": {"label": "0.1m土温72小时均值", "unit": "°C", "hours": 72, "kind": "mean", "column": "SOIL__soilT_0.1m(degree C)", "tail": "high", "evidence": "paired_qc_0"},
    "soil_moisture_72h": {"label": "0.1m体积含水量72小时均值", "unit": "m³/m³", "hours": 72, "kind": "mean", "column": "SOIL__VWC_0.1m(m3/m3)", "tail": "high", "evidence": "paired_qc_0"},
    "station_precipitation_72h": {"label": "站点降水72小时累计", "unit": "mm", "hours": 72, "kind": "sum", "column": "MET__Precip(mm)", "tail": "high", "evidence": "no_paired_qc"},
}


def read_and_filter() -> pd.DataFrame:
    if not INPUT.is_file():
        raise FileNotFoundError(f"Run preprocess_problem1.py first: {INPUT}")
    needed = {"Timestamp", "MET__QC_Ta_2m", "MET__QC_Ta_20m", "MET__QC_WS_20m", "MET__QC_RH_2m", "SOIL__QC_soilT_0.1m", "SOIL__QC_VWC_0.1m", "RADM__QC_Rsd", "RADM__QC_rsu", "RADM__QC_rld", "RADM__QC_rlu"}
    needed.update(x["column"] for x in FEATURES.values() if x["column"] not in {"temperature_gradient", "net_radiation"})
    needed.update({"MET__Ta_20m(degree C)", "RADM__Rsd(W/m2)", "RADM__Rsu(W/m2)", "RADM__Rld(W/m2)", "RADM__Rlu(W/m2)"})
    df = pd.read_csv(INPUT, usecols=lambda c: c in needed, low_memory=False)
    missing = needed.difference(df.columns)
    if missing:
        raise KeyError(f"Missing input columns: {sorted(missing)}")
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="raise")
    if df["Timestamp"].duplicated().any():
        raise ValueError("Duplicate timestamp in prepared hourly table")
    df = df.set_index("Timestamp").sort_index()
    if not df.index.is_monotonic_increasing:
        raise ValueError("Timestamp is not sorted")
# 配对变量仅使用质量标记为正确的观测。
    pairs = {
        "MET__Ta_2m(degree C)": "MET__QC_Ta_2m",
        "MET__Ta_20m(degree C)": "MET__QC_Ta_20m",
        "MET__WS_20m(m/s)": "MET__QC_WS_20m",
        "MET__RH_2m(%)": "MET__QC_RH_2m",
        "SOIL__soilT_0.1m(degree C)": "SOIL__QC_soilT_0.1m",
        "SOIL__VWC_0.1m(m3/m3)": "SOIL__QC_VWC_0.1m",
        "RADM__Rsd(W/m2)": "RADM__QC_Rsd",
        "RADM__Rsu(W/m2)": "RADM__QC_rsu",
        "RADM__Rld(W/m2)": "RADM__QC_rld",
        "RADM__Rlu(W/m2)": "RADM__QC_rlu",
    }
    for value_col, qc_col in pairs.items():
        df[value_col] = df[value_col].where(df[qc_col].eq(0))
# 只检查物理范围，不截断有效极值。
    df["MET__RH_2m(%)"] = df["MET__RH_2m(%)"].where(df["MET__RH_2m(%)"].between(0, 100))
    df["MET__WS_20m(m/s)"] = df["MET__WS_20m(m/s)"].where(df["MET__WS_20m(m/s)"].ge(0))
    df["SOIL__VWC_0.1m(m3/m3)"] = df["SOIL__VWC_0.1m(m3/m3)"].where(df["SOIL__VWC_0.1m(m3/m3)"].between(0, 1))
    df["MET__Precip(mm)"] = df["MET__Precip(mm)"].where(df["MET__Precip(mm)"].ge(0))
    df["temperature_gradient"] = df["MET__Ta_20m(degree C)"] - df["MET__Ta_2m(degree C)"]
# 按表头解释上下行符号；物理解释前须核对仪器约定。
    rad = ["RADM__Rsd(W/m2)", "RADM__Rsu(W/m2)", "RADM__Rld(W/m2)", "RADM__Rlu(W/m2)"]
    df["net_radiation"] = df[rad[0]] - df[rad[1]] + df[rad[2]] - df[rad[3]]
    return df


def window_value(df: pd.DataFrame, anchor: pd.Timestamp, cfg: dict) -> tuple[float, int]:
    hours = cfg["hours"]
    expected = pd.date_range(anchor - pd.Timedelta(hours=hours - 1), anchor, freq="h")
    observations = df[cfg["column"]].reindex(expected)
    valid = int(observations.notna().sum())
    required = hours if cfg["kind"] == "sum" else int(np.ceil(0.9 * hours))
    if valid < required:
        return np.nan, valid
    return float(observations.sum() if cfg["kind"] == "sum" else observations.mean()), valid


def make_anchors(target_anchor: pd.Timestamp) -> list[pd.Timestamp]:
    anchors = [target_anchor]
    for year in HIST_YEARS:
        center = target_anchor.replace(year=year)
        anchors.extend(center + pd.Timedelta(days=i) for i in ANCHOR_DAY_OFFSETS)
    return anchors


def score(case: float, ref: pd.Series, tail: str) -> dict:
    ref = ref.dropna()
    n = len(ref)
    if not np.isfinite(case) or n < 30:
        return {"reference_n": n, "historical_percentile": np.nan, "tail_fraction": np.nan, "reference_median": np.nan, "reference_q10": np.nan, "reference_q90": np.nan}
    percentile = (int((ref < case).sum()) + 0.5 * int((ref == case).sum())) / n
    if tail == "high":
        tail_fraction = (int((ref >= case).sum()) + 1) / (n + 1)
    else:
        dev = abs(case - ref.median())
        tail_fraction = (int(((ref - ref.median()).abs() >= dev).sum()) + 1) / (n + 1)
    return {"reference_n": n, "historical_percentile": percentile, "tail_fraction": tail_fraction, "reference_median": float(ref.median()), "reference_q10": float(ref.quantile(.1)), "reference_q90": float(ref.quantile(.9))}


def main() -> None:
    df = read_and_filter()
    rows = []
    for anchor in make_anchors(EVENT_ANCHOR):
        for name, cfg in FEATURES.items():
            value, valid = window_value(df, anchor, cfg)
            rows.append({"anchor": anchor, "year": anchor.year, "feature": name, "value": value, "valid_hours": valid, "required_hours": cfg["hours"] if cfg["kind"] == "sum" else int(np.ceil(.9 * cfg["hours"]))})
    windows = pd.DataFrame(rows)
    results = []
    for name, cfg in FEATURES.items():
        one = windows[windows.feature.eq(name)]
        case = one.loc[one.anchor.eq(EVENT_ANCHOR)].iloc[0]
        ref = one.loc[one.year.isin(HIST_YEARS), "value"]
        rec = {"feature": name, "label": cfg["label"], "unit": cfg["unit"], "window_hours": cfg["hours"], "tail": cfg["tail"], "evidence": cfg["evidence"], "case_value": case.value, "case_valid_hours": int(case.valid_hours), "reference_valid_windows": int(ref.notna().sum()), **score(case.value, ref, cfg["tail"])}
# 用假事件年份检查历史参照是否夸大稀有性。
        placebo_ref = one.loc[one.year.isin(range(2021, 2025)), "value"]
        placebo_cases = one.loc[one.year.eq(2025), ["anchor", "value"]]
        pvals = [score(x.value, placebo_ref, cfg["tail"])["tail_fraction"] for x in placebo_cases.itertuples()]
        pvals = pd.Series(pvals).dropna()
        rec["placebo_2025_n"] = len(pvals)
        rec["placebo_2025_fraction_tail_le_0_05"] = float(pvals.le(.05).mean()) if len(pvals) else np.nan
        results.append(rec)
    result = pd.DataFrame(results).sort_values(["tail_fraction", "feature"], na_position="last").reset_index(drop=True)
    result.insert(0, "anomaly_priority", np.arange(1, len(result) + 1))
    sensitivity_rows = []
    for shift_hours in (0, 6, 12, 24):
        target = EVENT_ANCHOR - pd.Timedelta(hours=shift_hours)
        anchors = make_anchors(target)
        for name, cfg in FEATURES.items():
            values = [window_value(df, anchor, cfg)[0] for anchor in anchors]
            stats = score(values[0], pd.Series(values[1:]), cfg["tail"])
            sensitivity_rows.append({"shift_hours_earlier": shift_hours, "last_hour_label": str(target), "feature": name, "case_value": values[0], "reference_n": stats["reference_n"], "tail_fraction": stats["tail_fraction"]})
    sensitivity = pd.DataFrame(sensitivity_rows)
    sensitivity["anomaly_priority_at_shift"] = sensitivity.groupby("shift_hours_earlier")["tail_fraction"].rank(method="min", na_option="bottom").astype(int)
# 单事件且站点距受灾区约65公里，此处不定最终前五。
    OUT.mkdir(parents=True, exist_ok=True)
    windows.to_csv(OUT / "matched_windows.csv", index=False, encoding="utf-8-sig")
    result.to_csv(OUT / "case_anomaly_ranking.csv", index=False, encoding="utf-8-sig")
    sensitivity.to_csv(OUT / "anchor_sensitivity.csv", index=False, encoding="utf-8-sig")
    meta = {"hypothesis": "Fixed pre-impact station features may be unusual relative to matched historical seasonal windows", "event_anchor_beijing_time": str(EVENT_ANCHOR), "last_observation_interval": "2026-08-26 09:00–10:00 Beijing time", "historical_years": list(HIST_YEARS), "historical_day_offsets": [min(ANCHOR_DAY_OFFSETS), max(ANCHOR_DAY_OFFSETS)], "placebo_year": 2025, "placebo_reference_years": [2021, 2022, 2023, 2024], "qc_policy": "paired variable QC=0 only; station precipitation has no paired QC", "missing_policy": "sum requires all hours; mean requires >=90% hours; no interpolation", "radiation_assumption": "Rsd/Rld downward and Rsu/Rlu upward by conventional header meaning; original sensor sign convention has not been independently checked", "interpretation": "Exploratory station anomaly priority, not disaster association, causal attribution, trigger threshold, or source-area weather"}
    (OUT / "run_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    console_cols = ["anomaly_priority", "feature", "case_value", "case_valid_hours", "reference_n", "historical_percentile", "tail_fraction", "placebo_2025_fraction_tail_le_0_05"]
    print(result[console_cols].to_string(index=False, float_format=lambda x: f"{x:.4g}"))
    print("Wrote matched_windows.csv, case_anomaly_ranking.csv, anchor_sensitivity.csv, run_manifest.json")


if __name__ == "__main__":
    main()
