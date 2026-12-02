#!/usr/bin/env python
"""Question 1: paired four-component station radiation audit and timing sensitivity.

Run: python B赛道/代码/问题一/15_station_radiation_components.py
Uses only 24 h windows where ALL four component QC flags are 0 and values exist.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "处理后数据" / "问题一" / "prepared_hourly.csv"
OUT = ROOT / "处理后数据" / "问题一" / "10_塔站辐射分量"
VARIABLES = [
    ("Rsd", "RADM__Rsd(W/m2)", "RADM__QC_Rsd", 1),
    ("Rsu", "RADM__Rsu(W/m2)", "RADM__QC_rsu", -1),
    ("Rld", "RADM__Rld(W/m2)", "RADM__QC_rld", 1),
    ("Rlu", "RADM__Rlu(W/m2)", "RADM__QC_rlu", -1),
]
SHIFTS = (0, 6, 12, 24)


def load_station() -> pd.DataFrame:
    wanted = ["Timestamp"] + [item for _, value, qc, _ in VARIABLES for item in (value, qc)]
    frame = pd.read_csv(INPUT, usecols=wanted, low_memory=False)
    if set(frame.columns) != set(wanted):
        raise ValueError("Station radiation columns missing")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="raise")
    if frame.Timestamp.duplicated().any():
        raise ValueError("Duplicate timestamp")
    frame = frame.set_index("Timestamp").sort_index()
    qc_good = np.logical_and.reduce([frame[qc].eq(0).to_numpy() for _, _, qc, _ in VARIABLES])
    values = pd.DataFrame(index=frame.index)
    for label, name, _, sign in VARIABLES:
        values[label] = frame[name].where(qc_good) * sign
    values["Rn"] = values[[v[0] for v in VARIABLES]].sum(axis=1, min_count=4)
    return values


def main() -> None:
    frame = load_station()
    rows = []
    for shift in SHIFTS:
        for year in range(2021, 2027):
            for offset in range(-14, 15):
                anchor = pd.Timestamp(year, 8, 26, 9) - pd.Timedelta(hours=shift) + pd.Timedelta(days=offset)
                expected = pd.date_range(anchor - pd.Timedelta(hours=23), anchor, freq="h")
                block = frame.reindex(expected)
                complete = int(block["Rn"].notna().sum()) == 24
                sums = block.sum(axis=0) if complete else pd.Series(np.nan, index=frame.columns)
                rows.append({"shift_hours_earlier": shift, "year": year, "offset_days": offset,
                             "last_hour_label_bjt": anchor.isoformat(), "valid_paired_hours": int(block["Rn"].notna().sum()),
                             **{f"{col}_Wh_m2": float(sums[col]) for col in frame.columns}})
    windows = pd.DataFrame(rows)
    results = []
    components = [v[0] for v in VARIABLES]
    for shift, one in windows.groupby("shift_hours_earlier"):
        case = one[(one.year == 2026) & (one.offset_days == 0)].iloc[0]
        hist = one[(one.year < 2026) & one["Rn_Wh_m2"].notna()]
        if case.valid_paired_hours != 24 or len(hist) < 100:
            raise ValueError(f"Incomplete case/history for shift {shift}")
        for label in components + ["Rn"]:
            column = f"{label}_Wh_m2"
            value = float(case[column])
            ref = hist[column].to_numpy()
            direction = next((v[3] for v in VARIABLES if v[0] == label), 1)
            # 读取时已处理分量符号；上行通量原值的百分位方向相反。
            raw_value = value * direction
            raw_ref = ref * direction
            results.append({"shift_hours_earlier": shift, "component": label,
                            "case_signed_Wh_m2": value, "case_raw_Wh_m2": raw_value,
                            "historical_n": len(hist), "historical_signed_mean_Wh_m2": float(ref.mean()),
                            "signed_anomaly_Wh_m2": value - float(ref.mean()),
                            "favouring_higher_net_percentile": float(((ref < value).sum() + .5*(ref == value).sum())/len(ref)),
                            "raw_high_percentile": float(((raw_ref < raw_value).sum() + .5*(raw_ref == raw_value).sum())/len(ref))})
        selected = [r for r in results if r["shift_hours_earlier"] == shift]
        component_delta = sum(r["signed_anomaly_Wh_m2"] for r in selected if r["component"] != "Rn")
        net_delta = next(r["signed_anomaly_Wh_m2"] for r in selected if r["component"] == "Rn")
        if abs(component_delta - net_delta) > 1e-7:
            raise ValueError(f"Non-additive component anomaly at shift {shift}")
    result = pd.DataFrame(results)
    old = pd.read_csv(ROOT / "处理后数据" / "问题一" / "02_案例异常" / "case_anomaly_ranking.csv")
    prior = old[old.feature.eq("net_radiation_24h")].iloc[0]
    new = result[(result.shift_hours_earlier.eq(0)) & result.component.eq("Rn")].iloc[0]
    if abs(new.case_signed_Wh_m2 - prior.case_value) > 1e-6 or abs(new.favouring_higher_net_percentile - prior.historical_percentile) > 1e-9:
        raise ValueError("24 h station net radiation disagrees with previous audit")
    OUT.mkdir(parents=True, exist_ok=True)
    windows.to_csv(OUT / "matched_component_windows.csv", index=False, encoding="utf-8-sig")
    result.to_csv(OUT / "component_results.csv", index=False, encoding="utf-8-sig")
    manifest = {"hypothesis": "Which station radiation component contributes to the net anomaly, and is the signal stable to earlier pre-impact cutoffs?",
                "input": str(INPUT), "input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                "net_convention": "Rn = Rsd - Rsu + Rld - Rlu; header sign convention assumed, independent sensor manual not yet checked",
                "qc": "All four component QC=0 for every hour of each 24h window; no interpolation",
                "case_last_hour_bjt": "2026-08-26 09:00, then 6/12/24 hours earlier",
                "historical_reference": "2021-2025, each corresponding date +/-14 days, same shifted clock hour; 145 candidate windows, paired complete windows only",
                "anomaly": "Case minus arithmetic mean of the common paired historical windows; signed component anomalies add exactly to net anomaly",
                "limits": "Station ~65 km from source; component energy fluxes do not alone measure glacier melt; overlapping historical windows dependent; descriptive ranks only"}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
