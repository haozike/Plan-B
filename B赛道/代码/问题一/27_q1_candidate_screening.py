#!/usr/bin/env python
"""Contest-facing Q1 candidate pool, explicit lexicographic ranking and year holdout.

No disaster/non-disaster labels exist: ranks are observational evidence priorities,
not correlations with disaster incidence. Uses archived hourly-window products only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(__file__).resolve().parents[2]
BASE = B / "处理后数据" / "问题一"
OUT = BASE / "20_候选池与逐年留一"
PATHS = {
    "station": BASE / "02_案例异常" / "matched_windows.csv",
    "temperature": BASE / "07_源区热力背景" / "matched_temperature_windows.csv",
    "shortwave": BASE / "09_源区短波辐射核查" / "matched_shortwave_windows.csv",
    "precipitation": BASE / "06_源区降水对照" / "matched_precip_windows.csv",
    "expanded": BASE / "11_土壤边界层候选核查" / "matched_candidate_windows.csv",
}


def percentile(x: float, ref: pd.Series) -> float:
    a = ref.dropna().to_numpy(dtype=float)
    if not np.isfinite(x) or len(a) < 20:
        return np.nan
    return float(((a < x).sum() + .5 * (a == x).sum()) / len(a))


def main() -> None:
    d = {k: pd.read_csv(v) for k, v in PATHS.items()}
    src = d["precipitation"].location.drop_duplicates().iloc[0]
    t_source = d["temperature"].location.drop_duplicates().iloc[0]
    definitions = [
        ("气温", "temperature", (d["temperature"].location.eq(t_source) & d["temperature"].window_h.eq(168) & d["temperature"].anchor_hour_bjt.eq(9)), "temperature_c", 3, "MET QC0及源区邻近格点"),
        ("向下短波", "shortwave", d["shortwave"].support.eq("cell_4"), "value_Wh_m2", 3, "RADM QC0及源区邻近格点"),
        ("区域降水", "precipitation", d["precipitation"].location.eq(src) & d["precipitation"].window_h.eq(72), "precipitation_mm", 2, "MET无配对QC；源区邻近格点"),
        ("浅层土壤水分变化", "expanded", d["expanded"].metric.eq("soil_vwc_0.1_change72") & d["expanded"].shift_hours_earlier.eq(0), "value", 1, "SOIL QC0；仅塔站"),
        ("近地层层结", "expanded", d["expanded"].metric.eq("inversion_fraction24") & d["expanded"].shift_hours_earlier.eq(0), "value", 1, "MET QC0；仅塔站"),
        ("相对湿度", "station", d["station"].feature.eq("relative_humidity_24h"), "value", 1, "MET QC0；仅塔站"),
        ("浅层土壤水分均值", "expanded", d["expanded"].metric.eq("soil_vwc_0.1_mean72") & d["expanded"].shift_hours_earlier.eq(0), "value", 1, "SOIL QC0；仅塔站"),
        ("浅层土温", "expanded", d["expanded"].metric.eq("soil_temp_0.1_mean72") & d["expanded"].shift_hours_earlier.eq(0), "value", 1, "SOIL QC0；仅塔站"),
        ("湍流热通量", "expanded", d["expanded"].metric.eq("flux_LE_mean24") & d["expanded"].shift_hours_earlier.eq(0), "value", 0, "FLUX无配对QC；仅塔站"),
        ("湍流动力量", "expanded", d["expanded"].metric.eq("flux_USTAR_mean24") & d["expanded"].shift_hours_earlier.eq(0), "value", 0, "FLUX无配对QC；仅塔站"),
    ]
    rows, holds = [], []
    for name, key, mask, value_col, tier, source in definitions:
        sub = d[key].loc[mask].copy()
        counts = sub.year.value_counts().to_dict()
        if any(counts.get(y) != 29 for y in range(2021, 2026)) or counts.get(2026) not in (1, 29):
            raise ValueError(f"Unexpected seasonal window count: {name} {len(sub)}")
        if "offset_days" not in sub:
            sub["offset_days"] = (pd.to_datetime(sub.anchor).dt.dayofyear -
                                  pd.to_datetime(sub.anchor).dt.year.map(lambda y: pd.Timestamp(y, 8, 26).dayofyear))
        case = sub.loc[sub.year.eq(2026) & sub.offset_days.eq(0), value_col]
        if len(case) != 1:
            raise ValueError(f"Missing unique event case: {name}")
        x = float(case.iloc[0]); hist = sub[sub.year.lt(2026)]
        q = percentile(x, hist[value_col]); omitted = []
        for omitted_year in range(2021, 2026):
            ref = hist[hist.year.ne(omitted_year)][value_col]
            oq = percentile(x, ref); omitted.append(oq)
            holds.append({"factor": name, "check": "2026_case_omit_reference_year", "year": omitted_year,
                          "historical_n": int(ref.notna().sum()), "percentile": oq})
            fake = hist[(hist.year.eq(omitted_year)) & hist.offset_days.eq(0)][value_col]
            if len(fake) == 1 and pd.notna(fake.iloc[0]):
                fq = percentile(float(fake.iloc[0]), ref)
                holds.append({"factor": name, "check": "historical_Aug26_pseudo_event", "year": omitted_year,
                              "historical_n": int(ref.notna().sum()), "percentile": fq})
        if not all(np.isfinite(omitted)):
            raise ValueError(f"Insufficient holdout reference: {name}")
        strength = min(abs(v - .5) for v in omitted)
        rows.append({"factor": name, "source_quality_tier": tier, "source_quality": source,
                     "primary_case_value": x, "reference_n": int(hist[value_col].notna().sum()),
                     "main_percentile": q, "omit_one_year_percentile_min": min(omitted),
                     "omit_one_year_percentile_max": max(omitted), "conservative_deviation_from_median": strength})
    out = pd.DataFrame(rows).sort_values(["source_quality_tier", "conservative_deviation_from_median", "factor"],
                                         ascending=[False, False, True]).reset_index(drop=True)
    out.insert(0, "evidence_priority", np.arange(1, len(out)+1))
    out["in_top_five"] = out.evidence_priority.le(5)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "full_candidate_pool.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(holds).to_csv(OUT / "year_holdout.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "scope": "Ten nonredundant prespecified physical feature groups; shallow soil represented by 0.1m rather than selecting best of five depths; FLUX represented by LE and USTAR but H/TKE diagnostics remain in prior table",
        "ranking_rule": "Sort by source_quality_tier descending: 3=station QC0 plus independently recomputed source-near grid; 2=source-near grid plus station without paired QC; 1=station QC0 only; 0=station FLUX without paired QC. Within tier sort by minimum absolute distance from 0.5 of 2026 percentile after omitting each of five reference years; lexical tie break. This is evidence priority, not disaster correlation.",
        "percentile": "midrank ties; 2021-2025 Aug26 +/-14d same-clock 145 overlapping windows; omit-one-year leaves 116 overlapping windows; five historical Aug26 pseudo-events only diagnostic, not a significance calibration",
        "thresholds": "90th/10th percentile is a descriptive high/low screening flag; 95th/5th is a stronger anomaly flag; neither is a p-value or hazard threshold",
        "input_sha256": {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in PATHS.items()},
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(out[["evidence_priority", "factor", "source_quality_tier", "main_percentile", "conservative_deviation_from_median"]]
          .to_string(index=False).encode("ascii", "backslashreplace").decode("ascii"))


if __name__ == "__main__":
    main()
