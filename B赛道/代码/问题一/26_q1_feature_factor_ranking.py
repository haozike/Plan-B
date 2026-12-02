#!/usr/bin/env python
"""Rebuild the question-1 five *observational feature* evidence table.

This is a declared, single-event evidence order, not a trained correlation or
causal ranking. Existing source-specific analyses remain the source of numbers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

B = Path(__file__).resolve().parents[2]
BASE = B / "处理后数据" / "问题一"
OUT = BASE / "19_正式五特征排序"
INPUTS = {
    "station": BASE / "02_案例异常" / "case_anomaly_ranking.csv",
    "temperature": BASE / "07_源区热力背景" / "event_temperature_summary.csv",
    "shortwave": BASE / "09_源区短波辐射核查" / "shortwave_results.csv",
    "precipitation": BASE / "06_源区降水对照" / "event_precip_summary.csv",
    "soil_boundary_flux": BASE / "11_土壤边界层候选核查" / "candidate_results.csv",
}


def row(frame: pd.DataFrame, **filters) -> pd.Series:
    selected = frame
    for column, value in filters.items():
        selected = selected.loc[selected[column].eq(value)]
    if len(selected) != 1:
        raise ValueError(f"Expected one row for {filters}, got {len(selected)}")
    return selected.iloc[0]


def pc(value: float) -> str:
    return f"{100 * value:.2f}"


def main() -> None:
    d = {key: pd.read_csv(path) for key, path in INPUTS.items()}
    station_t = row(d["station"], feature="air_temperature_72h")
    station_r = row(d["station"], feature="net_radiation_24h")
    station_p = row(d["station"], feature="station_precipitation_72h")
    station_w = row(d["station"], feature="wind_speed_24h")
    source_t = row(d["temperature"], grid_elevation_m=4167.0, window_h=168, anchor_hour_bjt=9)
    source_r = row(d["shortwave"], support="cell_4")
    spatial_r = d["shortwave"].loc[~d["shortwave"].support.str.startswith("cell_") &
                                  ~d["shortwave"].support.str.startswith("station_")]
    if len(spatial_r) != 1:
        raise ValueError("Expected exactly one nine-cell mean row")
    spatial_r = spatial_r.iloc[0]
    station_rsd = row(d["shortwave"], support="station_Rsd")
    source_precip = d["precipitation"]
    source_p24 = source_precip.loc[source_precip.window_h.eq(24) &
                                     source_precip.event_mm.sub(6.5).abs().lt(0.001)]
    source_p72 = source_precip.loc[source_precip.window_h.eq(72) &
                                     source_precip.event_mm.sub(22.3).abs().lt(0.001)]
    if len(source_p24) != 1 or len(source_p72) != 1:
        raise ValueError("Expected one source precipitation row per window")
    source_p24, source_p72 = source_p24.iloc[0], source_p72.iloc[0]
    c = d["soil_boundary_flux"]
    get = lambda metric: row(c, metric=metric, shift_hours_earlier=0)
    soil_01 = get("soil_vwc_0.1_change72")
    soil_02 = get("soil_vwc_0.2_change72")
    inv = get("inversion_fraction24")
    grad = get("temp_gradient_mean24")
    flux_metrics = [get(f"flux_{x}_mean24") for x in ("H", "LE", "USTAR", "TKE")]
    assert int(source_t.history_windows) == 145
    assert int(source_p24.history_windows) == int(source_p72.history_windows) == 145
    assert all(int(x.case_valid_hours) == 24 for x in flux_metrics)
    factors = [
        (1, "灾前气温热力背景", "正向候选背景", "附件1 MET QC=0 + 源区邻近ERA5-Land可复算",
         f"塔站72 h {station_t.case_value:.2f} °C，第{pc(station_t.historical_percentile)}百分位；源区邻近7 d {source_t.event_temperature_c:.2f} °C，第{pc(source_t.historical_percentile)}百分位",
         "塔站与源坡海拔、空间位置不同；不等于融冰量"),
        (2, "向下短波辐射", "正向候选背景", "附件1 RADM QC=0 + 源区邻近ERA5可复算",
         f"塔站24 h向下短波第{pc(station_rsd.seasonal_percentile)}百分位；源区中心格第{pc(source_r.seasonal_percentile)}、九格均值第{pc(spatial_r.seasonal_percentile)}百分位",
         "九格位置敏感；与气温共变；非坡面净能量"),
        (3, "区域降水", "负向：区域强降雨缺证", "附件1 MET无配对QC + 源区邻近ERA5可复算",
         f"源区邻近24/72 h降水第{pc(source_p24.historical_percentile)}/{pc(source_p72.historical_percentile)}百分位；塔站72 h {station_p.case_value:.0f} mm",
         "粗网格难识别局地雨；不排除河水、融水或沟道饱水物"),
        (4, "浅层土壤含水量变化", "负向：本站变干", "附件1 SOIL QC=0可复算",
         f"塔站0.1 m前后72 h变化第{pc(soil_01.historical_percentile)}、0.2 m第{pc(soil_02.historical_percentile)}百分位",
         "均值不等于干旱；塔站约65 km外，不代表源坡水分"),
        (5, "近地层风与层结", "弱：无一致强异常", "附件1 MET QC=0；FLUX仅探索性",
         f"20 m风速24 h第{pc(station_w.historical_percentile)}百分位；逆温2/24 h、第{pc(inv.historical_percentile)}百分位；20-2 m温差{grad.case_value:.3f} °C",
         "仅塔站两层代理；FLUX无配对QC和足迹核准，不能给源坡边界层高度"),
    ]
    columns = ["rank", "feature_factor", "association_direction", "evidence_grade_source", "case_and_reference", "main_limit"]
    result = pd.DataFrame(factors, columns=columns)
    flux = pd.DataFrame([
        {"metric": label, "case_mean24": float(x.case_value), "unit": unit,
         "case_valid_hours": int(x.case_valid_hours), "historical_valid_windows": int(x.historical_n),
         "historical_percentile": float(x.historical_percentile), "paired_qc": "no"}
        for label, unit, x in zip(("H", "LE", "USTAR", "TKE"),
                                  ("W/m2", "W/m2", "m/s", "m2/s2"), flux_metrics)
    ])
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "five_feature_factors.csv", index=False, encoding="utf-8-sig")
    flux.to_csv(OUT / "flux_diagnostics.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "ranking_type": "One-event ordered evidence synthesis of five MET/RADM/SOIL/FLUX-related feature groups; not a statistical association coefficient or causal effect",
        "ordering_rule": ["source-region relevance and observed signal", "QC/coverage and spatial representativeness", "direction/magnitude against same-season history", "anchor and spatial sensitivity", "physical interpretability"],
        "tie_policy": "No arbitrary numeric weights; shortwave below temperature for spatial instability and thermal co-variation; negative or weak groups retained to answer five-feature requirement, not labelled triggers",
        "main_station_last_hour_label_bjt": "2026-08-26 09:00",
        "main_station_last_interval_end_bjt": "2026-08-26 10:00",
        "input_sha256": {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in INPUTS.items()},
        "limits": "Single event; 145 overlapping seasonal windows are descriptive; source slope and channel process are separate mechanism constraints, not ranked observational features",
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Wrote five feature rows and four FLUX diagnostic rows")


if __name__ == "__main__":
    main()
