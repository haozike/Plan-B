#!/usr/bin/env python
"""Synthesize already-run Q1 indicators into a provenance-preserving evidence matrix.

Run: python B赛道/代码/问题一/19_factor_evidence_matrix.py
No causal ranking is estimated from one event. AI-assisted draft; team review required.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(__file__).resolve().parents[2]
BASE = B / "处理后数据" / "问题一"
OUT = BASE / "13_五类因素证据矩阵"
INPUTS = {
    "station_case": BASE / "02_案例异常" / "case_anomaly_ranking.csv",
    "source_temp": BASE / "07_源区热力背景" / "event_temperature_summary.csv",
    "source_rain": BASE / "06_源区降水对照" / "event_precip_summary.csv",
    "shortwave": BASE / "09_源区短波辐射核查" / "shortwave_results.csv",
    "candidate": BASE / "11_土壤边界层候选核查" / "candidate_results.csv",
    "spatial": BASE / "08_气象空间稳健性" / "spatial_support_results.csv",
    "dhdt": BASE / "12_源区边界与误差语义核查" / "paired_raster_diagnostics.csv",
}


def one(df: pd.DataFrame, **filters) -> pd.Series:
    selected = df
    for key, value in filters.items():
        selected = selected.loc[selected[key].eq(value)]
    if len(selected) != 1:
        raise ValueError(f"Expected one row for {filters}, got {len(selected)}")
    return selected.iloc[0]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    data = {name: pd.read_csv(path) for name, path in INPUTS.items()}
    rows = []

    def add(group, indicator, table, record, case_key, pct_key, n_key, support, note):
        rows.append({
            "factor_group": group, "indicator": indicator, "source_table": str(INPUTS[table]),
            "spatial_support": support, "case_value": float(record[case_key]),
            "historical_percentile": float(record[pct_key]),
            "historical_window_count": int(record[n_key]), "interpretation": note,
        })

    temp = data["source_temp"]
    for hours in (72, 168):
        record = one(temp, grid_elevation_m=4167.0, window_h=hours, anchor_hour_bjt=9)
        add("气温", f"源区ERA5-Land_{hours}h", "source_temp", record,
            "event_temperature_c", "historical_percentile", "history_windows", "源区附近0.1°格点", "偏暖背景；非坡面实测")
    record = one(data["station_case"], feature="air_temperature_72h")
    add("气温", "塔站2m气温_72h", "station_case", record, "case_value", "historical_percentile",
        "reference_n", "距口岸约65 km塔站", "本站高尾；不能代替源坡")

    sw = data["shortwave"]
    for support, label, spatial in (("cell_4", "源区ERA5向下短波_24h", "源区附近0.25°格点"),
                                    ("station_Rsd", "塔站向下短波_24h", "距口岸约65 km塔站"),
                                    ("station_Rn", "塔站净辐射_24h", "距口岸约65 km塔站")):
        record = one(sw, support=support)
        add("辐射", label, "shortwave", record, "case_Wh_m2", "seasonal_percentile",
            "historical_n", spatial, "水平面短波或本站净量；不推算源坡融冰")

    candidates = data["candidate"]
    for metric, label, group, note in (
        ("soil_vwc_0.1_change72", "塔站0.1m含水量变化_72h", "土壤水分", "显著低尾方向；反对本站临灾增湿，不能代表源坡"),
        ("soil_vwc_0.2_change72", "塔站0.2m含水量变化_72h", "土壤水分", "同向下降；空间代表性不足"),
        ("wind20_mean24", "塔站20m风速_24h", "近地层风与层结", "未见高尾风速"),
        ("inversion_fraction24", "塔站逆温小时比例_24h", "近地层风与层结", "未达高尾；与冰岩崩机制关联未证实"),
    ):
        record = one(candidates, metric=metric, shift_hours_earlier=0)
        add(group, label, "candidate", record, "case_value", "historical_percentile",
            "historical_n", "距口岸约65 km塔站", note)

    rain = data["source_rain"]
    for hours, amount in ((24, 6.5), (72, 22.3)):
        matches = rain.loc[rain.window_h.eq(hours) & np.isclose(rain.event_mm, amount)]
        if len(matches) != 1:
            raise ValueError(f"Expected one source precipitation row: {hours} h, {amount} mm")
        add("降水", f"源区ERA5降水_{hours}h", "source_rain", matches.iloc[0],
            "event_mm", "historical_percentile", "history_windows", "源区附近0.25°格点",
            "低于历史中位数；反对区域性强降水，不排除局地水")

    matrix = pd.DataFrame(rows)
    if len(matrix) != 12 or set(matrix.factor_group) != {"气温", "辐射", "土壤水分", "降水", "近地层风与层结"}:
        raise AssertionError("Unexpected factor matrix dimensions")
    if matrix[["case_value", "historical_percentile", "historical_window_count"]].isna().any().any():
        raise AssertionError("Missing numeric evidence")
    if not matrix.historical_percentile.between(0, 1).all():
        raise AssertionError("Invalid percentile")
    OUT.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(OUT / "factor_evidence_matrix.csv", index=False, encoding="utf-8-sig")
    glacier = data["dhdt"]
    ice = glacier.loc[glacier.support.eq("UNOSAT与RGI6交集")]
    spatial = data["spatial"]
    manifest = {
        "scope": "B赛道问题一；5个预设气象/地气因素群，冰川减薄单列背景",
        "input_sha256": {name: digest(path) for name, path in INPUTS.items()},
        "row_count": len(matrix), "factor_group_count": matrix.factor_group.nunique(),
        "source_temperature_72h_nine_cells_percentile_range": [
            float(spatial.loc[spatial.window_h.eq(72) & spatial.support.str.startswith("cell_") &
                              spatial["product"].str.contains("气温"), "seasonal_percentile"].min()),
            float(spatial.loc[spatial.window_h.eq(72) & spatial.support.str.startswith("cell_") &
                              spatial["product"].str.contains("气温"), "seasonal_percentile"].max()),
        ],
        "rgi6_dhdt_period_count": len(ice),
        "rgi6_dhdt_mean_raw": ice.dhdt_mean_raw.tolist(),
        "rgi6_error_median_raw": ice.error_median_raw.tolist(),
        "decision_rule": "Compare source proximity, direction, spatial and cutoff stability, quality, and mechanism; no composite score or causal top-five claim.",
        "limits": "Overlapping historical windows and neighboring grids are correlated. One event cannot identify causal association. Error raster semantics and exact failure boundary unresolved.",
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(matrix[["factor_group", "indicator", "case_value", "historical_percentile"]].to_string(index=False))
    print("rows", len(matrix), "factor groups", matrix.factor_group.nunique())


if __name__ == "__main__":
    main()
