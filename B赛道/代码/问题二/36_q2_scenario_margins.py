"""Compare dimension-matched physical scenario margins for Problem 2.

Run: python B赛道/代码/问题二/36_q2_scenario_margins.py
These are retrospective scenario comparisons, not calibrated event probabilities.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "处理后数据" / "问题二"
END = pd.Timestamp("2026-08-26 10:00:00")


def read(name: str) -> dict:
    return json.loads((OUT / name).read_text(encoding="utf-8"))


def main() -> None:
    frame = pd.read_csv(OUT / "再分析格点小时数据.csv")
    rain = frame[(frame["product"] == "ERA5_precip_9grid") &
                 (frame["variable"] == "precipitation")].copy()
    rain["time"] = pd.to_datetime(rain["time_start_bjt"])
# 此字段名沿用预处理结果；Open-Meteo降水时间实际指前一小时末。
    rain = rain[(rain["time"] > END - pd.Timedelta(hours=24)) & (rain["time"] <= END)]
    grid = rain.groupby("grid_id").agg(n=("value", "count"),
                                        total_24h_mm=("value", "sum"),
                                        max_1h_mm_h=("value", "max")).reset_index()
    if len(grid) != 9 or not grid["n"].eq(24).all():
        raise ValueError("Expected nine complete 24-hour rain grids")
    group = read("组员阈值参数复核.json")
    thresholds = {
        "低参数情景": group["rain_intensity_scenario_range_mm_h"][0],
        "中心参数情景": group["rain_central_scenario_mm_h"],
        "高参数情景": group["rain_intensity_scenario_range_mm_h"][1],
    }
    for name, threshold in thresholds.items():
        grid[f"{name}_雨强比"] = (grid["max_1h_mm_h"] / threshold).round(3)
    grid.to_csv(OUT / "论文表_问题二水力情景九格比值.csv", index=False, encoding="utf-8-sig")
    center = grid.loc[grid["grid_id"].eq("28.250000_85.500000")].iloc[0]
    tpcsm = read("TPCSM事件前降水窗口.json")["places"]["UNOSAT_source_centroid"]

    pdd = read("问题二近源正积温交叉检查.json")["rows"]
    energy = group["pdd_scenario_threshold_C_day"]
    pdd_rows = []
    for row in pdd:
        if row["窗口小时"] != 504:
            continue
        pdd_rows.append({
            "数据源": row["数据源"],
            "递减率_C每km": row["递减率_C每km"],
            "目标高度_m": 5000,
            "21d正积温_C天": row["5000m正积温_C天"],
            "能量参数情景_C天": round(energy, 3),
            "21d热力比值": round(row["5000m正积温_C天"] / energy, 3),
        })
    with (OUT / "论文表_问题二热力情景比值.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(pdd_rows[0]))
        writer.writeheader()
        writer.writerows(pdd_rows)
    summary = {
        "analysis_cutoff_bjt": str(END),
        "rain_hour_label": "end of preceding hour",
        "rain_24h_center_max_1h_mm_h": float(center["max_1h_mm_h"]),
        "rain_24h_nine_grid_max_1h_range_mm_h": [float(grid["max_1h_mm_h"].min()),
                                                float(grid["max_1h_mm_h"].max())],
        "hydraulic_scenario_thresholds_mm_h": thresholds,
        "rain_center_ratio_to_central_threshold": round(float(center["max_1h_mm_h"] /
                                                             thresholds["中心参数情景"]), 3),
        "tpcsm_near_source_max_1h_mm_h": round(tpcsm["prior_24h_max_hour_mm"], 3),
        "tpcsm_near_source_ratio_to_central_threshold": round(
            tpcsm["prior_24h_max_hour_mm"] / thresholds["中心参数情景"], 3),
        "rain_nine_grid_count_above_low_scenario": int(grid["max_1h_mm_h"].ge(thresholds["低参数情景"]).sum()),
        "rain_nine_grid_count_above_central_scenario": int(grid["max_1h_mm_h"].ge(thresholds["中心参数情景"]).sum()),
        "thermal_scenario_threshold_C_day": energy,
        "thermal_21d_rows": pdd_rows,
        "interpretation": "Rain compares regional reanalysis hourly intensity with assumed channel-entrainment scenarios. Thermal PDD compares air-temperature proxies with an assumed energy scenario. Neither is a fitted event-onset threshold.",
    }
    (OUT / "问题二物理情景比值.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "thermal_21d_rows"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
