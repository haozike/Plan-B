"""问题二：把已运行的案例证据整理为可审计的筛查状态（非灾害概率）。

运行：python B赛道/代码/问题二/26_scenario_evidence_model.py
不依赖第三方包；只读取前序实验 JSON，不重新拟合或用事件结果调参。
"""
from __future__ import annotations

import json
import hashlib
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "B赛道" / "处理后数据" / "问题二"
OUT = DATA / "分机制证据筛查_阈值敏感性.json"
CUTOFF = datetime.fromisoformat("2026-08-26T10:00:00+08:00")
QUANTILES = (80, 90, 95)


def read(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def main() -> None:
    static = read("静态条件基线_运行结果.json")
    hydro = read("HydroRIVERS源区口岸拓扑核验.json")
    rain = read("ERA5近源灾前降水同季节背景.json")
    thermal = read("事件前水热证据对齐.json")
    seismic = read("KKN波形覆盖与幅值审计.json")

    static_rank = static["baseline"]["source_median_percentile_vs_matched_background"]
    rain_rows = {row["hours"]: row for row in rain["rows"]}
    temp = next(row for row in thermal["era5land_source_2m_temperature"] if row["window_h"] == 72)
    rad = next(row for row in thermal["shortwave_24h"] if row["support"] == "cell_4")
    temp_rank = 100 * temp["historical_percentile"]
    rad_rank = 100 * rad["seasonal_percentile"]
    hydro_path = hydro["best_connected_candidate_by_endpoint_offset"]
    assert hydro_path["path_reaches"] == len(hydro_path["reach_ids"])
    assert hydro_path["source_reach"] == hydro_path["reach_ids"][0]
    assert hydro_path["port_reach"] == hydro_path["reach_ids"][-1]
    assert rain["event_end_bjt"] == CUTOFF.strftime("%Y-%m-%d %H:%M:%S")
    assert thermal["analysis_cutoff_bjt"] == CUTOFF.strftime("%Y-%m-%d %H:%M:%S")
    kkn_peak = seismic["top_minutes_by_std"][0]["minute_start_bjt"]
    assert datetime.fromisoformat(kkn_peak) > CUTOFF

    sensitivity = []
    for q in QUANTILES:
        sensitivity.append({
            "screening_percentile": q,
            "retrospective_static_source_rank_ge_q": static_rank >= q,
            "regional_rain_6h_or_24h_ge_q": any(
                rain_rows[h]["event_midrank_percentile"] >= q for h in (6, 24)
            ),
            "near_source_temperature_72h_ge_q": temp_rank >= q,
            "near_source_shortwave_24h_ge_q": rad_rank >= q,
            "heat_any_proxy_ge_q": temp_rank >= q or rad_rank >= q,
            "operational_trigger_status_at_cutoff": "未知",
        })

    result = {
        "hypothesis": "Separating mechanisms and data availability prevents descriptive ranks from becoming an uncalibrated trigger probability",
        "analysis_cutoff_bjt": CUTOFF.isoformat(),
        "screening_quantiles_are_hazard_thresholds": False,
        "not_a_predictive_validation": True,
        "no_event_labels_or_verified_non_events": True,
        "evidence": {
            "static_retrospective": {
                "source_median_percentile_vs_elevation_matched_background": static_rank,
                "hydrorivers_connected_source_to_port": hydro["connected_candidate_count"] > 0,
                "best_path_reach_count": hydro_path["path_reaches"],
                "best_path_reach_length_sum_km": hydro_path["path_length_km_sum"],
                "prospective_availability": "未知：DEM原始获取时间未核实，源区轮廓为事后制图",
            },
            "regional_rain_pre_cutoff": {
                "era5_6h_mm": rain_rows[6]["event_mm"],
                "era5_6h_same_season_percentile": rain_rows[6]["event_midrank_percentile"],
                "era5_24h_mm": rain_rows[24]["event_mm"],
                "era5_24h_same_season_percentile": rain_rows[24]["event_midrank_percentile"],
                "local_source_rain": "未知：无源区实测降雨，区域格点不排除局地降雨",
            },
            "thermal_background_pre_cutoff": {
                "era5land_source_72h_mean_2m_temperature_c": temp["event_temperature_c"],
                "same_season_percentile": temp_rank,
                "era5land_source_24h_shortwave_Wh_m2": rad["case_Wh_m2"],
                "shortwave_same_season_percentile": rad_rank,
                "ice_melt_or_water_pressure": "未知：近地气温和辐射不可直接换算冰融水量或孔压",
            },
            "event_detection_after_cutoff": {
                "kkn_max_std_minute_bjt": kkn_peak,
                "usable_as_10am_predictor": False,
                "attribution": "单台站波形异常，不能独立确定灾种或源区时刻",
            },
        },
        "quantile_sensitivity": sensitivity,
        "overall_at_10am": "未能校准或判定触发：缺源区实时降雨/融水/孔压与多事件标签；静态得分仅事后案例解释",
        "reproducibility": {
            "random_seed": None,
            "model_fit": False,
            "input_json": [
                "静态条件基线_运行结果.json",
                "HydroRIVERS源区口岸拓扑核验.json",
                "ERA5近源灾前降水同季节背景.json",
                "事件前水热证据对齐.json",
                "KKN波形覆盖与幅值审计.json",
            ],
        },
    }
    result["reproducibility"]["input_sha256"] = {
        name: hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        for name in result["reproducibility"]["input_json"]
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"输出: {OUT}")
    for row in sensitivity:
        print(row)


if __name__ == "__main__":
    main()
