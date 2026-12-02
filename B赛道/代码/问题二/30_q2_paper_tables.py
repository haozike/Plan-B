"""Export Chinese Q2 paper tables directly from executed result JSON files.

Run: python B赛道/代码/问题二/30_q2_paper_tables.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "处理后数据" / "问题二"


def read(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def write_csv(name: str, rows: list[dict]) -> Path:
    path = DATA / name
    if not rows:
        raise ValueError("Empty paper table")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    static = read("静态条件基线_运行结果.json")
    grid = read("固定网格静态条件边界敏感性.json")
    rain = read("ERA5近源灾前降水同季节背景.json")
    thermal = read("事件前水热证据对齐.json")
    hydro = read("HydroRIVERS源区口岸拓扑核验.json")
    seismic = read("KKN波形覆盖与幅值审计.json")

    rain_h = {row["hours"]: row for row in rain["rows"]}
    temp = next(row for row in thermal["era5land_source_2m_temperature"] if row["window_h"] == 72)
    rad = next(row for row in thermal["shortwave_24h"] if row["support"] == "cell_4")
    grid_ranks = [row["case_tile_percentile_all_tiles"] for row in grid["records"]]
    path = hydro["best_connected_candidate_by_endpoint_offset"]
    peak = seismic["top_minutes_by_std"][0]
    rows = [
        {"机制": "静态条件", "指标": "宽源区相对指数中位数", "数值": round(static["baseline"]["source"]["median"], 3),
         "单位": "无量纲", "比较或限制": "坡度、起伏、冰川比例等权；事后案例解释"},
        {"机制": "静态条件", "指标": "宽源区同高程背景排名", "数值": round(static["baseline"]["source_median_percentile_vs_matched_background"], 2),
         "单位": "百分位", "比较或限制": "源区轮廓为事后制图"},
        {"机制": "静态条件", "指标": "固定网格全域排名范围", "数值": f"{min(grid_ranks):.2f}–{max(grid_ranks):.2f}",
         "单位": "百分位", "比较或限制": "1/2/3 km 网格及半格偏移；不同于同高程背景"},
        {"机制": "降雨", "指标": "近源 ERA5 前6小时雨量", "数值": rain_h[6]["event_mm"],
         "单位": "mm", "比较或限制": f"同季节第 {rain_h[6]['event_midrank_percentile']:.2f} 百分位；事后再分析"},
        {"机制": "降雨", "指标": "近源 ERA5 前24小时雨量", "数值": rain_h[24]["event_mm"],
         "单位": "mm", "比较或限制": f"同季节第 {rain_h[24]['event_midrank_percentile']:.2f} 百分位；事后再分析"},
        {"机制": "热力", "指标": "近源 ERA5-Land 前72小时2m气温均值", "数值": round(temp["event_temperature_c"], 2),
         "单位": "°C", "比较或限制": f"同季节第 {100 * temp['historical_percentile']:.2f} 百分位；非冰面温度"},
        {"机制": "热力", "指标": "近源 ERA5 前24小时短波辐射", "数值": round(rad["case_Wh_m2"], 0),
         "单位": "Wh/m²", "比较或限制": f"同季节第 {100 * rad['seasonal_percentile']:.2f} 百分位；非冰面净能量"},
        {"机制": "传输", "指标": "河网候选路径河段属性长度和", "数值": path["path_length_km_sum"],
         "单位": "km", "比较或限制": f"{path['path_reaches']} 个河段；非实际流路长度"},
        {"机制": "事后检测", "指标": "KKN最大异常分钟", "数值": peak["minute_start_bjt"],
         "单位": "北京时间", "比较或限制": "晚于10:00分析截止；单台站不能独立归因"},
    ]
    paper = write_csv("论文表_问题二分机制证据.csv", rows)
    sensitivity = [{
        "网格边长_m": r["tile_side_nominal_m"],
        "偏移_行像元": r["origin_shift_pixels"][0],
        "偏移_列像元": r["origin_shift_pixels"][1],
        "全域格数": r["n_full_tiles"],
        "案例格静态均值": round(r["case_tile_mean_score"], 4),
        "案例格全域排名_百分位": round(r["case_tile_percentile_all_tiles"], 2),
        "同高程250m排名_百分位": round(r["elevation_matched_comparisons"]["250"]["case_tile_percentile"], 2),
        "同高程250m对照格数": r["elevation_matched_comparisons"]["250"]["n_tiles"],
    } for r in grid["records"]]
    scale = write_csv("论文表_问题二静态尺度敏感性.csv", sensitivity)
    assert len(rows) == 9 and len(sensitivity) == 6
    print(f"{paper}: {len(rows)} data rows")
    print(f"{scale}: {len(sensitivity)} data rows")


if __name__ == "__main__":
    main()
