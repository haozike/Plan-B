"""Validate the published Problem 2 results against saved calculation artifacts.

Run from any directory: python B赛道/代码/问题二/34_q2_validate_release.py
This is an acceptance check, not a model accuracy test.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "处理后数据" / "问题二"
PAPER = ROOT / "论文" / "LaTeX论文"


def read_json(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def close(actual: float, expected: float, tolerance: float = 0.005) -> None:
    if abs(actual - expected) > tolerance:
        raise AssertionError(f"expected {expected}, got {actual}")


def main() -> None:
    section = (PAPER / "sections" / "problem2.tex").read_text(encoding="utf-8")
    sources = [PAPER / "main.tex", *sorted((PAPER / "sections").glob("*.tex"))]
    all_tex = "\n".join(path.read_text(encoding="utf-8") for path in sources)
    results = read_json("分机制证据筛查_阈值敏感性.json")
    evidence = results["evidence"]
    rain = evidence["regional_rain_pre_cutoff"]
    thermal = evidence["thermal_background_pre_cutoff"]
    static = evidence["static_retrospective"]
    scenario = read_json("组员阈值参数复核.json")
    margins = read_json("问题二物理情景比值.json")

    close(static["source_median_percentile_vs_elevation_matched_background"], 96.78, .01)
    close(rain["era5_6h_mm"], 0)
    close(rain["era5_24h_mm"], 6.5)
    close(rain["era5_6h_same_season_percentile"], 17.81, .01)
    close(rain["era5_24h_same_season_percentile"], 14.06, .01)
    close(thermal["same_season_percentile"], 86.21, .01)
    close(thermal["shortwave_same_season_percentile"], 79.31, .01)
    close(static["best_path_reach_length_sum_km"], 21.38)
    if static["best_path_reach_count"] != 9:
        raise AssertionError("river path reach count changed")
    close(scenario["rain_central_scenario_mm_h"], 15.42, .01)
    for got, expected in zip(scenario["rain_intensity_scenario_range_mm_h"], [2.71, 413.96]):
        close(got, expected)
    close(margins["rain_24h_center_max_1h_mm_h"], 1.7)
    close(margins["rain_center_ratio_to_central_threshold"], 0.110)
    close(margins["tpcsm_near_source_max_1h_mm_h"], 1.157)
    close(margins["tpcsm_near_source_ratio_to_central_threshold"], 0.075)
    if margins["rain_nine_grid_count_above_central_scenario"] != 0 or \
            margins["rain_nine_grid_count_above_low_scenario"] != 1:
        raise AssertionError("rain scenario spatial response changed")
    source_pdd = next(r for r in margins["thermal_21d_rows"]
                      if r["数据源"] == "近源ERA5-Land" and r["递减率_C每km"] == 6.5)
    close(source_pdd["21d热力比值"], 1.069)

    expected_vectors = {80: (1, 0, 1, 1), 90: (1, 0, 0, 1), 95: (1, 0, 0, 1)}
    for row in results["quantile_sensitivity"]:
        observed = (
            int(row["retrospective_static_source_rank_ge_q"]),
            int(row["regional_rain_6h_or_24h_ge_q"]),
            int(row["heat_any_proxy_ge_q"]),
            int(static["hydrorivers_connected_source_to_port"]),
        )
        if observed != expected_vectors[row["screening_percentile"]]:
            raise AssertionError(f"evidence vector changed: {row}")

    with (DATA / "论文表_问题二近源正积温交叉检查.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        pdd_rows = list(csv.DictReader(stream))
    target = {("吉隆塔站QC0", 72): 22.927, ("吉隆塔站QC0", 168): 48.392,
              ("吉隆塔站QC0", 504): 140.917, ("近源ERA5-Land", 72): 12.590,
              ("近源ERA5-Land", 168): 28.244, ("近源ERA5-Land", 504): 84.054}
    selected = {(r["数据源"], int(r["窗口小时"])): float(r["5000m正积温_C天"])
                for r in pdd_rows if float(r["递减率_C每km"]) == 6.5}
    if set(selected) != set(target):
        raise AssertionError("PDD table rows changed")
    for key, expected in target.items():
        close(selected[key], expected)

    labels = set(re.findall(r"\\label\{([^}]+)\}", all_tex))
    refs = set(re.findall(r"\\(?:eqref|ref)\{([^}]+)\}", all_tex))
    bibitems = set(re.findall(r"\\bibitem\{([^}]+)\}", all_tex))
    cites = {item.strip() for group in re.findall(r"\\cite\{([^}]+)\}", all_tex)
             for item in group.split(",")}
    if refs - labels or cites - bibitems:
        raise AssertionError(f"unresolved refs={refs-labels}, cites={cites-bibitems}")
    for name in re.findall(r"\\includegraphics(?:\[[^]]*\])?\{([^}]+)\}", section):
        if not (PAPER / name).is_file():
            raise AssertionError(f"missing image: {name}")
    for caption in re.findall(r"\\caption\{([^}]*)\}", section):
        if any(word in caption for word in ("不确定", "未知", "无法", "不能")):
            raise AssertionError(f"caption contains unsupported wording: {caption}")
    for value in ("96.78", "85.05", "91.95", "15.42", "413.96", "21.38", "0.110", "0.075", "1.069"):
        if value not in section:
            raise AssertionError(f"published number missing: {value}")

    print("问题二验收通过：关键数值、证据向量、正积温表、图片与交叉引用一致。")
    print("该检查不评估预测准确率。")


if __name__ == "__main__":
    main()
