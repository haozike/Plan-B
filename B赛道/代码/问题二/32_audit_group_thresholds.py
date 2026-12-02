"""Independent arithmetic check of teammate's assumed rain/PDD scenarios.

Run: python B赛道/代码/问题二/32_audit_group_thresholds.py
These are parameter scenarios, not calibrated disaster thresholds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GROUP = ROOT / "其它组员" / "q2" / "q2" / "tables"
OUT = ROOT / "处理后数据" / "问题二" / "组员阈值参数复核.json"


def rain_scenario(cohesion_pa: float, friction_deg: float) -> float:
    water_density, solid_density, solid_fraction = 1000., 2650., .55
    mixture_density = solid_density * solid_fraction + water_density * (1 - solid_fraction)
    gradient, width_m, manning_n, runoff_fraction, basin_area_m2 = .30, 5., .06, .45, 5e6
    theta = np.arctan(gradient)
    denominator = 9.81 * (mixture_density * gradient -
                          (mixture_density - water_density) * np.cos(theta) ** 2 *
                          np.tan(np.deg2rad(friction_deg)))
    if denominator <= 0:
        return float("nan")
    depth = cohesion_pa / denominator
    discharge = width_m / manning_n * depth ** (5 / 3) * np.sqrt(gradient)
    return float(discharge / (runoff_fraction * basin_area_m2) * 3_600_000)


def main() -> None:
    given = pd.read_csv(GROUP / "sensitivity_Icr.csv")
    checks = []
    for row in given.itertuples():
        calculated = rain_scenario(float(row.Cd), float(row.phi))
        assert abs(calculated - row.I_cr) <= .051, (row.Cd, row.phi, calculated, row.I_cr)
        checks.append({"cohesion_pa": row.Cd, "friction_deg": row.phi,
                       "rain_mm_per_h": round(calculated, 2)})
    assert len(checks) == 12

    hourly = pd.read_csv(ROOT / "处理后数据" / "问题一" / "prepared_hourly.csv",
                         usecols=["Timestamp", "MET__Ta_2m(degree C)", "MET__QC_Ta_2m"],
                         parse_dates=["Timestamp"])
    window = hourly[(hourly.Timestamp >= "2026-07-27 10:00:00") &
                    (hourly.Timestamp <= "2026-08-26 09:00:00")]
    assert len(window) == 720 and window["MET__QC_Ta_2m"].eq(0).all()
    temperature = window["MET__Ta_2m(degree C)"].to_numpy(dtype=float)
    pdd = {str(station_elevation): float(np.maximum(
        temperature - .0065 * (5000 - station_elevation), 0).sum() / 24)
           for station_elevation in (3600, 4140)}
    group_pdd = pd.read_csv(GROUP / "event_pdd.csv")
    group_5000_30d = float(group_pdd.loc[group_pdd.z.eq(5000), "30"].iloc[0])
    assert abs(pdd["3600"] - group_5000_30d) < 1

    threshold = (917 * 2100 * 5 * 10 + .02 * 917 * 334000 * 10) / (1000 * 334000 * .006)
    result = {
        "group_sensitivity_rows_recomputed": len(checks),
        "rain_assumptions": {"gradient": .30, "channel_width_m": 5, "manning_n": .06,
                             "runoff_fraction": .45, "basin_area_km2": 5},
        "rain_intensity_scenario_range_mm_h": [min(x["rain_mm_per_h"] for x in checks),
                                                max(x["rain_mm_per_h"] for x in checks)],
        "rain_central_scenario_mm_h": rain_scenario(500, 28),
        "rain_parameter_grid": checks,
        "station_qc0_hour_count": len(window),
        "pdd_30d_at_5000m_by_assumed_station_elevation_C_day": pdd,
        "group_reported_5000m_30d_pdd_C_day": group_5000_30d,
        "pdd_scenario_threshold_C_day": threshold,
        "pdd_assumptions": {"layer_thickness_m": 10, "initial_warming_C": 5,
                            "melted_ice_fraction": .02, "degree_day_factor_mm_per_C_day": 6,
                            "lapse_rate_C_per_km": 6.5},
        "interpretation": "Arithmetic reproduces the parameter scenario. Rain threshold changes strongly with cohesion/friction. PDD proxy changes strongly with station elevation; neither is fitted to debris-flow occurrence labels.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("rain_intensity_scenario_range_mm_h",
                                            "rain_central_scenario_mm_h",
                                            "pdd_30d_at_5000m_by_assumed_station_elevation_C_day",
                                            "pdd_scenario_threshold_C_day")}, indent=2))


if __name__ == "__main__":
    main()
