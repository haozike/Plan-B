"""Assumption-explicit timing scenario for the 2026 Gyirong cascade.

The source interval reconstructs initial ice-rock detachment from an event
pick; it is not a pre-event forecast. The port interval is a conditional
nowcast after that pick. Neither has empirical 95% Gyirong coverage.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path
import json

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "处理后数据" / "问题三" / "吉隆"
ARCHIVE = ROOT / "外部数据" / "问题3" / "吉隆" / "far_field_force_inversion"
event = yaml.safe_load((ARCHIVE / "config" / "event.yaml").read_text(encoding="utf-8"))

# 此派生文件也记录了已订正的A拾取时刻。
window = json.loads(
    (ARCHIVE / "data" / "derived" / "constrained_window" / "constrained_window.json")
    .read_text(encoding="utf-8")
)
origin_utc = datetime.fromisoformat(event["events"]["main"]["origin_utc"].replace("Z", "+00:00"))
pick_a_offset_s = float(window["picks_corrected_s"]["A"])
pick_a_bjt = (origin_utc + timedelta(seconds=pick_a_offset_s)).astimezone(
    timezone(timedelta(hours=8))
)

# 以下为建模假设，并非实测概率分布：A拾取时刻比起动约晚5秒；
# 1.22秒为归档资料中不同震相起始时刻订正的离散尺度。
rng = np.random.default_rng(20261027)
n = 300_000
release_lag_s = rng.uniform(0.0, 5.0, n)
phase_error_s = rng.normal(0.0, 1.22, n)
source_offset_s = -release_lag_s + phase_error_s

# 走廊长度综合问题二的两种空间估计；流前速度取GFZ发表的40—50米/秒情景范围。
length_km = rng.uniform(19.31, 21.38, n)
velocity_m_s = rng.uniform(40.0, 50.0, n)
travel_s = length_km * 1000 / velocity_m_s
arrival_offset_s = source_offset_s + travel_s

detector = json.loads((OUT / "kkn_causal_detection_audit.json").read_text(encoding="utf-8"))
detected_bjt = datetime.fromisoformat(detector["first_crossing_after_02_45_utc_bjt"])
# 归档数据仅支持单站因果检出回放；检出后60秒发布为情景假设。
issue_delay_s = 60.0
warning_bjt = detected_bjt + timedelta(seconds=issue_delay_s)
warning_offset_s = (warning_bjt - pick_a_bjt).total_seconds()
lead_after_warning_s = arrival_offset_s - warning_offset_s


def stamp(seconds: float) -> str:
    return (pick_a_bjt + timedelta(seconds=float(seconds))).isoformat(timespec="seconds")


def q95(values: np.ndarray) -> list[float]:
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


source_q = q95(source_offset_s)
arrival_q = q95(arrival_offset_s)
lead_q = q95(lead_after_warning_s)
result = {
    "target_source": "initial ice-rock detachment reconstructed from seismic pick A",
    "target_arrival": "debris-flow front at Gyirong Port, conditional on detected source motion",
    "pick_a_bjt": pick_a_bjt.isoformat(timespec="seconds"),
    "kkn_causal_signal_detection_bjt": detected_bjt.isoformat(timespec="seconds"),
    "kkn_detection_after_pick_A_s": warning_offset_s - issue_delay_s,
    "source_reconstruction_95_scenario_interval_bjt": [stamp(source_q[0]), stamp(source_q[1])],
    "source_reconstruction_median_bjt": stamp(float(np.median(source_offset_s))),
    "simulated_emergency_warning_bjt": warning_bjt.isoformat(timespec="seconds"),
    "arrival_nowcast_95_scenario_interval_bjt": [stamp(arrival_q[0]), stamp(arrival_q[1])],
    "arrival_nowcast_median_bjt": stamp(float(np.median(arrival_offset_s))),
    "warning_lead_95_scenario_interval_min": [lead_q[0] / 60, lead_q[1] / 60],
    "warning_lead_median_min": float(np.median(lead_after_warning_s) / 60),
    "assumptions": {
        "release_before_pick_A_s": "Uniform(0,5)",
        "phase_timing_error_s": "Normal(0,1.22)",
        "corridor_length_km": "Uniform(19.31,21.38)",
        "flow_front_velocity_m_s": "Uniform(40,50)",
        "processing_delivery_after_kkn_detection_s": issue_delay_s,
        "sampling_seed": 20261027,
        "monte_carlo_draws": n,
    },
    "interpretation": "Model-based scenario quantiles, not a calibrated pre-event 95% trigger forecast or an empirical coverage rate.",
}
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "gyirong_two_stage_scenario.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(result, ensure_ascii=False, indent=2))
