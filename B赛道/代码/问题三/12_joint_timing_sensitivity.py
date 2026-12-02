#!/usr/bin/env python
"""Joint scenario uncertainty for source-to-port timing and warning lead."""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "处理后数据" / "问题三" / "吉隆"
OUT = ROOT / "figures"
sys.path.insert(0, str(ROOT / "math-modeling-skill" / "tools" / "figure" / "scripts"))
from setup_style import setup_style
from export_figure import export_figure


def main() -> None:
    baseline = json.loads((DATA / "gyirong_two_stage_scenario.json").read_text(encoding="utf-8"))
    pick = datetime.fromisoformat(baseline["pick_a_bjt"])
    detected = datetime.fromisoformat(baseline["kkn_causal_signal_detection_bjt"])
    detection_offset = (detected - pick).total_seconds()
    rng = np.random.default_rng(20261029)
    n = 300_000
    lag = rng.uniform(0, 5, n)
    phase = rng.normal(0, 1.22, n)
    length_km = rng.uniform(19.31, 21.38, n)
    speed_m_s = rng.uniform(40, 50, n)
    issue_delay_s = rng.uniform(30, 120, n)
    arrival_offset_s = -lag + phase + 1000 * length_km / speed_m_s
    lead_min = (arrival_offset_s - detection_offset - issue_delay_s) / 60

    def q(values):
        return [float(np.quantile(values, p)) for p in (0.025, 0.5, 0.975)]

    def stamp(value):
        return (pick + timedelta(seconds=value)).isoformat(timespec="seconds")

    arrival_q = q(arrival_offset_s)
    lead_q = q(lead_min)
    scenarios = [
        {"name": "较短提前量", "length_km": 19.31, "speed_m_s": 50,
         "release_lag_s": 5, "issue_delay_s": 120},
        {"name": "中心情景", "length_km": (19.31 + 21.38) / 2, "speed_m_s": 45,
         "release_lag_s": 2.5, "issue_delay_s": 60},
        {"name": "较长提前量", "length_km": 21.38, "speed_m_s": 40,
         "release_lag_s": 0, "issue_delay_s": 30},
    ]
    for row in scenarios:
        row["lead_min"] = (-row["release_lag_s"] + 1000 * row["length_km"] / row["speed_m_s"]
                           - detection_offset - row["issue_delay_s"]) / 60

    center = {"lag": 2.5, "phase": 0., "length": (19.31 + 21.38) / 2,
              "speed": 45., "delay": 60.}

    def lead_at(**changes):
        params = center | changes
        return (-params["lag"] + params["phase"] + 1000 * params["length"] / params["speed"]
                - detection_offset - params["delay"]) / 60

    ranges = [
        ("流前速度", "speed", 40., 50.),
        ("发布延迟", "delay", 30., 120.),
        ("走廊长度", "length", 19.31, 21.38),
        ("拾取滞后", "lag", 0., 5.),
        ("震相误差（±1.96σ）", "phase", -1.96 * 1.22, 1.96 * 1.22),
    ]
    tornado = []
    for label, key, lo, hi in ranges:
        ends = sorted((lead_at(**{key: lo}), lead_at(**{key: hi})))
        tornado.append({"parameter": label, "lead_low_min": ends[0], "lead_high_min": ends[1],
                        "span_min": ends[1] - ends[0]})
    tornado.sort(key=lambda row: row["span_min"], reverse=True)

    result = {
        "draws": n, "seed": 20261029,
        "assumptions": {"release_lag_s": "U(0,5)", "phase_error_s": "N(0,1.22²)",
                        "length_km": "U(19.31,21.38)", "speed_m_s": "U(40,50)",
                        "issue_delay_s": "U(30,120)", "all_inputs_independent": True},
        "arrival_95_scenario_interval_bjt": [stamp(arrival_q[0]), stamp(arrival_q[2])],
        "arrival_median_bjt": stamp(arrival_q[1]),
        "warning_lead_95_scenario_interval_min": [lead_q[0], lead_q[2]],
        "warning_lead_median_min": lead_q[1],
        "representative_scenarios": scenarios,
        "one_at_a_time_lead_ranges": tornado,
        "interpretation": "Scenario quantiles from assumed input distributions; not empirical coverage or Sobol indices.",
    }
    (DATA / "joint_timing_sensitivity.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    setup_style(journal="general", lang="zh")
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei"], "axes.unicode_minus": False})
    fig, ax = plt.subplots(figsize=(8.4, 4.0), layout="constrained")
    center_lead = lead_at()
    for i, row in enumerate(tornado):
        ax.barh(i, row["span_min"], left=row["lead_low_min"], height=.56,
                color="#396f9a" if i < 2 else "#8db2c9")
    ax.axvline(center_lead, color="#a33b2b", linestyle="--", linewidth=1.5, label="中心情景")
    ax.set_yticks(range(len(tornado)), [row["parameter"] for row in tornado])
    ax.invert_yaxis()
    ax.set_xlabel("单参数变化下的剩余提前量（分钟）")
    ax.set_title("吉隆紧急预警剩余提前量的单参数敏感性")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right")
    export_figure(fig, str(OUT / "result_q3_timing_tornado"), formats=["png", "svg"],
                  dpi=300, size_inches=(8.4, 4.0), tight=False, grayscale_preview=False)
    plt.close(fig)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
