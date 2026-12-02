#!/usr/bin/env python
"""Time-step convergence and calibrated dispersion perturbation for Q4."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import q4_routing as model

OUT = model.OUT


def simulate(dt_s: float, sigma_l_s: float) -> dict:
    model.DT_S = dt_s
    t = np.arange(-1500.0, 2500.0 + dt_s / 2, dt_s)
    q_in = model.triangular_hydrograph(t, model.V0_M3, model.PULSE_S)
    q_port = model.route(q_in, t, model.L_M, model.U_BASE_MPS, sigma_l_s)
    return {
        "dt_s": dt_s,
        "sigma_l_s": sigma_l_s,
        "port_peak_m3_s": float(q_port.max()),
        "peak_time_after_confluence_s": float(t[np.argmax(q_port)]),
        "relative_volume_error": abs(float(np.trapezoid(q_port, t)) - model.V0_M3) / model.V0_M3,
    }


def main() -> None:
    baseline = json.loads((OUT / "q4_baseline_summary.json").read_text(encoding="utf-8"))
    sigma = float(baseline["calibrated_sigma_l_s"])
    rows = [dict(test="time_step", **simulate(dt, sigma)) for dt in (0.25, 0.5, 1.0)]
    rows += [dict(test="dispersion", **simulate(0.5, sigma * factor))
             for factor in (0.9, 1.0, 1.1)]
    path = OUT / "q4_numerical_sensitivity.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "fixed_physical_parameters": {"V0_m3": model.V0_M3, "L_m": model.L_M,
                                      "speed_m_s": model.U_BASE_MPS,
                                      "source_duration_s": model.PULSE_S},
        "calibrated_sigma_l_s": sigma,
        "time_step_0p25_vs_0p5_peak_relative_difference": abs(rows[0]["port_peak_m3_s"] - rows[1]["port_peak_m3_s"]) / rows[0]["port_peak_m3_s"],
        "time_step_0p25_vs_0p5_peak_time_difference_s": abs(rows[0]["peak_time_after_confluence_s"] - rows[1]["peak_time_after_confluence_s"]),
        "note": "Fixed physical sigma across time steps; dispersion ±10% is a parameter scenario, not a confidence interval.",
    }
    (OUT / "q4_numerical_sensitivity.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"rows": rows, "summary": summary}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
