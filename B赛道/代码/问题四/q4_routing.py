#!/usr/bin/env python
"""Q4 reproducible reduced-order hydrograph routing replay.

Volume-conserving 1-D advection-dispersion scenario model. It is not a
Saint-Venant solver, and it does not calculate flow depth or inundation.
Published event values constrain a replay; they are not independent predictions.
"""
from __future__ import annotations
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve()
PROJECT = HERE.parents[2]
OUT = PROJECT / "结果" / "问题四"

# 同事件重建参照：Li等（2026），DOI 10.1007/s11629-026-1482-y。
V0_M3 = 36e6
L_M = 14_200.0
TRAVEL_S = 350.0
Q_PORT_M3S = 2.46e5
R_PEAK = 0.11
U_BASE_MPS = L_M / TRAVEL_S
Q_IN_M3S = Q_PORT_M3S / R_PEAK
PULSE_S = 2 * V0_M3 / Q_IN_M3S
DT_S = 0.5


def triangular_hydrograph(t: np.ndarray, volume_m3: float, duration_s: float) -> np.ndarray:
    """Symmetric triangular source pulse; normalized to preserve volume exactly."""
    if volume_m3 <= 0 or duration_s <= 0:
        raise ValueError("volume and duration must be positive")
    q = np.zeros_like(t, dtype=float)
    mask = (t >= 0) & (t <= duration_s)
    q[mask] = 1.0 - np.abs(2.0 * t[mask] / duration_s - 1.0)
    area = float(np.trapezoid(q, t))
    if area <= 0:
        raise ValueError("time grid does not resolve source pulse")
    return q * (volume_m3 / area)


def route(q_in: np.ndarray, t: np.ndarray, distance_m: float,
          speed_mps: float, sigma_l_s: float) -> np.ndarray:
    """Gaussian temporal-dispersion routing; the normalized kernel conserves volume."""
    if distance_m < 0 or speed_mps <= 0 or sigma_l_s < 0:
        raise ValueError("distance must be nonnegative; speed positive; sigma nonnegative")
    sigma = sigma_l_s * math.sqrt(distance_m / L_M) if distance_m else 0.0
    shift = distance_m / speed_mps
    if sigma <= DT_S / 10:
        return np.interp(t - shift, t, q_in, left=0.0, right=0.0)
    half = max(1, int(math.ceil(5.0 * sigma / DT_S)))
    tau = np.arange(-half, half + 1) * DT_S
    kernel = np.exp(-0.5 * (tau / sigma) ** 2)
    kernel /= kernel.sum()
    smooth = fftconvolve(q_in, kernel, mode="same")
    return np.interp(t - shift, t, smooth, left=0.0, right=0.0)


def calibrate_sigma(q_in: np.ndarray, t: np.ndarray, target_ratio: float) -> float:
    """Find sigma_L matching the reported port/source peak ratio for baseline."""
    if not (0 < target_ratio < 1):
        raise ValueError("target peak ratio must be between 0 and 1")
    lo, hi = 0.01, 600.0
    qmax = float(np.max(q_in))
    for _ in range(70):
        mid = (lo + hi) / 2
        peak_ratio = float(np.max(route(q_in, t, L_M, U_BASE_MPS, mid))) / qmax
        if peak_ratio > target_ratio:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def save_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"no rows to write: {path}")
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_minimal() -> dict:
    """Single baseline run used for the P1 longitudinal-slice gate."""
    OUT.mkdir(parents=True, exist_ok=True)
    t = np.arange(-1500.0, 2500.0 + DT_S, DT_S)
    q_in = triangular_hydrograph(t, V0_M3, PULSE_S)
    sigma = calibrate_sigma(q_in, t, R_PEAK)
    q_port = route(q_in, t, L_M, U_BASE_MPS, sigma)
    mask = (t >= 0) & (t <= TRAVEL_S + PULSE_S + 7 * sigma)
    volume_in = float(np.trapezoid(q_in, t))
    volume_port = float(np.trapezoid(q_port[mask], t[mask]))
    error = abs(volume_port - volume_in) / volume_in
    rows = [{"t_after_confluence_s": round(float(tt), 2), "q_in_m3_s": float(qi),
             "q_port_m3_s": float(qo)} for tt, qi, qo in zip(t, q_in, q_port)]
    save_csv(OUT / "q4_baseline_hydrograph.csv", rows)
    q_in_peak = float(q_in.max())
    q_port_peak = float(q_port.max())
    peak_i = int(np.argmax(q_port))
    summary = {
        "model": "1D volume-conserving advection-dispersion hydrograph replay",
        "volume_m3": V0_M3, "reach_length_m": L_M,
        "mean_speed_m_s": U_BASE_MPS, "mean_advective_delay_s": L_M / U_BASE_MPS,
        "input_peak_m3_s": q_in_peak, "input_duration_s": PULSE_S,
        "target_peak_ratio": R_PEAK, "calibrated_sigma_l_s": sigma,
        "port_peak_m3_s": q_port_peak,
        "actual_peak_ratio": q_port_peak / q_in_peak,
        "port_peak_time_after_confluence_s": float(t[peak_i]),
        "volume_in_m3": volume_in, "volume_port_m3": volume_port,
        "relative_volume_error": error, "dt_s": DT_S,
        "limitations": ["not Saint-Venant", "no flow depth", "no 2D inundation", "same-event replay/calibration"],
    }
    (OUT / "q4_baseline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def run_scenarios(sigma_l_s: float) -> tuple[list[dict], list[dict], list[dict]]:
    """27 transparent scenarios; fixed baseline dispersion and source volume closure."""
    t = np.arange(-1500.0, 2500.0 + DT_S, DT_S)
    rows, hydrographs, balances = [], [], []
    volumes = [18e6, 36e6, 54e6]      # 人为设定的体积扰动情景。
    durations = [PULSE_S / 2, PULSE_S, PULSE_S * 2]  # 人为设定的源项历时情景。
    speeds = [40.0, U_BASE_MPS, 50.0]  # 问题三速度范围与本事件均值。
    for volume, duration, speed in itertools.product(volumes, durations, speeds):
        qin = triangular_hydrograph(t, volume, duration)
        qport = route(qin, t, L_M, speed, sigma_l_s)
        peak_i = int(np.argmax(qport))
        err = abs(float(np.trapezoid(qport, t)) - volume) / volume
        rows.append({
            "volume_m3": volume, "duration_s": duration, "speed_m_s": speed,
            "sigma_l_s_fixed": sigma_l_s, "source_peak_m3_s": float(qin.max()),
            "port_peak_m3_s": float(qport.max()),
            "peak_time_after_confluence_s": float(t[peak_i]),
            "advective_delay_s": L_M / speed,
            "volume_error_fraction": err,
        })
        if volume == V0_M3 and abs(duration - PULSE_S) < 1e-8:
            for x in np.linspace(0, L_M, 15):
                qx = route(qin, t, float(x), speed, sigma_l_s)
                for ti, qi in zip(t, qx):
                    hydrographs.append({"volume_m3": volume, "duration_s": duration,
                        "speed_m_s": speed, "distance_km": float(x / 1000),
                        "time_s": float(ti), "discharge_m3_s": float(qi)})
        for x in [0.0, L_M / 4, L_M / 2, 3 * L_M / 4, L_M]:
            qx = route(qin, t, x, speed, sigma_l_s)
            balances.append({"volume_m3": volume, "duration_s": duration,
                "speed_m_s": speed, "distance_km": x / 1000,
                "integrated_volume_m3": float(np.trapezoid(qx, t)),
                "relative_error": abs(float(np.trapezoid(qx, t)) - volume) / volume})
    return rows, hydrographs, balances


def run_full() -> dict:
    summary = run_minimal()
    scenarios, hydrographs, balances = run_scenarios(summary["calibrated_sigma_l_s"])
    save_csv(OUT / "q4_scenario_results.csv", scenarios)
    save_csv(OUT / "q4_route_hydrographs.csv", hydrographs)
    save_csv(OUT / "q4_volume_balance.csv", balances)
    full = {**summary, "scenario_count": len(scenarios),
            "scenario_min_port_peak_m3_s": min(x["port_peak_m3_s"] for x in scenarios),
            "scenario_max_port_peak_m3_s": max(x["port_peak_m3_s"] for x in scenarios),
            "max_relative_volume_error": max(x["volume_error_fraction"] for x in scenarios)}
    (OUT / "q4_full_summary.json").write_text(json.dumps(full, indent=2), encoding="utf-8")
    return full


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minimal", action="store_true", help="run one baseline case")
    args = parser.parse_args()
    summary = run_minimal() if args.minimal else run_full()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["relative_volume_error"] > 0.01 or summary.get("max_relative_volume_error", 0) > 0.01:
        raise SystemExit("volume conservation check exceeded 1%")
    if abs(summary["port_peak_m3_s"] - Q_PORT_M3S) / Q_PORT_M3S > 0.03:
        raise SystemExit("baseline did not reproduce the calibrated port peak within 3%")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

