#!/usr/bin/env python
"""Create a paper figure directly from the fixed matched-window results.

Run: python B赛道/代码/问题一/04_paper_figure.py
AI assistance helped draft this visualization code; team review is required.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

B_ROOT = Path(__file__).resolve().parents[2]
INPUT = B_ROOT / "处理后数据" / "问题一" / "02_案例异常" / "matched_windows.csv"
OUTPUT = B_ROOT / "论文" / "LaTeX论文" / "images" / "q1_anomaly.png"
FEATURES = [
    ("air_temperature_72h", "2 米气温（前 72 小时均值）", "气温（℃）"),
    ("net_radiation_24h", "净辐射（前 24 小时积分）", "净辐射（Wh/m²）"),
    ("soil_moisture_72h", "0.1 米土壤含水量（前 72 小时均值）", "体积含水量（m³/m³）"),
    ("station_precipitation_72h", "塔站降水（前 72 小时累计）", "降水量（mm）"),
]


def main() -> None:
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    df = pd.read_csv(INPUT)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    for ax, (feature, title, unit) in zip(axes.flat, FEATURES):
        one = df[df.feature.eq(feature)]
        historical = one.loc[one.year.lt(2026), "value"].dropna()
        case = one.loc[one.year.eq(2026), "value"]
        if len(case) != 1 or historical.empty:
            raise ValueError(f"Expected one case and nonempty history for {feature}")
        case_value = float(case.iloc[0])
        ax.boxplot(historical, vert=False, positions=[0], widths=.5, showfliers=True,
                   boxprops={"color": "#34699a"}, medianprops={"color": "#203d60", "linewidth": 2},
                   whiskerprops={"color": "#34699a"}, capprops={"color": "#34699a"},
                   flierprops={"marker": ".", "markersize": 3, "markerfacecolor": "#7e9bb5", "markeredgecolor": "none"})
        ax.axvline(case_value, color="#b83a3a", linewidth=2, label="2026 年案例")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xlabel(unit)
        ax.set_yticks([])
        ax.grid(axis="x", alpha=.2)
        case_label = f"{case_value:,.2f}" if abs(case_value) >= 1 else f"{case_value:.5f}"
        ax.text(.98, .90, f"本次：{case_label}", transform=ax.transAxes,
                ha="right", va="top", color="#b83a3a", fontsize=9)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Wrote q1_anomaly.png")


if __name__ == "__main__":
    main()
