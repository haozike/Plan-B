#!/usr/bin/env python
"""Chinese Question 1 figure: station soil-moisture trajectory and rainfall.

Run: python B赛道/代码/问题一/17_soil_profile_figure.py
This is a visualization of QC0 soil values; station precipitation lacks paired QC.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "处理后数据" / "问题一" / "prepared_hourly.csv"
OUTPUT = ROOT / "论文" / "LaTeX论文" / "images" / "q1_soil_drying.png"
DEPTHS = ("0.1", "0.2", "0.8")


def main() -> None:
    needed = ["Timestamp", "MET__Precip(mm)"]
    for depth in DEPTHS:
        needed += [f"SOIL__VWC_{depth}m(m3/m3)", f"SOIL__QC_VWC_{depth}m"]
    data = pd.read_csv(INPUT, usecols=needed, low_memory=False)
    data["Timestamp"] = pd.to_datetime(data["Timestamp"])
    data = data.set_index("Timestamp").loc["2026-08-17 00:00":"2026-08-26 09:00"]
    for depth in DEPTHS:
        column, qc = f"SOIL__VWC_{depth}m(m3/m3)", f"SOIL__QC_VWC_{depth}m"
        data[column] = data[column].where(data[qc].eq(0) & data[column].between(0, 1))
    if not all(data[f"SOIL__VWC_{d}m(m3/m3)"].loc["2026-08-20 10:00":"2026-08-26 09:00"].notna().all() for d in DEPTHS):
        raise ValueError("Unexpected missing soil value in case comparison windows")
    rain = data["MET__Precip(mm)"].where(data["MET__Precip(mm)"].ge(0))
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.4), sharex=True,
                             gridspec_kw={"height_ratios": [2.3, 1.5, 1.2]}, constrained_layout=True)
    colors = {"0.1": "#cb4b38", "0.2": "#326fb3", "0.8": "#31946b"}
    for depth in ("0.1", "0.2"):
        axes[0].plot(data.index, data[f"SOIL__VWC_{depth}m(m3/m3)"], color=colors[depth],
                     linewidth=1.8, label=f"{depth} 米")
    axes[0].set_ylabel("体积含水量（m³/m³）")
    axes[0].set_title("塔站浅层土壤含水量持续下降")
    axes[0].legend(loc="upper right", frameon=False)
    axes[1].plot(data.index, data["SOIL__VWC_0.8m(m3/m3)"], color=colors["0.8"], linewidth=1.8)
    axes[1].set_ylabel("0.8 米含水量\n（m³/m³）")
    axes[2].bar(data.index, rain, width=1/24, color="#738391", linewidth=0)
    axes[2].set_ylabel("站点逐时降水\n（mm）")
    axes[2].set_xlabel("北京时间（2026 年 8 月）")
    start_pre, boundary, end = (pd.Timestamp(x) for x in
                                ("2026-08-20 10:00", "2026-08-23 10:00", "2026-08-26 10:00"))
    for ax in axes:
        ax.axvspan(start_pre, boundary, color="#dbe8f8", alpha=.45, label="此前 72 小时" if ax is axes[0] else None)
        ax.axvspan(boundary, end, color="#fce5d6", alpha=.45, label="灾前 72 小时" if ax is axes[0] else None)
        ax.axvline(boundary, color="#777777", linewidth=.8, linestyle="--")
        ax.grid(axis="y", alpha=.25)
    axes[2].xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[2].set_xlim(data.index.min(), end)
    axes[2].text(start_pre + (boundary-start_pre)/2, .95, "此前 72 小时",
                 transform=axes[2].get_xaxis_transform(), ha="center", va="top", color="#355b84")
    axes[2].text(boundary + (end-boundary)/2, .95, "灾前 72 小时",
                 transform=axes[2].get_xaxis_transform(), ha="center", va="top", color="#9c593b")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
