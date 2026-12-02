#!/usr/bin/env python
"""Chinese paper figure for Question 1 fixed-grid spatial sensitivity.

Run: python B赛道/代码/问题一/12_spatial_support_figure.py
Values come only from 11_spatial_support_audit.py results; no new data fitting.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / "处理后数据" / "问题一" / "08_气象空间稳健性" / "spatial_support_results.csv"
OUTPUT = ROOT / "论文" / "LaTeX论文" / "images" / "q1_spatial_sensitivity.png"
PANELS = [
    ("ERA5降水", 24, "灾前 24 小时降水"),
    ("ERA5降水", 72, "灾前 72 小时降水"),
    ("ERA5-Land气温", 72, "灾前 72 小时气温"),
    ("ERA5-Land气温", 168, "灾前 7 天气温"),
]


def main() -> None:
    df = pd.read_csv(INPUT)
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 9})
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7), constrained_layout=True)
    for ax, (product, window, title) in zip(axes.flat, PANELS):
        data = df[df["product"].eq(product) & df["window_h"].eq(window) & df["support"].str.startswith("cell_")].copy()
        if len(data) != 9:
            raise ValueError(f"Expected 9 cells for {product}, {window}")
        data["index"] = data["support"].str.replace("cell_", "", regex=False).astype(int)
        data = data.sort_values("index")
        if data["index"].tolist() != list(range(9)):
            raise ValueError("Unexpected cell ordering")
        matrix = data["seasonal_percentile"].to_numpy().reshape(3, 3) * 100
        image = ax.imshow(matrix, origin="lower", cmap="viridis", vmin=0, vmax=100)
        lats = sorted(data["latitude"].unique())
        lons = sorted(data["longitude"].unique())
        ax.set_xticks(range(3), [f"{v:.2f}" for v in lons])
        ax.set_yticks(range(3), [f"{v:.2f}" for v in lats])
        ax.set_xlabel("经度（°E）")
        ax.set_ylabel("纬度（°N）")
        ax.set_title(title)
        for row in range(3):
            for col in range(3):
                value = matrix[row, col]
                ax.text(col, row, f"{value:.0f}%", ha="center", va="center",
                        color="white" if value < 65 else "black", fontsize=10, fontweight="bold")
        ax.add_patch(Rectangle((.5, .5), 1, 1, fill=False, edgecolor="#e84c3d", linewidth=2.5))
    colorbar = fig.colorbar(image, ax=axes, shrink=.85, pad=.02)
    colorbar.set_label("历史同季节百分位（%）")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(OUTPUT)


if __name__ == "__main__":
    main()
