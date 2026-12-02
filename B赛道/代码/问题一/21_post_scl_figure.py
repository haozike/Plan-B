#!/usr/bin/env python
"""Chinese Q1 figure comparing scene-wide cloud with source paired visibility.

Run: python B赛道/代码/问题一/21_post_scl_figure.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

B = Path(__file__).resolve().parents[2]
INPUT = B / "处理后数据" / "问题一" / "14_较晚灾后影像可视性" / "post_event_scl_visibility.csv"
OUTPUT = B / "论文" / "LaTeX论文" / "images" / "q1_post_scene_visibility.png"


def main() -> None:
    data = pd.read_csv(INPUT)
    wide = data.loc[data.geometry.eq("UNOSAT宽源区")].copy()
    ice = data.loc[data.geometry.eq("UNOSAT与RGI6冰川交集")].copy()
    if len(wide) != 16 or len(ice) != 16:
        raise ValueError("Expected 16 scenes for both masks")
    both = wide.merge(ice[["scene_id", "paired_strict_clear_fraction"]], on="scene_id",
                      suffixes=("_wide", "_ice"))
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "font.size": 10})
    fig, ax = plt.subplots(figsize=(9.0, 5.4), constrained_layout=True)
    x = both.scene_wide_cloud_percent
    y = both.paired_strict_clear_fraction_wide * 100
    ax.scatter(x, y, s=58, color="#3478b6", alpha=0.83, label="宽源区")
    ax.scatter(x, both.paired_strict_clear_fraction_ice * 100, s=55, marker="s",
               color="#c77a2b", alpha=0.83, label="历史冰川交集")
    highlight = {
        "S2C_45RUM_20260901_0_L2A": ("9月1日：配对最多", -102, 12),
        "S2C_45RUM_20260928_0_L2A": ("9月28日：源区雪冰遮挡", 10, 12),
    }
    for scene_id, (label, ox, oy) in highlight.items():
        point = both.loc[both.scene_id.eq(scene_id)].iloc[0]
        ax.annotate(label, (point.scene_wide_cloud_percent,
                            point.paired_strict_clear_fraction_wide * 100),
                    xytext=(ox, oy), textcoords="offset points",
                    arrowprops={"arrowstyle": "-", "color": "#59636b"},
                    fontsize=9)
    ax.axhline(6.91, color="#a03b43", linestyle="--", linewidth=1.5,
               label="8月27日配对基准：6.91%")
    ax.set_xlim(-4, 100)
    ax.set_ylim(-2, 39)
    ax.set_xlabel("灾后场景整瓦片云量（%）")
    ax.set_ylabel("与8月24日灾前景严格配对可视比例（%）")
    ax.set_title("整景云量不能替代源区可视性核查")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", frameon=False)
    fig.savefig(OUTPUT, dpi=210)
    plt.close(fig)
    print(OUTPUT, OUTPUT.stat().st_size)


if __name__ == "__main__":
    main()
