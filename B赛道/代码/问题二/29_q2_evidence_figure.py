"""Generate a Chinese, paper-ready descriptive evidence figure for Q2.

Run: python B赛道/代码/问题二/29_q2_evidence_figure.py
All plotted values are loaded from previously executed result JSON files.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

DATA = ROOT / "处理后数据" / "问题二"
FONT_PATH = Path(r"C:\Windows\Fonts\msyh.ttc")
FONT = FontProperties(fname=str(FONT_PATH)) if FONT_PATH.exists() else None


def read(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def zh(ax, title: str, ylabel: str | None = None) -> None:
    ax.set_title(title, fontproperties=FONT, fontsize=13, pad=11)
    if ylabel:
        ax.set_ylabel(ylabel, fontproperties=FONT, fontsize=10)


def main() -> None:
    static = read("静态条件基线_运行结果.json")
    grid = read("固定网格静态条件边界敏感性.json")
    rain = read("ERA5近源灾前降水同季节背景.json")
    thermal = read("事件前水热证据对齐.json")

    static_rank = static["baseline"]["source_median_percentile_vs_matched_background"]
    grid_ranks = [r["case_tile_percentile_all_tiles"] for r in grid["records"]]
    rain_by_h = {r["hours"]: r for r in rain["rows"]}
    temp = next(r for r in thermal["era5land_source_2m_temperature"] if r["window_h"] == 72)
    rad = next(r for r in thermal["shortwave_24h"] if r["support"] == "cell_4")
    labels = ["近源降雨 6 小时", "近源降雨 24 小时", "近源气温 72 小时", "近源短波 24 小时"]
    values = [rain_by_h[6]["event_midrank_percentile"], rain_by_h[24]["event_midrank_percentile"],
              100 * temp["historical_percentile"], 100 * rad["seasonal_percentile"]]
    assert 0 <= min(values + grid_ranks + [static_rank]) <= max(values + grid_ranks + [static_rank]) <= 100

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.7), gridspec_kw={"width_ratios": [1, 1.2]})
    fig.patch.set_facecolor("white")
    ax1.set_facecolor("#f7f9fb")
    ax2.set_facecolor("#f7f9fb")

    ax1.axhspan(min(grid_ranks), max(grid_ranks), color="#9cc9db", alpha=.52, label="固定网格全域排名范围")
    ax1.scatter(np.arange(1, 7), grid_ranks, s=42, color="#176c8b", zorder=3)
    ax1.axhline(static_rank, color="#bd5b34", linewidth=2, linestyle="--")
    ax1.text(5.95, static_rank + 1.4, f"源区像元：{static_rank:.1f}", ha="right", color="#a34b2b", fontproperties=FONT, fontsize=9)
    ax1.set_xlim(.5, 6.5)
    ax1.set_xticks(np.arange(1, 7), ["1 km", "1 km\n偏移", "2 km", "2 km\n偏移", "3 km", "3 km\n偏移"])
    for tick in ax1.get_xticklabels():
        tick.set_fontproperties(FONT)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", color="#d7dfe5", linewidth=.7)
    zh(ax1, "静态条件：案例位置相对排名", "百分位（空间参照）")
    ax1.text(.02, -.28, "蓝点：固定网格相对全域；虚线：源区像元相对同高程背景。\n两组排名分别采用各自的参照集合。", transform=ax1.transAxes,
             fontproperties=FONT, fontsize=8.3, va="top", color="#444444")

    colors = ["#4e8da5", "#4e8da5", "#d29742", "#d29742"]
    ypos = np.arange(4)
    ax2.barh(ypos, values, color=colors, height=.58)
    ax2.set_yticks(ypos, labels, fontproperties=FONT)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 108)
    ax2.set_xticks(np.arange(0, 101, 20))
    ax2.grid(axis="x", color="#d7dfe5", linewidth=.7)
    ax2.set_axisbelow(True)
    for y, v in zip(ypos, values):
        ax2.text(v + 1.4, y, f"{v:.1f}", va="center", fontsize=9)
    zh(ax2, "动态背景：同季节历史百分位", "")
    ax2.set_xlabel("百分位（各变量分别参照自身历史）", fontproperties=FONT, fontsize=10)
    ax2.text(.01, -.28, "降雨：ERA5，2021–2025 年同季节每日同截止时刻；\n气温/辐射：ERA5-Land/ERA5，同季节匹配历史窗口。", transform=ax2.transAxes,
             fontproperties=FONT, fontsize=8.3, va="top", color="#444444")

    fig.suptitle("问题二：灾害案例的静态条件与事前天气背景", fontproperties=FONT, fontsize=16, y=.99)
    fig.text(.5, .015, "图示为案例条件与同季节历史背景的相对位置；天气变量来自再分析产品。",
             ha="center", fontproperties=FONT, fontsize=9, color="#5c3d31")
    fig.subplots_adjust(left=.11, right=.96, top=.86, bottom=.29, wspace=.38)
    for suffix in ("png", "pdf"):
        path = DATA / f"问题二_分机制证据对照.{suffix}"
        fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
