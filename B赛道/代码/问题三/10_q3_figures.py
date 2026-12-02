"""Draw the Q3 case timeline and held-out Jiangjia interval audit."""

from datetime import datetime
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
IMG = ROOT / "论文" / "LaTeX论文" / "images"
J = ROOT / "处理后数据" / "问题三" / "蒋家沟"
G = ROOT / "处理后数据" / "问题三" / "吉隆"
IMG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.sans-serif": ["Microsoft YaHei", "SimHei"],
                     "axes.unicode_minus": False, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400})


def gyirong_timeline() -> None:
    data = json.loads((G / "gyirong_two_stage_scenario.json").read_text(encoding="utf-8"))
    def t(value: str) -> datetime:
# 源时间均为北京时间，绘图使用无时区的本地时间对象。
        return datetime.fromisoformat(value).replace(tzinfo=None)

    source = [t(x) for x in data["source_reconstruction_95_scenario_interval_bjt"]]
    arrival = [t(x) for x in data["arrival_nowcast_95_scenario_interval_bjt"]]
    detect = t(data["kkn_causal_signal_detection_bjt"])
    warning = t(data["simulated_emergency_warning_bjt"])
    fig, ax = plt.subplots(figsize=(7.1, 3.4), constrained_layout=True)
    navy, teal, orange = "#23527c", "#16846e", "#bf6125"
    ax.hlines(3, source[0], source[1], color=navy, lw=9, zorder=3)
    ax.plot(t(data["source_reconstruction_median_bjt"]), 3, "o", color="white", ms=4, zorder=4)
    ax.plot(detect, 2, "o", color=teal, ms=9, zorder=4)
    ax.plot(warning, 1, "D", color=orange, ms=8, zorder=4)
    ax.hlines(0, arrival[0], arrival[1], color=navy, lw=9, zorder=3)
    ax.plot(t(data["arrival_nowcast_median_bjt"]), 0, "o", color="white", ms=4, zorder=4)
    ax.axvspan(warning, arrival[0], color=orange, alpha=.10)
    ax.text(source[1], 3.22, "10:52:15–22", ha="left", color=navy)
    ax.text(detect, 2.22, "10:52:36", ha="left", color=teal)
    ax.text(warning, 1.22, "10:53:36", ha="left", color=orange)
    ax.text(arrival[0], .22, "10:58:58–11:00:55", ha="center", color=navy)
    ax.set_yticks([3, 2, 1, 0], ["源区起动\n95%情景区间", "KKN首次检出",
                                     "模拟预警发布", "口岸到达\n95%情景区间"])
    ax.set_xlim(datetime(2026, 8, 26, 10, 52), datetime(2026, 8, 26, 11, 1, 20))
    ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.grid(axis="x", alpha=.25)
    ax.set_ylim(-.5, 3.6)
    ax.set_xlabel("北京时间（2026年8月26日）")
    ax.set_title("吉隆案例回放：源区起动至口岸到达", loc="left", weight="bold")
    fig.savefig(IMG / "q3_gyirong_timeline.png", bbox_inches="tight")
    plt.close(fig)


def jiangjia_intervals() -> None:
    frames = [pd.read_csv(J / "jiangjia_arrival_interval_test_events.csv"),
              pd.read_csv(J / "jiangjia_arrival_interval_2025_events.csv")]
    data = pd.concat(frames, ignore_index=True).sort_values("first_arrival_bjt").reset_index(drop=True)
    assert len(data) == 25 and data["first_event_id"].nunique() == 25
    covered = data["covered"].astype(bool).to_numpy()
    assert int(covered.sum()) == 17
    fig, ax = plt.subplots(figsize=(7.1, 5.0), constrained_layout=True)
    y = np.arange(1, len(data) + 1)
    for i, row in data.iterrows():
        ax.hlines(y[i], row["lead_lower_h"], row["lead_upper_h"], color="#8ba4b3", lw=2.8, zorder=2)
    ax.scatter(data.loc[covered, "lead_hours"], y[covered], s=22, color="#16846e", label="区间内", zorder=3)
    ax.scatter(data.loc[~covered, "lead_hours"], y[~covered], s=29, color="#bd523b", marker="x", label="区间外", zorder=3)
    year_first = data.groupby("year", sort=True).head(1)
    ax.set_yticks(year_first.index.to_numpy() + 1, year_first["year"].astype(str).to_list())
    ax.set_ylim(len(data) + .7, .3)
    ax.set_xlim(-.5, 24.5)
    ax.set_xticks(np.arange(0, 25, 4))
    ax.grid(axis="x", alpha=.25)
    ax.set_xlabel("模拟告警至断面到达的时间（小时）")
    ax.set_ylabel("留出事件（按时间排序；刻度标首场年份）")
    ax.set_title("蒋家沟：名义95%时间区间（覆盖17/25）", loc="left", weight="bold")
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(IMG / "q3_jiangjia_intervals.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    gyirong_timeline()
    jiangjia_intervals()
    print(IMG / "q3_gyirong_timeline.png")
    print(IMG / "q3_jiangjia_intervals.png")
