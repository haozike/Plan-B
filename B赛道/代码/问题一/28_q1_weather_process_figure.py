#!/usr/bin/env python
"""Plot the ten-day pre-event MET/RADM/FLUX process and compare day/night.

All curves end at the 09:00 BJT station label, the last complete pre-event hour.
FLUX lacks paired QC and is plotted only as exploratory context.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
import numpy as np
import pandas as pd

B = Path(__file__).resolve().parents[2]
INPUT = B / "处理后数据" / "问题一" / "prepared_hourly.csv"
OUT = B / "处理后数据" / "问题一" / "21_灾前天气与近地层过程"
FIG = B / "论文" / "LaTeX论文" / "images" / "q1_weather_boundary_process.png"
COLUMNS = {
    "气温2m": ("MET__Ta_2m(degree C)", "MET__QC_Ta_2m"),
    "气温20m": ("MET__Ta_20m(degree C)", "MET__QC_Ta_20m"),
    "相对湿度2m": ("MET__RH_2m(%)", "MET__QC_RH_2m"),
    "风速20m": ("MET__WS_20m(m/s)", "MET__QC_WS_20m"),
    "向下短波": ("RADM__Rsd(W/m2)", "RADM__QC_Rsd"),
    "感热": ("FLUX__H(W/m2)", None),
    "潜热": ("FLUX__LE(W/m2)", None),
    "摩擦速度": ("FLUX__USTAR(m/s)", None),
    "湍动能": ("FLUX__TKE(m2/s2)", None),
    "降水": ("MET__Precip(mm)", None),
}


def main() -> None:
    needed = ["Timestamp"] + sorted({x for col, qc in COLUMNS.values() for x in (col, qc) if x})
    raw = pd.read_csv(INPUT, usecols=needed, low_memory=False)
    raw.Timestamp = pd.to_datetime(raw.Timestamp)
    raw = raw.set_index("Timestamp").sort_index()
    idx = pd.date_range("2026-08-16 10:00", "2026-08-26 09:00", freq="h")
    raw = raw.reindex(idx)
    if len(raw) != 240 or raw.index[-1] != pd.Timestamp("2026-08-26 09:00"):
        raise ValueError("Unexpected event window")
    d = pd.DataFrame(index=idx)
    for label, (col, qc) in COLUMNS.items():
        v = pd.to_numeric(raw[col], errors="coerce")
        if qc:
            v = v.where(raw[qc].eq(0))
        d[label] = v
    d["20减2米温差"] = d["气温20m"] - d["气温2m"]
    d["逆温"] = (d["20减2米温差"] > 0).where(d["20减2米温差"].notna())
    d["时段"] = np.where((d.index.hour >= 8) & (d.index.hour <= 19), "白天08—19时", "夜间20—07时")
    last = d.loc["2026-08-23 10:00":"2026-08-26 09:00"]
    summary = []
    for period, block in last.groupby("时段"):
        rec = {"period": period, "hours": len(block), "inversion_hours": int(block["逆温"].sum()),
               "inversion_valid_hours": int(block["逆温"].notna().sum())}
        for label in ("气温2m", "20减2米温差", "相对湿度2m", "风速20m", "向下短波", "感热", "潜热", "摩擦速度", "湍动能"):
            rec[label + "_mean"] = float(block[label].mean())
            rec[label + "_valid_hours"] = int(block[label].notna().sum())
        rec["降水_sum_mm"] = float(block["降水"].sum(min_count=len(block)))
        summary.append(rec)
    names = {f.name for f in font_manager.fontManager.ttflist}
    for candidate in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if candidate in names:
            plt.rcParams["font.sans-serif"] = [candidate]
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(7, 1, figsize=(13, 15), sharex=True, constrained_layout=True)
    panels = [
        [("气温2m", "#b32f2f", "气温 2 m"), ("气温20m", "#e88c69", "气温 20 m")],
        [("20减2米温差", "#513f92", "20 m－2 m 温差")],
        [("相对湿度2m", "#2366a8", "相对湿度")],
        [("风速20m", "#218c62", "20 m 风速")],
        [("向下短波", "#e2a52e", "向下短波")],
        [("感热", "#b32f2f", "感热 H"), ("潜热", "#2366a8", "潜热 LE")],
        [("摩擦速度", "#218c62", "摩擦速度")],
    ]
    ylabels = ["气温（°C）", "温差（°C）", "湿度（%）", "风速（m/s）", "短波（W/m²）", "通量（W/m²）", "u*（m/s）"]
    for ax, series, ylabel in zip(axes, panels, ylabels):
        for name, color, legend in series:
            ax.plot(d.index, d[name], color=color, lw=1.1, label=legend)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=.18)
        ax.legend(loc="upper left", ncol=2, fontsize=8)
        ax.axvspan(pd.Timestamp("2026-08-23 10:00"), d.index[-1], color="#f3db73", alpha=.16)
    axes[1].axhline(0, color="black", lw=.7, ls="--")
# 降水使用独立右轴，单位与辐射不同。
    rainax = axes[4].twinx()
    rainax.bar(d.index, d["降水"], width=.025, color="#4f78b5", alpha=.55, label="降水")
    rainax.set_ylabel("降水（mm/h）")
    rainax.set_ylim(bottom=0)
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    axes[-1].set_xlabel("北京时间；浅黄色为灾前最后72小时，末点为8月26日09:00标签")
    fig.suptitle("吉隆塔站灾前10天：天气与近地层过程（FLUX无配对质控）", fontsize=14)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=180)
    plt.close(fig)
    pd.DataFrame(summary).to_csv(OUT / "day_night_last72h.csv", index=False, encoding="utf-8-sig")
    manifest = {"input_sha256": hashlib.sha256(INPUT.read_bytes()).hexdigest(),
                "event_window": [str(idx[0]), str(idx[-1])],
                "day_definition": "08:00-19:00 BJT labels; night=20:00-07:00",
                "last72h": "2026-08-23 10:00 through 2026-08-26 09:00 inclusive, 72 labels",
                "qc": "MET/RADM paired QC=0; precipitation and FLUX have no paired QC; no interpolation",
                "limits": "Station is distant from source; temperature gradient is not potential-temperature gradient; no PBL height inference"}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary)[["period", "hours", "inversion_hours", "气温2m_mean", "20减2米温差_mean", "风速20m_mean", "感热_mean", "潜热_mean"]]
          .to_string(index=False).encode("ascii", "backslashreplace").decode("ascii"))
    print(str(FIG).encode("ascii", "backslashreplace").decode("ascii"))


if __name__ == "__main__":
    main()
