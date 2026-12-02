"""Describe same-season ERA5 precipitation around the 2026 event.

This is retrospective data description, not a forecast or calibrated threshold.
Run from the contest root:
    python "B赛道/代码/问题二/02_describe_precip_windows.py"
"""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "外部数据"
OUT = ROOT / "处理后数据" / "问题二"
EVENT_DAY = pd.Timestamp("2026-08-26")
CUTOFF = pd.Timestamp("2026-08-26 10:00:00")  # 10:00标记的前一小时累计量对应北京时间09:00—10:00。
WINDOW_START = "08-09"
WINDOW_END = "09-10"
SPECS = {
    "ERA5_precip_2grid": ("OpenMeteo_ERA5_问题一", "era5_precip_*.json", "precipitation"),
    "ERA5_precip_9grid": ("OpenMeteo_空间敏感性_问题一", "era5_precip_025deg_*.json", "precipitation"),
}

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()

def main():
    rows, inputs = [], []
    for product, (folder, pattern, variable) in SPECS.items():
        for path in sorted((EXT/folder).glob(pattern)):
            payload = json.loads(path.read_text(encoding="utf-8"))
            year = int(path.stem[-4:])
            inputs.append({"path": str(path.relative_to(ROOT)), "sha256": sha256(path)})
            for loc in payload:
                hourly = loc["hourly"]
                t = pd.to_datetime(hourly["time"], errors="raise")
                p = pd.to_numeric(pd.Series(hourly[variable]), errors="coerce")
                if len(t) != len(p) or t.has_duplicates or not t.is_monotonic_increasing:
                    raise ValueError(f"Bad hourly index/data in {path}")
                s = pd.Series(p.to_numpy(), index=t)
                day = pd.Timestamp(year=year, month=8, day=26)
                pre = s.loc[(s.index >= day) & (s.index <= day + pd.Timedelta(hours=10))]
                all_day = s.loc[(s.index >= day) & (s.index < day + pd.Timedelta(days=1))]
                season = s.loc[(s.index >= pd.Timestamp(f"{year}-08-09")) & (s.index < pd.Timestamp(f"{year}-09-11"))]
                roll3 = s.rolling(3, min_periods=3).sum()
                roll6 = s.rolling(6, min_periods=6).sum()
                p3 = roll3.loc[(roll3.index >= day + pd.Timedelta(hours=2)) & (roll3.index <= day + pd.Timedelta(hours=10))]
                p6 = roll6.loc[(roll6.index >= day + pd.Timedelta(hours=5)) & (roll6.index <= day + pd.Timedelta(hours=10))]
                r11 = s.rolling(11, min_periods=11).sum()
                ref = r11.loc[(r11.index >= pd.Timestamp(f"{year}-08-09")) & (r11.index < pd.Timestamp(f"{year}-09-11")) & (r11.index.hour == 10)].dropna()
                target_pre = float(pre.sum(min_count=1)) if pre.notna().any() else np.nan
                rank_pre = float((ref <= target_pre).mean()*100) if len(ref) and np.isfinite(target_pre) else np.nan
                rows.append({
                    "product": product, "year": year, "grid_id": f"{loc['latitude']:.5f}_{loc['longitude']:.5f}",
                    "latitude": loc["latitude"], "longitude": loc["longitude"], "elevation_m_api": loc.get("elevation"),
                    "timezone": loc.get("timezone"), "unit": loc.get("hourly_units", {}).get(variable, ""),
                    "aug26_trailing_11h_sum_to_10bjt_mm": target_pre,
                    "aug26_trailing_11h_n_hours": int(pre.notna().sum()),
                    "aug26_trailing_11h_max_hour_mm": float(pre.max()) if pre.notna().any() else np.nan,
                    "aug26_trailing_11h_max_rolling3h_mm": float(p3.max()) if p3.notna().any() else np.nan,
                    "aug26_trailing_11h_max_rolling6h_mm": float(p6.max()) if p6.notna().any() else np.nan,
                    "aug26_full_day_sum_mm_descriptive_only": float(all_day.sum(min_count=1)) if all_day.notna().any() else np.nan,
                    "aug09_sep10_season_sum_mm": float(season.sum(min_count=1)) if season.notna().any() else np.nan,
                    "aug09_sep10_season_max_1label_mm": float(season.max()) if season.notna().any() else np.nan,
                    "aug26_11h_sum_percentile_within_same_year_season_same_end_hour": rank_pre,
                    "season_n_hours": int(ref.notna().sum()),
                    "source_file": str(path.relative_to(ROOT)),
                    "interpretation": "ERA5 retrospective; precipitation preceding-hour sums; 11 hourly labels ending 10:00 BJT represent retrospective pre-impact window; source-initiation time separately verified from reports",
                })
    df = pd.DataFrame(rows).sort_values(["product", "grid_id", "year"])
    df.to_csv(OUT/"降水事件窗口描述.csv", index=False, encoding="utf-8-sig")
    record = {"event_time_reference": "2026-08-26 10:30 BJT port impact/report time from contest materials",
              "strict_preimpact_cutoff": "hourly labels <= 2026-08-26 10:00 BJT; Open-Meteo documentation defines precipitation as preceding-hour sum, so 10:00 label covers 09:00–10:00 BJT",
              "event_source_start_time": "unverified; do not interpret as source initiation time",
              "data_type": "Open-Meteo ERA5 reanalysis/archive, not an operational forecast; precipitation is preceding-hour sum (https://open-meteo.com/en/docs/historical-weather-api)",
              "comparison_window": "August 9 through September 10 inclusive, each year available",
              "rows": len(df), "products": int(df["product"].nunique()), "input_files": inputs,
              "output": str((OUT/"降水事件窗口描述.csv").relative_to(ROOT)),
              "limitation": "No event labels used; no ID threshold, warning skill, or calibrated probability estimated."}
    (OUT/"降水描述运行记录.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(df[df.year.eq(2026)].to_string(index=False))
    print(f"\nWrote {len(df)} rows to {OUT/'降水事件窗口描述.csv'}")

if __name__ == "__main__":
    main()






