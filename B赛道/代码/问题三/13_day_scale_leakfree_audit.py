"""Audit the archived 2023 SPCI bands with strictly prior residuals.

The archived band at day t uses residual Y_t-p_t. For t>=1, the archived
band at t-1 is exactly the pre-label band available before observing Y_t,
given the same fitted quantile model and updating convention.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "其它组员" / "quetion3" / "results" / "问题3结果.xlsx"
OUT = ROOT / "处理后数据" / "问题三" / "日尺度基线" / "leakfree_band_audit.json"
SUMMARY = ROOT / "处理后数据" / "问题三" / "日尺度基线" / "summary.json"


def main() -> None:
    df = pd.read_excel(BOOK, sheet_name=2)
    df["date"] = pd.to_datetime(df.iloc[:, 0])
    y = df.iloc[:, 8].to_numpy(dtype=int)
    dates = df["date"]
    thresholds = json.loads(SUMMARY.read_text(encoding="utf-8"))
    groups: list[list[pd.Timestamp]] = []
    for day in dates[y == 1]:
        if groups and (day - groups[-1][-1]).days <= 2:
            groups[-1].append(day)
        else:
            groups.append([day])

    result = {
        "method": "Archived day-t SPCI half-width shifted to day t+1; first evaluation day excluded because pre-evaluation band is unavailable",
        "source": str(BOOK.relative_to(ROOT)),
        "days_total": len(df),
        "days_evaluable": len(df) - 1,
        "positive_days": int(y.sum()),
        "positive_groups": len(groups),
        "channels": {},
    }
    for name, pcol, lcol, hcol, summary_key in (
        ("A", 9, 11, 12, "A通道"),
        ("B", 10, 13, 14, "B通道"),
    ):
        p = df.iloc[:, pcol].to_numpy(dtype=float)
        lower = df.iloc[:, lcol].to_numpy(dtype=float)
        upper = df.iloc[:, hcol].to_numpy(dtype=float)
        original_band = np.maximum(p - lower, upper - p)
        corrected_band = np.r_[np.nan, original_band[:-1]]
        lo = np.clip(p - corrected_band, 0, 1)
        hi = np.clip(p + corrected_band, 0, 1)
        valid = np.isfinite(corrected_band)
        covered = (y >= lo) & (y <= hi)
        # Both archived bounds can be clipped to [0,1], hiding the exact
        # original half-width. Verify that this ambiguity does not change
        # binary coverage on the next day.
        saturated_previous = (lower[:-1] == 0) & (upper[:-1] == 1)
        saturated_next = np.r_[False, saturated_previous]
        missed_saturated = int((saturated_next & ~covered).sum())
        if missed_saturated:
            raise RuntimeError("Clipped archived band prevents exact coverage audit")
        tau = float(thresholds[summary_key]["tau"])
        group_covered = []
        for group in groups:
            start = max(group[0] - pd.Timedelta(days=7), dates.iloc[0])
            end = min(group[-1] + pd.Timedelta(days=1), dates.iloc[-1])
            candidate = valid & (dates >= start) & (dates <= end) & (hi >= tau)
            group_covered.append(bool(candidate[dates == group[0]].any()))
        result["channels"][name] = {
            "archived_band_label_leakage": True,
            "prior_residual_band_all_day_coverage": float(covered[valid].mean()),
            "prior_residual_band_positive_day_coverage": float(covered[valid & (y == 1)].mean()),
            "prior_residual_band_group_coverage": f"{sum(group_covered)}/{len(group_covered)}",
            "group_covered": group_covered,
            "threshold": tau,
            "both_bounds_clipped_on_previous_day": int(saturated_previous.sum()),
            "missed_days_affected_by_clipped_band": missed_saturated,
        }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
