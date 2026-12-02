#!/usr/bin/env python
"""Q1 descriptive audit of above-freezing air hours in fixed high ERA5-Land cells.

Run: python B赛道/代码/问题一/24_high_altitude_thaw_audit.py
These cells do not measure ice/rock surface temperature or source-slope freeze-thaw.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
B = HERE.parents[1]
spec = importlib.util.spec_from_file_location("spatial", HERE / "11_spatial_support_audit.py")
spatial = importlib.util.module_from_spec(spec)
spec.loader.exec_module(spatial)
OUT = B / "处理后数据" / "问题一" / "17_高海拔融冻代理核查"
CELLS = (2, 5, 8)
HOURS = 168


def main() -> None:
    temp_spec = next(p for p in spatial.PRODUCTS if p["variable"] == "temperature_2m")
    rows, metadata, hashes = [], None, {}
    for year in spatial.YEARS:
        frame, cell_info, input_hash = spatial.load_year(temp_spec, year)
        hashes[str(year)] = input_hash
        if metadata is None:
            metadata = cell_info
        elif metadata != cell_info:
            raise ValueError("Cell coordinates/elevations changed")
        for day_offset in spatial.OFFSETS:
            anchor = pd.Timestamp(year, 8, 26, 9) + pd.Timedelta(days=day_offset)
            window = frame.loc[anchor - pd.Timedelta(hours=HOURS - 1):anchor]
            if len(window) != HOURS or window.isna().any().any():
                raise ValueError("Incomplete 168-hour window")
            for index in CELLS:
                values = window[f"cell_{index}"].to_numpy(float)
                sign = values > 0
                rows.append({"year": year, "day_offset": day_offset, "anchor_bjt": anchor.isoformat(),
                             "cell": f"cell_{index}", "latitude": metadata[index]["latitude"],
                             "longitude": metadata[index]["longitude"],
                             "model_elevation_m": metadata[index]["grid_elevation_m"],
                             "above_zero_hours": int(sign.sum()),
                             "zero_crossings": int(np.sum(sign[1:] != sign[:-1])),
                             "minimum_c": float(values.min()), "mean_c": float(values.mean())})
    matched = pd.DataFrame(rows)
    results = []
    for cell, subset in matched.groupby("cell"):
        case = subset.loc[subset.year.eq(2026) & subset.day_offset.eq(0)]
        history = subset.loc[subset.year.lt(2026)]
        if len(case) != 1 or len(history) != 145:
            raise ValueError("Unexpected case/history count")
        x = float(case.above_zero_hours.iloc[0])
        h = history.above_zero_hours.to_numpy(float)
        results.append({"cell": cell, "model_elevation_m": float(case.model_elevation_m.iloc[0]),
                        "case_above_zero_hours": int(x), "case_zero_crossings": int(case.zero_crossings.iloc[0]),
                        "case_minimum_c": float(case.minimum_c.iloc[0]),
                        "history_n": len(h), "history_median_above_zero_hours": float(np.median(h)),
                        "history_percentile": float(((h < x).sum() + .5 * (h == x).sum()) / len(h)),
                        "history_max_above_zero_hours": int(h.max())})
    OUT.mkdir(parents=True, exist_ok=True)
    matched.to_csv(OUT / "matched_thaw_windows.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(results).to_csv(OUT / "thaw_proxy_results.csv", index=False, encoding="utf-8-sig")
    manifest = {"fixed_cells": CELLS, "window_h": HOURS, "anchor_bjt": "2026-08-26 09:00",
                "threshold_c": 0, "input_sha256_by_year": hashes,
                "meaning": "Above-zero 2m air hours and sign crossings in fixed 0.1-degree ERA5-Land cells. Neither is source surface temperature or a direct thaw/melt measurement.",
                "baseline": "2021-2025 August 26 +/-14 d, same clock hour; overlapping windows are dependent."}
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(results).to_string(index=False))


if __name__ == "__main__":
    main()
