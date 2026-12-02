"""Compare the saved regression interval with a fixed-centre conformal baseline.

This is a diagnostic on the same frozen chronological split; it does not tune
either method on 2008--2025 events.
"""

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2] / "处理后数据" / "问题三" / "蒋家沟"
frame = pd.read_csv(ROOT / "mayiping_storm_alerts_2mm_6hgap.csv", dtype={"first_event_id": str})


def events(first_year: int, last_year: int) -> pd.DataFrame:
    return (
        frame.loc[frame.year.between(first_year, last_year) & (frame.event_within_24h == 1)]
        .sort_values("simulated_alert_bjt")
        .drop_duplicates("first_event_id", keep="first")
        .copy()
    )


train = events(1998, 2001)
cal = events(2002, 2007)
test = events(2008, 2025)
centre = float(train.lead_hours.median())
residuals = np.sort(np.abs(cal.lead_hours.to_numpy() - centre))
rank = math.ceil((len(cal) + 1) * 0.95)
q = float(residuals[rank - 1])
lower = max(0.0, centre - q)
upper = min(24.0, centre + q)
fixed_covered = int(test.lead_hours.between(lower, upper).sum())

model = pd.concat(
    [
        pd.read_csv(ROOT / "jiangjia_arrival_interval_test_events.csv"),
        pd.read_csv(ROOT / "jiangjia_arrival_interval_2025_events.csv"),
    ],
    ignore_index=True,
)
assert len(model) == len(test)

result = {
    "split": {"train": "1998-2001", "calibration": "2002-2007", "test": "2008-2025"},
    "conditional_target": "first documented observation-section arrival within 24 h after a 2 mm rain alert",
    "calibration_unique_events": len(cal),
    "test_unique_events": len(test),
    "fixed_centre_train_median_h": centre,
    "fixed_conformal_q95_h": q,
    "fixed_interval_lead_h": [lower, upper],
    "fixed_interval_width_h": upper - lower,
    "fixed_interval_covered_test_events": fixed_covered,
    "fixed_interval_coverage": fixed_covered / len(test),
    "regression_interval_covered_test_events": int(model.covered.sum()),
    "regression_interval_coverage": float(model.covered.mean()),
    "calibration_max_observed_lead_h": float(cal.lead_hours.max()),
    "test_events_beyond_calibration_max_lead": int((test.lead_hours > cal.lead_hours.max()).sum()),
    "test_max_observed_lead_h": float(test.lead_hours.max()),
    "note": "Observed coverage is below nominal 95% for both methods; no test data were used to change the intervals.",
}
path = ROOT / "jiangjia_interval_baseline_comparison.json"
path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(result, ensure_ascii=False, indent=2))
