"""Prequential Jiangjia arrival intervals with past-event-only residual updates.

The Ridge point model stays trained on 1998--2001. At each 2008--2025 alert,
the 95% residual quantile uses only the latest 22 events whose arrivals are
already known. A current event never calibrates its own interval.
"""

from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2] / "处理后数据" / "问题三" / "蒋家沟"
data = pd.read_csv(ROOT / "mayiping_storm_alerts_2mm_6hgap.csv", dtype={"first_event_id": str})
data["simulated_alert_bjt"] = pd.to_datetime(data.simulated_alert_bjt)
data["first_arrival_bjt"] = pd.to_datetime(data.first_arrival_bjt)
features = ["rain_1h_mm", "rain_6h_mm", "rain_24h_mm", "rain_72h_mm", "elapsed_storm_hours"]
for name in features:
    data[name] = np.log1p(data[name].clip(lower=0))


def unique_events(start: int, end: int) -> pd.DataFrame:
    return (
        data.loc[data.year.between(start, end) & (data.event_within_24h == 1)]
        .sort_values("simulated_alert_bjt")
        .drop_duplicates("first_event_id", keep="first")
        .copy()
    )


train = unique_events(1998, 2001)
cal = unique_events(2002, 2007)
test = unique_events(2008, 2025)
model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
model.fit(train[features], train.lead_hours)
for part in (cal, test):
    part["lead_pred_h"] = np.clip(model.predict(part[features]), 0, 24)
    part["abs_residual_h"] = np.abs(part.lead_hours - part.lead_pred_h)

history = [
    (row.first_arrival_bjt, float(row.abs_residual_h))
    for row in cal.itertuples()
]
rows = []
for row in test.sort_values("simulated_alert_bjt").itertuples():
    known = sorted((item for item in history if item[0] <= row.simulated_alert_bjt), key=lambda x: x[0])
    recent = np.sort([item[1] for item in known[-22:]])
    n = len(recent)
    rank = math.ceil((n + 1) * 0.95)
    if n != 22 or rank > n:
        raise RuntimeError("Expected 22 already observed calibration events")
    q = float(recent[rank - 1])
    lower = max(0.0, row.lead_pred_h - q)
    upper = min(24.0, row.lead_pred_h + q)
    rows.append(
        {
            "event_id": row.first_event_id,
            "alert_bjt": row.simulated_alert_bjt,
            "arrival_bjt": row.first_arrival_bjt,
            "observed_lead_h": row.lead_hours,
            "predicted_lead_h": row.lead_pred_h,
            "q95_past_only_h": q,
            "interval_lower_h": lower,
            "interval_upper_h": upper,
            "covered": bool(lower <= row.lead_hours <= upper),
            "interval_width_h": upper - lower,
            "known_events_at_alert": len(known),
        }
    )
    history.append((row.first_arrival_bjt, float(row.abs_residual_h)))

result = pd.DataFrame(rows)
result.to_csv(ROOT / "jiangjia_online_interval_2008_2025.csv", index=False, encoding="utf-8-sig")
summary = {
    "method": "Ridge point model fixed from 1998-2001; latest 22 previously arrived event residuals calibrate each subsequent interval",
    "interval_target": "conditional Jiangjia observation-section arrival within 24 h after 2 mm rainfall alert",
    "online_update_rule": "A residual becomes available only after its event arrival; no current or later event is used",
    "2008_2025_events": len(result),
    "2008_2025_covered": int(result.covered.sum()),
    "2008_2025_coverage": float(result.covered.mean()),
    "2008_2025_median_width_h": float(result.interval_width_h.median()),
    "2025_events": int((result.alert_bjt.dt.year == 2025).sum()),
    "2025_covered": int(result.loc[result.alert_bjt.dt.year == 2025, "covered"].sum()),
    "first_q95_h": float(result.q95_past_only_h.iloc[0]),
    "last_q95_h": float(result.q95_past_only_h.iloc[-1]),
    "note": "Prequential observed coverage is descriptive; exchangeability and 95% validity under temporal shift are not established.",
}
(ROOT / "jiangjia_online_interval_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
)
print(json.dumps(summary, ensure_ascii=False, indent=2))
