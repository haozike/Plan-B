"""Chronological Jiangjia rainfall-alert benchmark with conditional time intervals."""

from datetime import datetime
from pathlib import Path
import json
import math

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


ROOT = Path(__file__).resolve().parents[2] / "处理后数据" / "问题三" / "蒋家沟"
INPUT = ROOT / "mayiping_storm_alerts_2mm_6hgap.csv"
frame = pd.read_csv(INPUT, dtype={"first_event_id": str})
frame["simulated_alert_bjt"] = pd.to_datetime(frame["simulated_alert_bjt"])
frame["first_arrival_bjt"] = pd.to_datetime(frame["first_arrival_bjt"])
FEATURES = [
    "rain_1h_mm",
    "rain_6h_mm",
    "rain_24h_mm",
    "rain_72h_mm",
    "elapsed_storm_hours",
]
for feature in FEATURES:
    frame[feature] = np.log1p(frame[feature].clip(lower=0))

train = frame[frame.year.between(1998, 2001)].copy()
cal = frame[frame.year.between(2002, 2007)].copy()
test = frame[frame.year.between(2008, 2024)].copy()
external_2025 = frame[frame.year == 2025].copy()

occurrence = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=2000))
occurrence.fit(train[FEATURES], train.event_within_24h)
for part in (train, cal, test, external_2025):
    part["p_event_24h"] = occurrence.predict_proba(part[FEATURES])[:, 1]

candidate_thresholds = np.unique(
    np.r_[0.0, np.quantile(cal.p_event_24h, np.linspace(0, 1, 101)), 1.0]
)
allowed = [
    threshold
    for threshold in candidate_thresholds
    if (
        (
            (cal.p_event_24h >= threshold)
            & (cal.event_within_24h == 1)
        ).sum()
        / max(1, (cal.event_within_24h == 1).sum())
        >= 0.8
    )
]
warning_threshold = float(max(allowed))


def unique_positive(part: pd.DataFrame) -> pd.DataFrame:
    return (
        part[part.event_within_24h == 1]
        .sort_values("simulated_alert_bjt")
        .drop_duplicates("first_event_id", keep="first")
        .copy()
    )


train_pos = unique_positive(train)
cal_pos = unique_positive(cal)
test_pos = unique_positive(test)
external_2025_pos = unique_positive(external_2025)
lead_model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
lead_model.fit(train_pos[FEATURES], train_pos.lead_hours)
for part in (train_pos, cal_pos, test_pos, external_2025_pos):
    part["lead_pred_h"] = np.clip(lead_model.predict(part[FEATURES]), 0, 24)

residuals = np.sort(np.abs(cal_pos.lead_hours - cal_pos.lead_pred_h).to_numpy())
alpha = 0.05
rank = math.ceil((len(residuals) + 1) * (1 - alpha))
if rank > len(residuals):
    raise RuntimeError("Not enough independent calibration events for a finite 95% interval")
q95 = float(residuals[rank - 1])
for part in (cal_pos, test_pos, external_2025_pos):
    part["lead_lower_h"] = np.clip(part.lead_pred_h - q95, 0, 24)
    part["lead_upper_h"] = np.clip(part.lead_pred_h + q95, 0, 24)
    part["covered"] = (
        (part.lead_hours >= part.lead_lower_h)
        & (part.lead_hours <= part.lead_upper_h)
    )
    part["interval_width_h"] = part.lead_upper_h - part.lead_lower_h
    part["predicted_arrival_start_bjt"] = (
        part.simulated_alert_bjt
        + pd.to_timedelta(part.lead_lower_h, unit="h")
    )
    part["predicted_arrival_end_bjt"] = (
        part.simulated_alert_bjt
        + pd.to_timedelta(part.lead_upper_h, unit="h")
    )

test["warn"] = test.p_event_24h >= warning_threshold
external_2025["warn"] = external_2025.p_event_24h >= warning_threshold
cal["warn"] = cal.p_event_24h >= warning_threshold
test_event_total = int(
    pd.read_csv(ROOT / "jiangjia_event_arrivals.csv")
    .assign(year=lambda x: x.event_id.astype(str).str[:4].astype(int))
    .year.between(2008, 2024)
    .sum()
)
test_warned_event_ids = set(
    test.loc[(test.warn) & (test.event_within_24h == 1), "first_event_id"]
)

summary = {
    "target": "first debris-flow arrival at Jiangjia observation section within 24 h of a Mayiping 2 mm rainfall-storm alert",
    "timezone": "Asia/Shanghai (UTC+8)",
    "model_features": FEATURES,
    "train_years": [1998, 2001],
    "calibration_years": [2002, 2007],
    "test_years": [2008, 2024],
    "train_storms": len(train),
    "train_positive_storms": int(train.event_within_24h.sum()),
    "train_unique_events": len(train_pos),
    "calibration_storms": len(cal),
    "calibration_positive_storms": int(cal.event_within_24h.sum()),
    "calibration_unique_events": len(cal_pos),
    "test_storms": len(test),
    "test_positive_storms": int(test.event_within_24h.sum()),
    "test_unique_positive_events": len(test_pos),
    "test_documented_events": test_event_total,
    "warning_threshold": warning_threshold,
    "warning_test_storms": int(test.warn.sum()),
    "warning_test_true_storms": int((test.warn & (test.event_within_24h == 1)).sum()),
    "warning_test_false_storms": int((test.warn & (test.event_within_24h == 0)).sum()),
    "warning_test_unique_events": len(test_warned_event_ids),
    "warning_test_event_recall": len(test_warned_event_ids) / test_event_total,
    "warning_test_median_lead_h": float(
        test.loc[test.warn & (test.event_within_24h == 1), "lead_hours"].median()
    ),
    "test_auc": float(roc_auc_score(test.event_within_24h, test.p_event_24h)),
    "test_ap": float(average_precision_score(test.event_within_24h, test.p_event_24h)),
    "test_brier": float(brier_score_loss(test.event_within_24h, test.p_event_24h)),
    "test_constant_train_rate_brier": float(
        brier_score_loss(
            test.event_within_24h,
            np.full(len(test), train.event_within_24h.mean()),
        )
    ),
    "external_2025": {
        "storms": len(external_2025),
        "positive_storms": int(external_2025.event_within_24h.sum()),
        "documented_events": int(
            pd.read_csv(ROOT / "jiangjia_event_arrivals.csv")
            .arrival_time_bjt.str.startswith("2025-").sum()
        ),
        "warning_storms": int(external_2025.warn.sum()),
        "warning_true_storms": int(
            (external_2025.warn & (external_2025.event_within_24h == 1)).sum()
        ),
        "warning_false_candidate_storms": int(
            (external_2025.warn & (external_2025.event_within_24h == 0)).sum()
        ),
        "warning_unique_events": int(
            external_2025.loc[
                external_2025.warn & (external_2025.event_within_24h == 1),
                "first_event_id",
            ].nunique()
        ),
        "auc": float(roc_auc_score(external_2025.event_within_24h, external_2025.p_event_24h)),
        "average_precision": float(average_precision_score(external_2025.event_within_24h, external_2025.p_event_24h)),
        "interval_matched_events": len(external_2025_pos),
        "interval_covered_events": int(external_2025_pos.covered.sum()),
        "interval_median_width_h": float(external_2025_pos.interval_width_h.median()),
    },
    "interval_kind": "95% split-conformal conditional on a documented arrival within 24 h of the 2 mm rain alert; clipped to [0,24] h",
    "interval_calibration_q95_absolute_residual_h": q95,
    "interval_test_event_count": len(test_pos),
    "interval_test_covered_events": int(test_pos.covered.sum()),
    "interval_test_empirical_coverage": float(test_pos.covered.mean()),
    "interval_test_median_width_h": float(test_pos.interval_width_h.median()),
    "interval_test_mean_width_h": float(test_pos.interval_width_h.mean()),
    "critical_limitations": [
        "Arrival at Jiangjia observation section is not initiation at the source.",
        "Mayiping instrument uptime is not fully documented; unlabeled storms are not verified no-event periods.",
        "The 2006 and 2024 gauge changes and changing observation effort create temporal shift.",
        "Only Jiangjia test-event coverage is measured, not Gyirong coverage.",
    ],
}

out = ROOT / "jiangjia_warning_test_predictions.csv"
test.to_csv(out, index=False, encoding="utf-8-sig")
time_out = ROOT / "jiangjia_arrival_interval_test_events.csv"
test_pos.to_csv(time_out, index=False, encoding="utf-8-sig")
external_2025.to_csv(
    ROOT / "jiangjia_warning_2025_predictions.csv", index=False, encoding="utf-8-sig"
)
external_2025_pos.to_csv(
    ROOT / "jiangjia_arrival_interval_2025_events.csv", index=False, encoding="utf-8-sig"
)
json_out = ROOT / "jiangjia_warning_model_summary.json"
json_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=2))
