#!/usr/bin/env python
"""Read-only cross-check of supplied Trae cleaned station files against B Q1 records.

Run: python B赛道/代码/问题一/22_crosscheck_trae_clean.py
Does not modify the supplied cleaned CSVs. AI-assisted draft; team review required.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
B = ROOT / "B赛道"
TRAE = ROOT / "2026年MathorCup大数据挑战赛-赛道A初赛" / "trae清洗后数据及数据质量报告"
FILES = {
    "MET": TRAE / "01_清洗后数据" / "MET_clean_2021-2026.csv",
    "RADM": TRAE / "01_清洗后数据" / "RADM_clean_2021-2026.csv",
    "SOIL": TRAE / "01_清洗后数据" / "SOIL_clean_2021-2026.csv",
    "FLUX": TRAE / "01_清洗后数据" / "FLUX_clean_2021-2023.csv",
}
REPORT = TRAE / "02_数据质量报告" / "数据质量报告.md"
STATS = TRAE / "02_数据质量报告" / "quality_stats.csv"
PREPARED = B / "处理后数据" / "问题一" / "prepared_hourly.csv"
OUT = B / "处理后数据" / "问题一" / "15_外来清洗数据核查"
EVENT_START = pd.Timestamp("2026-08-23 10:00")
EVENT_END = pd.Timestamp("2026-08-26 09:00")
Q1_FIELDS = {
    "MET": [("Ta_2m(degree C)", "QC_Ta_2m", 0.01),
            ("Ta_20m(degree C)", "QC_Ta_20m", 0.01),
            ("WS_20m(m/s)", "QC_WS_20m", 0.01),
            ("Precip(mm)", None, 0.01)],
    "RADM": [("Rsd(W/m2)", "QC_Rsd", 0.01),
             ("Rsu(W/m2)", "QC_rsu", 0.01),
             ("Rld(W/m2)", "QC_rld", 0.01),
             ("Rlu(W/m2)", "QC_rlu", 0.01)],
    "SOIL": [("VWC_0.1m(m3/m3)", "QC_VWC_0.1m", 0.0001),
             ("VWC_0.2m(m3/m3)", "QC_VWC_0.2m", 0.0001)],
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def main() -> None:
    source = pd.read_csv(PREPARED, low_memory=False)
    source["Timestamp"] = pd.to_datetime(source["Timestamp"])
    if source.Timestamp.duplicated().any():
        raise ValueError("Duplicate timestamp in B prepared data")
    source = source.set_index("Timestamp")
    outputs = []
    details = []
    q1_checks = []
    for dataset, path in FILES.items():
        cleaned = pd.read_csv(path, low_memory=False)
        cleaned["Timestamp"] = pd.to_datetime(cleaned["Timestamp"])
        if cleaned.Timestamp.duplicated().any():
            raise ValueError(f"Duplicate timestamp in {path}")
        cleaned = cleaned.set_index("Timestamp")
        cols = [c for c in cleaned.columns if c != "IMPUTED"]
        shared = [c for c in cols if f"{dataset}__{c}" in source.columns]
        missing_in_source = [c for c in cols if c not in shared]
        aligned = source.reindex(cleaned.index)
        if aligned.filter(regex=f"^{dataset}__").isna().all(axis=1).all():
            raise ValueError(f"No matching B source values for {dataset}")
        changed, deleted, filled, qc_mismatch = 0, 0, 0, 0
        event_changed, event_deleted, event_filled = 0, 0, 0
        for col in shared:
            original = pd.to_numeric(aligned[f"{dataset}__{col}"], errors="coerce")
            revised = pd.to_numeric(cleaned[col], errors="coerce")
            finite_both = original.notna() & revised.notna()
            neq = finite_both & ~np.isclose(original.fillna(0), revised.fillna(0), rtol=1e-9, atol=1e-8)
            drop = original.notna() & revised.isna()
            fill = original.isna() & revised.notna()
            in_event = (cleaned.index >= EVENT_START) & (cleaned.index <= EVENT_END)
            if col.startswith("QC_") or col.startswith("QC"):
                qc_mismatch += int((neq | drop | fill).sum())
                continue
            changed += int(neq.sum())
            deleted += int(drop.sum())
            filled += int(fill.sum())
            event_changed += int((neq & in_event).sum())
            event_deleted += int((drop & in_event).sum())
            event_filled += int((fill & in_event).sum())
            if (neq | drop | fill).any():
                details.append({"dataset": dataset, "variable": col, "changed": int(neq.sum()),
                                "deleted": int(drop.sum()), "filled": int(fill.sum()),
                                "event_changed": int((neq & in_event).sum()),
                                "event_deleted": int((drop & in_event).sum()),
                                "event_filled": int((fill & in_event).sum())})
        outputs.append({
            "dataset": dataset, "cleaned_rows": len(cleaned), "first": cleaned.index.min().isoformat(),
            "last": cleaned.index.max().isoformat(), "shared_columns": len(shared),
            "columns_not_in_B_prepared": missing_in_source,
            "cleaned_nonzero_imputed_rows": int(pd.to_numeric(cleaned.get("IMPUTED", pd.Series(index=cleaned.index, dtype=float)), errors="coerce").fillna(0).ne(0).sum()),
            "value_changed": changed, "value_deleted": deleted, "value_filled": filled,
            "qc_code_mismatch": qc_mismatch,
            "event_changed": event_changed, "event_deleted": event_deleted, "event_filled": event_filled,
        })
        for variable, qc_name, tolerance in Q1_FIELDS.get(dataset, []):
            original = pd.to_numeric(aligned[f"{dataset}__{variable}"], errors="coerce")
            revised = pd.to_numeric(cleaned[variable], errors="coerce")
            case = (cleaned.index >= EVENT_START) & (cleaned.index <= EVENT_END)
            history = ((cleaned.index.year >= 2021) & (cleaned.index.year <= 2025) &
                       (cleaned.index.strftime("%m-%d") >= "08-09") &
                       (cleaned.index.strftime("%m-%d") <= "09-10"))
            accepted = (pd.to_numeric(aligned[f"{dataset}__{qc_name}"], errors="coerce").eq(0)
                        if qc_name else pd.Series(True, index=cleaned.index))
            abs_delta = (original - revised).abs()
            material = original.notna() & revised.notna() & abs_delta.gt(tolerance)
            dropped = original.notna() & revised.isna()
            inserted = original.isna() & revised.notna()
            q1_checks.append({"dataset": dataset, "variable": variable, "qc_rule": qc_name or "无配对QC",
                              "material_threshold": tolerance,
                              "all_numeric_differences_gt_threshold": int(material.sum()),
                              "qc0_material_differences": int((material & accepted).sum()),
                              "qc0_deleted": int((dropped & accepted).sum()),
                              "qc0_inserted": int((inserted & accepted).sum()),
                              "qc0_material_in_history_season": int((material & accepted & history).sum()),
                              "qc0_deleted_in_history_season": int((dropped & accepted & history).sum()),
                              "qc0_inserted_in_history_season": int((inserted & accepted & history).sum()),
                              "event_material_differences": int((material & case).sum()),
                              "event_deleted": int((dropped & case).sum()),
                              "event_inserted": int((inserted & case).sum()),
                              "event_max_abs_delta": float(abs_delta.loc[case].max()) if abs_delta.loc[case].notna().any() else None})
    raw_flux_event = source.loc[EVENT_START:EVENT_END, ["FLUX__H(W/m2)", "FLUX__LE(W/m2)",
                                                        "FLUX__USTAR(m/s)", "FLUX__TKE(m2/s2)"]]
    result = {
        "question": "B赛道问题一", "source_folder": str(TRAE),
        "input_sha256": {p.name: digest(p) for p in [PREPARED, REPORT, STATS, *FILES.values()]},
        "event_window": [EVENT_START.isoformat(), EVENT_END.isoformat()],
        "comparisons": outputs,
        "question1_key_variable_checks": q1_checks,
        "B_original_2026_event_FLUX_valid_hours": raw_flux_event.notna().sum().to_dict(),
        "cleaning_script_present_in_trae_folder": (TRAE / "scripts" / "clean_obs.py").exists(),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "crosscheck.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(details).sort_values(["dataset", "variable"]).to_csv(
        OUT / "variable_differences.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(q1_checks).to_csv(OUT / "question1_key_variable_checks.csv", index=False, encoding="utf-8-sig")
    for row in outputs:
        print(row)
    print("B event FLUX valid hours:", result["B_original_2026_event_FLUX_valid_hours"])
    print(pd.DataFrame(q1_checks).to_string(index=False))
    print("Trae cleaning script present:", result["cleaning_script_present_in_trae_folder"])


if __name__ == "__main__":
    main()
