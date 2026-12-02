#!/usr/bin/env python
"""Audit supplied QC columns and produce an observed-QC==0 view.

QC semantics follow the TPDC Gyirong dataset description: 0 correct, 1
suspicious, 2 erroneous, 4 imputed, 8 missing, 9 unchecked. The view still
needs separate physical plausibility checks and source-area context.
"""
from pathlib import Path

import pandas as pd

B_ROOT = Path(__file__).resolve().parents[2]
SOURCE = B_ROOT / "处理后数据" / "01_数据整理"
OUT = B_ROOT / "处理后数据" / "问题一"
QC_MEANING = {0: "correct", 1: "suspicious", 2: "erroneous", 4: "imputed", 8: "missing", 9: "unchecked"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    master = pd.read_csv(SOURCE / "小时数据.csv", low_memory=False)
    dictionary = pd.read_csv(SOURCE / "字段说明.csv", low_memory=False).fillna("")
    time_col = master.columns[0]
    view = master[[time_col]].copy()
    rows = []
    for rec in dictionary.to_dict("records"):
        if rec["role"] != "measurement":
            continue
        col = rec["column"]
        qc_col = rec["paired_qc_column"]
        value = pd.to_numeric(master[col], errors="coerce")
        if qc_col:
            if qc_col not in master:
                raise KeyError(f"Missing paired QC column {qc_col} for {col}")
            qc = pd.to_numeric(master[qc_col], errors="coerce")
            clean = value.where(qc.eq(0))
            view[col] = clean
            for code, idx in qc.groupby(qc, dropna=False).groups.items():
                selected = value.loc[idx]
                rows.append({
                    "variable": col, "paired_qc": qc_col,
                    "qc_code": "missing" if pd.isna(code) else str(int(code)),
                    "qc_meaning": "missing code" if pd.isna(code) else QC_MEANING.get(int(code), "unknown code"),
                    "rows": len(selected), "numeric_values": int(selected.notna().sum()),
                    "missing_values": int(selected.isna().sum()),
                    "qc0_only_retained": int(selected.notna().sum()) if code == 0 else 0,
                    "quality_status": "QC semantics from TPDC dataset description; physical plausibility not independently verified",
                })
        else:
            rows.append({
                "variable": col, "paired_qc": "", "qc_code": "no paired QC",
                "qc_meaning": "not available",
                "rows": len(value), "numeric_values": int(value.notna().sum()),
                "missing_values": int(value.isna().sum()), "qc0_only_retained": 0,
                "quality_status": "no paired QC; excluded from QC=0 view",
            })
    pd.DataFrame(rows).to_csv(OUT / "qc_alignment_report.csv", index=False, encoding="utf-8-sig")
    view.to_csv(OUT / "qc0_only_provisional.csv", index=False, encoding="utf-8-sig")
    report = pd.DataFrame(rows)
    print("paired variables", report.loc[report.paired_qc.ne(""), "variable"].nunique())
    print("unpaired variables", report.loc[report.paired_qc.eq(""), "variable"].nunique())
    print(report.groupby("qc_code", dropna=False)[["rows", "numeric_values", "missing_values"]].sum().to_string())
    print("QC=0 numeric retained", int(view.drop(columns=[time_col]).notna().sum().sum()))


if __name__ == "__main__":
    main()
