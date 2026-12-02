"""Audit the supplied catchment attribute table and deterministic columns."""
from __future__ import annotations
import csv
import json
import sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "环境" / "b_deps"))
import shapefile  # noqa: E402

SHP = next((ROOT / "原始数据" / "附件").glob("（6）*/*/*.shp"))
OUT = ROOT / "处理后数据" / "问题二"
NAMES = ["Name", "Code", "Area", "DisFrmFlt", "沟比降", "主沟长", "高差",
         "沟口H", "高程Max", "类型", "频率", "有无_Fan", "解译Time", "影像Time"]

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    src = shapefile.Reader(str(SHP), encoding="gbk", encodingErrors="replace")
    fields = [f[0] for f in src.fields[1:]]
    rows = [{"catchment_id": i, **{k: str(record[fields.index(k)]) for k in NAMES}}
            for i, record in enumerate(src.records(), 1)]
    with (OUT / "历史流域属性核验.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    vals = lambda k: np.array([float(r[k]) for r in rows])
    relief_error = np.abs(vals("高差") - (vals("高程Max")-vals("沟口H")))
    gradient_error = np.abs(vals("沟比降") - vals("高差")/vals("主沟长"))
    types = sorted(set(r["类型"] for r in rows))
    by_type = {t: {"n": sum(r["类型"] == t for r in rows),
                   "area_median_source_units": float(np.median([float(r["Area"]) for r in rows if r["类型"] == t])),
                   "relief_median_m": float(np.median([float(r["高差"]) for r in rows if r["类型"] == t])),
                   "gradient_median": float(np.median([float(r["沟比降"]) for r in rows if r["类型"] == t]))}
               for t in types}
    report = {"catchment_count": len(rows),
              "mechanism_counts": dict(Counter(r["类型"] for r in rows)),
              "frequency_grade_counts": dict(Counter(r["频率"] for r in rows)),
              "mechanism_descriptives": by_type,
              "relief_equals_max_elevation_minus_mouth_elevation": bool(np.max(relief_error)<1e-9),
              "gradient_equals_relief_divided_by_main_gully_length": bool(np.max(gradient_error)<1e-9),
              "max_relief_difference": float(np.max(relief_error)),
              "max_gradient_difference": float(np.max(gradient_error)),
              "interpretation": "Catchment attributes and mechanism/frequency categories; no dated occurrence labels or verified non-events. Mechanism comparison is descriptive, not a trigger threshold or prediction accuracy."}
    (OUT / "历史流域属性审计.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

if __name__ == "__main__": main()
