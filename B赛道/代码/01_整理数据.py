"""整理四类小时观测，记录缺测原因，并检查合并结果。"""
# AI辅助：OpenAI工具，具体模型版本未获取，2026-10-24。
from pathlib import Path
from collections import Counter
import hashlib
import json
import platform
import re

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
KINDS = ("MET", "RADM", "SOIL", "FLUX")
BASE = ROOT / "B赛道" / "原始数据" / "附件"
OUT = ROOT / "B赛道" / "处理后数据" / "01_数据整理"
NA_TOKENS = {"nan", "na", "null", "none"}
FLAG_NAMES = {
    0: "numeric_value_preserved_not_quality_certified",
    1: "empty_source_cell",
    2: "explicit_missing_token",
    3: "9999.9_missing_sentinel",
    4: "unrecognized_non_numeric_token",
    5: "source_timestamp_absent",
}


def dump(name, value):
    (OUT / name).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def save_csv(frame, name, index=False):
    frame.to_csv(OUT / name, index=index, encoding="utf-8-sig", date_format="%Y-%m-%d %H:%M:%S")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = BASE
    if not base.is_dir():
        raise FileNotFoundError(base)
    sources, dictionary, quality, measurements, qc_all = [], [], {}, [], []
    tables, flags_tables, raw_tokens = [], [], Counter()
    expected = pd.date_range("2021-01-01", "2026-12-31 23:00", freq="h", name="Timestamp")

    for kind in KINDS:
        paths = sorted(base.rglob(f"{kind}_Gyirong_*.csv"))
        assert len(paths) == 6, (kind, len(paths))
        parts, masks = [], []
        schema = None
        for p in paths:
            raw = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            assert raw.columns[0] == "Timestamp"
            if schema is None:
                schema = list(raw.columns)
            assert list(raw.columns) == schema, f"Schema drift: {p}"
            t = pd.to_datetime(raw.Timestamp, format="mixed", errors="raise")
            assert not t.duplicated().any() and t.is_monotonic_increasing
            assert t.eq(t.dt.floor("h")).all()
            idx = pd.DatetimeIndex(t, name="Timestamp")
            values = pd.DataFrame(index=idx)
            reasons = pd.DataFrame(index=idx)
            sources.append({"file": str(p.relative_to(ROOT)), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                            "rows": len(raw), "start": str(t.min()), "end": str(t.max())})
            for c in raw.columns[1:]:
                name = f"{kind}__{c}"
                s = raw[c].str.strip()
                n = pd.to_numeric(s, errors="coerce")
                is_qc = c.upper().startswith("QC_")
                if is_qc:
                    assert n.notna().all(), (p.name, c)
                    values[name] = n.to_numpy()
                    qc_all.append(name)
                    continue
                flag = np.zeros(len(raw), dtype=np.uint8)
                flag[s.eq("")] = 1
                flag[s.str.lower().isin(NA_TOKENS)] = 2
                # 只处理恰好等于9999.9的值，其他大数值保留，后续单独检查。
                flag[n.eq(9999.9)] = 3
                flag[n.isna().to_numpy() & (flag == 0)] = 4
                for token, count in s[n.isna()].value_counts().items():
                    raw_tokens[(kind, token)] += int(count)
                n = n.mask(flag != 0)
                values[name] = n.to_numpy()
                reasons[name] = flag
            parts.append(values)
            masks.append(reasons)

        group = pd.concat(parts).sort_index()
        mask = pd.concat(masks).sort_index()
        assert group.index.is_unique
        assert group.index.equals(expected), f"Unexpected time coverage: {kind}"
        group = group.reindex(expected)
        mask = mask.reindex(expected).fillna(5).astype("uint8")
        fields = list(mask.columns)
        measurements.extend(fields)
        tables.append(group)
        flags_tables.append(mask)
        valid_any = group[fields].notna().any(axis=1)
        quality[kind] = {
            "rows": len(group), "measurement_columns": len(fields),
            "first_any_numeric": str(group.index[valid_any].min()),
            "last_any_numeric": str(group.index[valid_any].max()),
            "all_measurements_missing_hours": int((~valid_any).sum()),
            "qc_values": {c: {str(k): int(v) for k, v in group[c].value_counts().items()}
                          for c in group if c not in fields},
        }
        qc_lookup = {c.split("__", 1)[1][3:].lower(): c for c in group if c not in fields}
        for c in group:
            original = c.split("__", 1)[1]
            role = "quality_code" if c not in fields else "measurement"
            unit = re.search(r"\((.*)\)$", original)
            qc = qc_lookup.get(original.split("(", 1)[0].lower(), "") if role == "measurement" else ""
            dictionary.append({
                "column": c, "group": kind, "original_name": original, "role": role,
                "unit_as_written": unit.group(1) if unit else "", "paired_qc_column": qc,
                "numeric_present": int(group[c].notna().sum()),
                "missing_fraction_full_index": float(group[c].isna().mean()),
                "minimum_preserved": float(group[c].min()), "maximum_preserved": float(group[c].max()),
                "semantics_status": "unit/name from headers; Beijing time, QC codes and hour-start interval documented separately",
            })

    master = pd.concat(tables, axis=1)
    flags = pd.concat(flags_tables, axis=1)
    assert master.columns.is_unique and flags.columns.is_unique
    assert len(master) == 52584 and len(measurements) == 63
    assert np.array_equal(master[measurements].isna().to_numpy(), flags.ne(0).to_numpy())
    assert not master[measurements].eq(9999.9).any().any()
    assert not flags.eq(4).any().any(), "Unknown nonnumeric token: inspect before proceeding"
    # 回到原始文件逐列比对，确认正常数值和QC没有被改动。
    for src in sources:
        p = ROOT / src["file"]
        raw = pd.read_csv(p, dtype=str, keep_default_na=False)
        idx = pd.DatetimeIndex(pd.to_datetime(raw.Timestamp, format="mixed"))
        kind = p.name.split("_")[0]
        for c in raw.columns[1:]:
            original = pd.to_numeric(raw[c], errors="coerce")
            eligible = original.notna()
            if not c.upper().startswith("QC_"):
                eligible &= ~original.eq(9999.9)
            a = master.loc[idx, f"{kind}__{c}"].to_numpy()[eligible.to_numpy()]
            b = original.to_numpy()[eligible.to_numpy()]
            assert np.array_equal(a, b), (p.name, c, "value changed")

    save_csv(master, "小时数据.csv", index=True)
    save_csv(flags, "缺测标记.csv", index=True)
    save_csv(pd.DataFrame(dictionary), "字段说明.csv")
    monthly = master[measurements].isna().resample("MS").mean()
    save_csv(monthly, "每月缺测率.csv", index=True)
    active = master[measurements].notna().any(axis=1)
    save_csv(master.loc["2026-08-24":"2026-08-27"], "事件前后数据.csv", index=True)
    # 重新读取输出，检查保存后行列、时间和数值是否一致。
    reopened = pd.read_csv(OUT / "小时数据.csv", parse_dates=["Timestamp"])
    assert len(reopened) == len(master) and reopened.Timestamp.is_unique
    assert reopened.columns.tolist() == ["Timestamp"] + master.columns.tolist()
    pd.testing.assert_frame_equal(reopened.set_index("Timestamp"), master, check_dtype=False, check_freq=False,
                                  rtol=1e-12, atol=1e-12)
    report = {
        "rows": len(master), "measurement_columns": len(measurements), "qc_columns": len(set(qc_all)),
        "full_index_start": str(master.index.min()), "full_index_end": str(master.index.max()),
        "first_any_numeric": str(master.index[active].min()), "last_any_numeric": str(master.index[active].max()),
        "all_groups_missing_hours": int((~active).sum()),
        "missing_reasons": {str(k): {"meaning": v, "cells": int(flags.eq(k).sum().sum())} for k, v in FLAG_NAMES.items()},
        "source_nonnumeric_tokens": [{"group": k[0], "token": k[1], "count": v} for k, v in raw_tokens.items()],
        "groups": quality, "timezone": "Asia/Shanghai (UTC+8); original naive timestamps retained",
        "sentinel_policy": "exact 9999.9 masked as missing per attachment 1 description; original files and reason codes preserve reversibility",
        "qc_policy": "all codes retained; TPDC defines 0 correct, 1 suspicious, 2 erroneous, 4 imputed, 8 missing, 9 unchecked",
        "processing": "no learned fitting, interpolation, filling, clipping, rescaling, filtering or labels",
        "checks": "passed: schemas, continuous hourly index, unique timestamps, source values, missing masks and CSV roundtrip",
        "environment": {"python": platform.python_version(), "pandas": pd.__version__, "numpy": np.__version__},
    }
    dump("原始文件记录.json", sources)
    dump("检查记录.json", report)
    text = f"""# 数据整理结果

本次处理24个原始CSV，合并后共{len(master):,}行，包含63个观测量和37个QC字段。
时间列沿用原始记录。数据说明给出北京时间与QC代码定义；用户确认整点记录代表随后一小时。

按当前缺测处理规则，至少一个观测量有数值的时段为{report['first_any_numeric']}至{report['last_any_numeric']}。
全部观测量均缺测的小时共{report['all_groups_missing_hours']:,}个。
这只说明数值存在，不代表数值已通过物理质量检验。

处理规则：NaN/NAN转为空值；9999.9按附件说明作为缺测处理，并保留原因标记。
原始文件未修改。未填补、插值、标准化或裁剪数值，也未删除非零QC对应的观测。
缺测标记0表示保留原数值，1表示空白，2表示缺测字符串，3表示9999.9，4表示其他非数值，5表示缺少时间记录。
不能把标记0当作质量合格。

已通过：时间连续性、重复时间、各年字段一致性、原值比对、缺测标记一致性和输出回读检查。
事件前后数据只是2026年8月24日至27日的原始观测摘录，不是训练集或已构建的预测特征。
本步没有训练模型、生成事件标签或评估预报成绩。
"""
    (OUT / "整理结果.md").write_text(text, encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in {"groups", "source_nonnumeric_tokens"}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
