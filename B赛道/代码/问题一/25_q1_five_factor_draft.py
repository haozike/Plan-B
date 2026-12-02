#!/usr/bin/env python
"""Create the Q1 evidence-ordered five-factor draft from verified outputs.

Run: python B赛道/代码/问题一/25_q1_five_factor_draft.py
Ranks are a declared mechanistic judgment, not model-derived causal coefficients.
AI-assisted draft; team review required before competition submission.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

B = Path(__file__).resolve().parents[2]
BASE = B / "处理后数据" / "问题一"
OUT = BASE / "18_阶段五因素排序"
INPUTS = {
    "static": BASE / "16_源区冰川地形动力背景" / "source_static_drivers.csv",
    "dhdt": BASE / "12_源区边界与误差语义核查" / "paired_raster_diagnostics.csv",
    "temperature": BASE / "07_源区热力背景" / "event_temperature_summary.csv",
    "shortwave": BASE / "09_源区短波辐射核查" / "shortwave_results.csv",
    "precipitation": BASE / "06_源区降水对照" / "event_precip_summary.csv",
    "thaw_proxy": BASE / "17_高海拔融冻代理核查" / "thaw_proxy_results.csv",
}


def one(frame: pd.DataFrame, **conditions) -> pd.Series:
    for key, value in conditions.items():
        frame = frame.loc[frame[key].eq(value)]
    if len(frame) != 1:
        raise ValueError(f"Expected one row for {conditions}, got {len(frame)}")
    return frame.iloc[0]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    data = {name: pd.read_csv(path) for name, path in INPUTS.items()}
    ice_slope = one(data["static"], support="宽源区冰川", field="slope")
    ice_thickness = one(data["static"], support="宽源区冰川", field="thickness")
    dhdt = data["dhdt"].loc[data["dhdt"].support.eq("UNOSAT与RGI6交集")]
    if len(dhdt) != 4 or not (dhdt.dhdt_mean_raw < 0).all():
        raise ValueError("Historical dhdt rows not as expected")
    temperature = one(data["temperature"], grid_elevation_m=4167.0, window_h=168, anchor_hour_bjt=9)
    shortwave = one(data["shortwave"], support="cell_4")
    rain72 = data["precipitation"].loc[data["precipitation"].window_h.eq(72) &
                                          (data["precipitation"].event_mm - 22.3).abs().lt(0.001)]
    if len(rain72) != 1:
        raise ValueError("Missing source rain cross-check")
    thaw = data["thaw_proxy"]
    if len(thaw) != 3 or not thaw.case_zero_crossings.eq(0).all():
        raise ValueError("Thaw-proxy cross-check changed")
    rows = [
        {"rank": 1, "factor": "源区陡坡、破碎岩体与冰岩物源", "event_role": "起动位置与可供崩落的物质",
         "team_evidence": f"附件4宽源区冰川交集{int(ice_slope.valid_pixels)}像元；坡度中位数{ice_slope['median']:.2f}°、冰厚中位数{ice_thickness['median']:.0f} m",
         "external_evidence": "事件研究报告源区地质结构和冰岩崩起动", "evidence_type": "本队静态栅格+事件文献",
         "main_limit": "UNOSAT为未经现场验证的宽源区；未获取精确脱落边界与结构面实测"},
        {"rank": 2, "factor": "沟道松散物夹带与河水参与", "event_role": "冰岩崩向泥石流放大的沿程条件",
         "team_evidence": "本队尚无沿沟水量和侵蚀量的独立复算；源区附近ERA5前72 h非强降水",
         "external_evidence": "中国科学通报与地质灾害事件研究均报告沿程侵蚀夹带，后者还描述河水汇入", "evidence_type": "事件文献为主",
         "main_limit": "河水及饱水物源未获本队独立量测；地质灾害事件研究处于在线排校阶段"},
        {"rank": 3, "factor": "长期冰川退缩与冰岩结构变化", "event_role": "多年尺度源坡预条件",
         "team_evidence": "附件3四期RGI交集高程变化率均值均为负；原始值" + ", ".join(f"{x:.3f}" for x in dhdt.dhdt_mean_raw),
         "external_evidence": "事件研究提出冰川退缩和长期增温共同预条件", "evidence_type": "本队历史栅格+事件文献",
         "main_limit": "误差栅格语义未核准；2020—2026年本地变化缺测；不推断显著减薄或加速"},
        {"rank": 4, "factor": "灾前相对偏暖的热力背景", "event_role": "冰岩体与坡面热状态候选影响",
         "team_evidence": f"源区附近ERA5-Land前7 d均温{temperature.event_temperature_c:.2f}°C，历史同季节第{temperature.historical_percentile*100:.2f}百分位",
         "external_evidence": "事件研究未报告单一极端高温触发", "evidence_type": "本队气象格点+事件文献",
         "main_limit": "0.1°格点非源坡实测，热力偏暖不等于坡面融冰量"},
        {"rank": 5, "factor": "灾前向下短波辐射偏高", "event_role": "可能影响冰雪表面能量收支",
         "team_evidence": f"源区附近ERA5格点前24 h {shortwave.case_Wh_m2:.0f} Wh/m²，历史第{shortwave.seasonal_percentile*100:.2f}百分位",
         "external_evidence": "辐射与温度可能相关，未有本事件坡面净能量观测", "evidence_type": "本队气象格点",
         "main_limit": "0.25°水平面短波非坡面净辐射；九格排名差异大；与气温非独立"},
    ]
    result = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT / "five_factor_evidence_draft.csv", index=False, encoding="utf-8-sig")
    manifest = {
        "ranking_type": "Declared mechanistic evidence order for one event; not trained statistical association or causal attribution.",
        "order_rule": "Direct event-chain source and channel conditions, then multiyear preconditioning, then measured/reanalysis antecedent meteorological background. Within each tier distinguish direct/local from coarse/proxy evidence; no numeric weights.",
        "input_sha256": {name: sha256(path) for name, path in INPUTS.items()},
        "event_literature": ["https://jms.imde.ac.cn/en/article/doi/10.1007/s11629-026-1482-y",
                             "https://www.zgdzzhyfzxb.com/article/doi/10.16031/j.cghc.202610008?viewType=HTML",
                             "https://www.sciengine.com/CSB/articleIndex?doi=10.1360%2FCSB-2026-1255"],
        "negative_checks": {"source_era5_72h_rain_percentile": float(rain72.iloc[0].historical_percentile),
                            "high_altitude_proxy_case_zero_crossings": thaw.case_zero_crossings.tolist(),
                            "high_altitude_proxy_above_zero_percentiles": thaw.history_percentile.tolist()},
        "not_selected": ["区域性强降雨", "塔站临灾增湿", "本站风速/层结强异常", "近一周频繁冻融"],
        "limits": "External event literature is not independent replication by this team. Source failure polygon and local water remain unverified. First two literature mechanisms and ranks 3-5 must be labelled by evidence quality in the paper.",
    }
    (OUT / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(result[["rank", "factor", "team_evidence", "evidence_type"]].to_string(index=False)
          .encode("ascii", "backslashreplace").decode("ascii"))


if __name__ == "__main__":
    main()
