"""Compare TPCSM 2 m temperature with the QC-filtered Gyirong tower hours."""
from __future__ import annotations
import csv
import json
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"处理后数据"/"问题二"
MODEL=BASE/"TPCSM事件窗原值.csv"
STATION=BASE/"站点小时候选特征.csv"

def main():
    with MODEL.open(encoding="utf-8-sig",newline="") as f:
        model={r["valid_time_bjt"][:19].replace("T"," "):float(r["value_source_units"])-273.15
               for r in csv.DictReader(f) if r["variable"]=="T2" and r["location"]=="Gyirong_tower"}
    with STATION.open(encoding="utf-8-sig",newline="") as f:
        obs={r["time_start_bjt"]:float(r["air_temp_2m_c"])
             for r in csv.DictReader(f) if r["air_temp_2m_c"] and r["air_temp_2m_c_qc"]=="0"}
    times=sorted(t for t in model.keys()&obs.keys() if "2026-08-26 00:00:00"<=t<="2026-08-26 10:00:00")
    rows=[{"time_bjt":t,"model_t2_c":model[t],"station_t2_c":obs[t],"model_minus_station_c":model[t]-obs[t]} for t in times]
    if not rows:raise ValueError("No overlap for TPCSM–tower comparison")
    with (BASE/"TPCSM与县城站气温对照.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    d=[r["model_minus_station_c"] for r in rows]
    report={"window_bjt":"2026-08-26 00:00–10:00 inclusive","overlap_hours":len(rows),
            "mean_bias_c":sum(d)/len(d),"mae_c":sum(abs(x) for x in d)/len(d),
            "model_grid":"nearest to Gyirong tower, not source glacier",
            "caveat":"Station timestamp support (instant/hourly average) and model grid elevation differ; this is a rough local consistency check, not source-area validation."}
    (BASE/"TPCSM县城站气温对照摘要.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
