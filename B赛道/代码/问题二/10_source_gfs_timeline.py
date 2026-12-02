"""Nearest full-grid GFS forecast timeline for the provisional source anchor."""
from __future__ import annotations
import csv
import json
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/"外部数据"/"问题2"
OUT=ROOT/"处理后数据"/"问题二"
LON,LAT=85.515,28.271
FILES={"precip":next(BASE.rglob("*_地表与整层_全裁剪网格.csv")),
       "convection":next(BASE.rglob("*_强对流与模式雷达反射率*_全裁剪网格.csv"))}
VARS={"precip":["precipitation_rate","total_precipitation_6h","total_precipitation_since_initialization","precipitable_water"],
      "convection":["composite_reflectivity","surface_cape","surface_cin","surface_wind_gust"]}
EVENT_CUTOFF=datetime(2026,8,26,10,30) # 已报道的口岸受灾时刻，并非已确认的源区起动时刻。

def main():
    report={"anchor_lon_lat":[LON,LAT],"anchor_status":"provisional source catalog coordinate",
            "forecast_initialization_bjt":"2026-08-25 08:00:00",
            "event_cutoff_note":"2026-08-26 10:30 BJT is reported port impact; 14:00 forecast valid time is after this cutoff",
            "datasets":{}}
    for kind,path in FILES.items():
        with path.open(encoding="utf-8-sig",newline="") as f:rows=list(csv.DictReader(f))
        coords={(float(r["longitude"]),float(r["latitude"])) for r in rows}
        nearest=min(coords,key=lambda p:(p[0]-LON)**2+(p[1]-LAT)**2)
        chosen=sorted((r for r in rows if (float(r["longitude"]),float(r["latitude"]))==nearest),key=lambda r:r["valid_time_beijing"])
        series=[]
        for r in chosen:
            t=datetime.strptime(r["valid_time_beijing"],"%Y-%m-%d %H:%M:%S")
            item={"valid_time_bjt":r["valid_time_beijing"],"forecast_hour":int(r["forecast_hour"]),
                  "strictly_before_port_impact":bool(t<EVENT_CUTOFF)}
            item.update({v:float(r[v]) if r.get(v) not in (None,"") else None for v in VARS[kind]})
            series.append(item)
        report["datasets"][kind]={"file":str(path.relative_to(ROOT)),"rows":len(rows),"nearest_grid_lon_lat":list(nearest),
                                  "anchor_to_center_lat_diff_deg":LAT-nearest[1],"series":series}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"GFS候选源区全网格时间线.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:{"nearest_grid_lon_lat":v["nearest_grid_lon_lat"],
                         "aug26_morning":[x for x in v["series"] if x["valid_time_bjt"].startswith("2026-08-26") and x["forecast_hour"] in (18,24,30)]}
                      for k,v in report["datasets"].items()},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
