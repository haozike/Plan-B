"""Compute pre-event hourly TPCSM precipitation windows after verifying CDO differencing."""
from __future__ import annotations
import json
import sys
from datetime import datetime,timedelta,timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"环境"/"b_deps"))
import h5py  # noqa: E402
from pyogrio import raw  # noqa: E402
from shapely import wkb  # noqa: E402

BASE=ROOT/"外部数据"/"问题2"/"TPCSM"
OUT=ROOT/"处理后数据"/"问题二"
FILE=next(BASE.rglob("dpre_20260822-0827.nc"))
GDB=ROOT/"外部数据"/"UNOSAT_FL20260826NPL"/"FL20260826NPL.gdb"

def decode(x):return x.decode() if isinstance(x,(bytes,np.bytes_)) else str(x)

def main():
    _,_,g,_=raw.read(GDB,layer="UNOSAT_Landsat9_20260826_DetachmentZone",force_2d=True)
    centroid=wkb.loads(g[0]).centroid
    places={"UNOSAT_source_centroid":(centroid.x,centroid.y),
            "TPDC_port_point":(85.37751083772079,28.278553539886374),
            "Gyirong_tower":(85.29,28.86)}
    cutoff=datetime(2026,8,26,10,0,tzinfo=timezone(timedelta(hours=8)))
    with h5py.File(FILE,"r") as f:
        history=decode(f.attrs["history"])
        if "cdo -sub" not in history or "rainnc_2026-08-22_01.nc" not in history:
            raise ValueError("No documented hourly differencing in file history")
        xunits=decode(f["XTIME"].attrs["units"])
        base=datetime.strptime(xunits.removeprefix("minutes since "),"%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
        times=[(base+timedelta(minutes=float(v))).astimezone(cutoff.tzinfo) for v in f["XTIME"][:]]
        if any((b-a)!=timedelta(hours=1) for a,b in zip(times,times[1:])):
            raise ValueError("Unexpected non-hourly TPCSM series")
        lon=np.asarray(f["XLONG"][:],float);lat=np.asarray(f["XLAT"][:],float)
        result={"source_file":str(FILE.relative_to(ROOT)),
                "derivation":"File history shows CDO subtraction of consecutive WRF RAINNC cumulative fields; values are modeled hourly increments ending at XTIME.",
                "spatial_resolution_m_attribute":float(np.asarray(f.attrs["DX"])[0]),
                "cutoff_bjt":cutoff.isoformat(),"places":{}}
        for name,(x,y) in places.items():
            distance=np.hypot((lon-x)*np.cos(np.deg2rad(y)),lat-y)
            row,col=np.unravel_index(np.argmin(distance),distance.shape)
            rain=np.asarray(f["RAINNC"][:,row,col],float)
            series={t:v for t,v in zip(times,rain)}
            if np.any(rain < -1e-4):raise ValueError(f"Material negative hourly increments at {name}")
            place={"nearest_grid_lon_lat":[float(lon[row,col]),float(lat[row,col])],
                   "distance_approx_km":float(distance[row,col]*111),
                   "negative_increment_count":int(np.sum(rain<0))}
            for hours in (1,3,6,12,24):
                window=[cutoff-timedelta(hours=k) for k in range(hours)]
                vals=[series.get(t) for t in window]
                place[f"prior_{hours}h_total_mm"]=float(sum(vals)) if all(v is not None for v in vals) else None
                place[f"prior_{hours}h_max_hour_mm"]=float(max(vals)) if all(v is not None for v in vals) else None
            result["places"][name]=place
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"TPCSM事件前降水窗口.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
