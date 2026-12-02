"""Inspect supplied TPCSM HDF5/NetCDF4 grids near the UNOSAT source and port.

The output records raw modeled values and time metadata; RAINNC accumulation
semantics are audited before any rolling-rainfall threshold is calculated.
"""
from __future__ import annotations
import csv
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
GDB=ROOT/"外部数据"/"UNOSAT_FL20260826NPL"/"FL20260826NPL.gdb"
LAYER="UNOSAT_Landsat9_20260826_DetachmentZone"

def dec(value):
    return value.decode() if isinstance(value,(bytes,np.bytes_)) else str(value)

def times(ds):
    units=dec(ds.attrs["units"])
    if not units.startswith("minutes since "):
        raise ValueError(f"Unsupported XTIME units: {units}")
    base=datetime.strptime(units[len("minutes since "):],"%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc)
    return [base+timedelta(minutes=float(m)) for m in ds[:]]

def main():
    meta,_,geoms,_=raw.read(GDB,layer=LAYER,force_2d=True)
    if len(geoms)!=1:raise ValueError("Expected one UNOSAT broad detachment polygon")
    centroid=wkb.loads(geoms[0]).centroid
    locations={"UNOSAT_broad_source_centroid":(centroid.x,centroid.y),
               "port_event_point":(85.37751083772079,28.278553539886374),
               "Gyirong_tower":(85.29,28.86)}
    files={"RAINNC":next(BASE.rglob("dpre_20260822-0827.nc")),
           "T2":next(BASE.rglob("t2_20260822-0826.nc"))}
    OUT.mkdir(parents=True,exist_ok=True)
    report={"locations_lon_lat":locations,"model_kind":"TPCSM numerical simulation, not a direct rain-gauge observation",
            "files":{},"rainnc_semantics":"To be inferred with care; source variable description says accumulated total grid-scale precipitation but local point series must be checked for resets.",
            "event_times_utc":{"port_impact_report":"2026-08-26T02:30:00+00:00","KKN_anomaly_detection":"2026-08-26T02:52:29+00:00"}}
    event_rows=[]
    for variable,path in files.items():
        with h5py.File(path,"r") as f:
            lon=np.asarray(f["XLONG"][:],float);lat=np.asarray(f["XLAT"][:],float)
            t=times(f["XTIME"])
            arr=f[variable]
            locs={}
            for name,(x,y) in locations.items():
                distance=np.hypot((lon-x)*np.cos(np.deg2rad(y)),lat-y)
                row,col=np.unravel_index(np.argmin(distance),distance.shape)
                vals=np.asarray(arr[:,row,col],float)
                locs[name]={"row":int(row),"col":int(col),"grid_lon":float(lon[row,col]),"grid_lat":float(lat[row,col]),
                            "distance_approx_km":float(distance[row,col]*111),
                            "time_series_nonmonotonic_steps":int(np.sum(np.diff(vals)<-1e-6)),
                            "first_value":float(vals[0]),"last_value":float(vals[-1])}
                for ti,value in zip(t,vals):
                    if datetime(2026,8,25,16,tzinfo=timezone.utc)<=ti<=datetime(2026,8,26,6,tzinfo=timezone.utc):
                        event_rows.append({"variable":variable,"location":name,"valid_time_utc":ti.isoformat(),
                                           "valid_time_bjt":ti.astimezone(timezone(timedelta(hours=8))).isoformat(),
                                           "value_source_units":float(value)})
            report["files"][variable]={"path":str(path.relative_to(ROOT)),"START_DATE_attribute":dec(f.attrs.get("START_DATE","")),
                                       "XTIME_units":dec(f["XTIME"].attrs["units"]),"time_count":len(t),
                                       "first_utc":t[0].isoformat(),"last_utc":t[-1].isoformat(),
                                       "field_units":dec(arr.attrs.get("units","")),
                                       "field_description":dec(arr.attrs.get("description","")),
                                       "grid_shape":list(lon.shape),"grid_spacing_m_attribute":float(np.asarray(f.attrs["DX"])[0]),
                                       "locations":locs}
    with (OUT/"TPCSM事件窗原值.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(event_rows[0]));w.writeheader();w.writerows(event_rows)
    (OUT/"TPCSM时空与变量核验.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
