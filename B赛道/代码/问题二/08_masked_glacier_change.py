"""Audit glacier-only dh/dt near the provisional event-source catalog point."""
from __future__ import annotations
import json
import sys
from pathlib import Path
import numpy as np
import shapely
from shapely.geometry import Point, box, shape
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"环境"/"b_deps"))
import shapefile  # noqa: E402
BASE=ROOT/"原始数据"/"附件"
OUT=ROOT/"处理后数据"/"问题二"
LON,LAT=85.515,28.271
RGI=next(BASE.glob("（3）*/**/RGI_V6*.shp"))
RASTERS=sorted(BASE.glob("（3）*/**/dhdt_GCS/N28E085*.tif"))

def main():
    if len(RASTERS)!=4: raise ValueError("Need four 5-year dh/dt rasters")
    r=shapefile.Reader(str(RGI),encodingErrors="replace")
    search=box(LON-.04,LAT-.04,LON+.04,LAT+.04)
    nearby=[shape(s.__geo_interface__) for s in r.shapes() if shape(s.__geo_interface__).intersects(search)]
    if not nearby: raise ValueError("No glacier boundaries near candidate")
    glaciers=shapely.union_all(nearby)
    point=Point(LON,LAT)
    report={"candidate_lon_lat":[LON,LAT],"rgi_version":"6",
            "candidate_inside_rgi_glacier":bool(glaciers.covers(point)),
            "nearest_glacier_distance_deg":float(glaciers.distance(point)),
            "distance_note":"Degree distance is a rough spatial check, not a metric distance.",
            "rate_unit_status":"Unverified in local documentation; do not report as m/year or accumulate.",
            "samples":[]}
    for path in RASTERS:
        with Image.open(path) as im:
            arr=np.asarray(im,dtype=np.float32); sx,sy=map(float,im.tag_v2[33550][:2]);
            x0,y0=float(im.tag_v2[33922][3]),float(im.tag_v2[33922][4]);nodata=float(im.tag_v2.get(42113,-9999))
        row=int(np.floor((y0-LAT)/sy));col=int(np.floor((LON-x0)/sx))
        entry={"period":next(part.split("rgi60_")[-1] for part in path.parts if "rgi60_" in part),
               "point_has_dhdt":bool(np.isfinite(arr[row,col]) and arr[row,col]!=nodata)}
        for radius in (500,1000,2000):
            ry=int(np.ceil(radius/(111000*sy)));rx=int(np.ceil(radius/(111000*np.cos(np.deg2rad(LAT))*sx)))
            r0,r1=max(0,row-ry),min(arr.shape[0],row+ry+1)
            c0,c1=max(0,col-rx),min(arr.shape[1],col+rx+1)
            rr,cc=np.mgrid[r0:r1,c0:c1]
            xx=x0+(cc+.5)*sx;yy=y0-(rr+.5)*sy
            # 使用圆形距离窗口，仅保留RGI冰川轮廓内像元。
            distance=np.hypot((xx-LON)*111000*np.cos(np.deg2rad(LAT)),(yy-LAT)*111000)
            mask=(distance<=radius)&shapely.contains_xy(glaciers,xx,yy)
            mask &= np.isfinite(arr[r0:r1,c0:c1])&(arr[r0:r1,c0:c1]!=nodata)
            v=arr[r0:r1,c0:c1][mask]
            entry[f"glacier_valid_pixels_{radius}m"]=int(v.size)
            entry[f"glacier_median_dhdt_{radius}m_source_units"]=float(np.median(v)) if v.size else None
            entry[f"glacier_p10_dhdt_{radius}m_source_units"]=float(np.quantile(v,.1)) if v.size else None
            entry[f"glacier_p90_dhdt_{radius}m_source_units"]=float(np.quantile(v,.9)) if v.size else None
        report["samples"].append(entry)
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"冰川高程变化_RGI掩膜核验.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
