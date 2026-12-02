"""Sample the four pre-2020 glacier elevation-change rasters near a candidate source.

This is a spatial coverage audit. The point is an approximate catalog anchor,
not a verified collapse scar, and the rate unit must be checked with the source.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "原始数据" / "附件"
OUT = ROOT / "处理后数据" / "问题二"
LON, LAT = 85.515, 28.271
FILES = sorted(BASE.glob("（3）*/**/dhdt_GCS/N28E085*.tif"))

def main():
    if len(FILES) != 4:
        raise ValueError(f"Expected four 5-year GCS rasters, found {len(FILES)}")
    OUT.mkdir(parents=True, exist_ok=True)
    rows=[]
    for path in FILES:
        with Image.open(path) as im:
            arr=np.asarray(im,dtype=np.float32)
            scale=im.tag_v2[33550]; tie=im.tag_v2[33922]
            nodata=float(im.tag_v2.get(42113,-9999))
        sx,sy=float(scale[0]),float(scale[1]); x0,y0=float(tie[3]),float(tie[4])
        col=int(np.floor((LON-x0)/sx)); row=int(np.floor((y0-LAT)/sy))
        if not(0<=row<arr.shape[0] and 0<=col<arr.shape[1]):
            raise ValueError(f"Candidate source outside raster {path}")
        valid=np.isfinite(arr)&(arr!=nodata)
        period=next(part for part in path.parts if "rgi60_" in part).split("rgi60_")[-1]
        item={"period":period,"file":str(path.relative_to(ROOT)),
              "candidate_row":row,"candidate_col":col,
              "point_valid":bool(valid[row,col]),
              "point_rate_source_units":float(arr[row,col]) if valid[row,col] else None}
        for radius_m in (500,1000,2000):
            # 局部地理距离近似仅用于小范围审计。
            ry=int(np.ceil(radius_m/(111000*sy)));rx=int(np.ceil(radius_m/(111000*np.cos(np.deg2rad(LAT))*sx)))
            sub=arr[max(0,row-ry):row+ry+1,max(0,col-rx):col+rx+1]
            mask=valid[max(0,row-ry):row+ry+1,max(0,col-rx):col+rx+1]
            values=sub[mask]
            item[f"valid_pixels_in_{radius_m}m_bbox"]=int(values.size)
            item[f"median_rate_{radius_m}m_bbox_source_units"]=float(np.median(values)) if values.size else None
            item[f"p10_rate_{radius_m}m_bbox_source_units"]=float(np.quantile(values,.1)) if values.size else None
            item[f"p90_rate_{radius_m}m_bbox_source_units"]=float(np.quantile(values,.9)) if values.size else None
        rows.append(item)
    result={"anchor_lon_lat":[LON,LAT],"source_anchor_status":"catalog candidate, not verified scar",
            "rate_units":"not verified in local data description; do not convert to cumulative meters",
            "samples":rows}
    (OUT/"冰川高程变化_候选源区覆盖审计.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=="__main__":main()
