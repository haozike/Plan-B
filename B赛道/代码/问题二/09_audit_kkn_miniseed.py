"""Read supplied KKN miniSEED2 headers and decoded float64 velocity records.

Minute statistics are a screening aid, not event attribution. Uses no ObsPy.
"""
from __future__ import annotations
import csv
import json
import struct
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
SRC=next((ROOT/"处理后数据"/"问题二"/"KKN解压").rglob("*velocity*.mseed"))
RAW=next((ROOT/"处理后数据"/"问题二"/"KKN解压").rglob("*raw_counts*.mseed"))
OUT=ROOT/"处理后数据"/"问题二"
RECORD_BYTES=512

def record_start(buf: bytes) -> datetime:
    year,day,hour,minute,second,_,fract=struct.unpack(">HHBBBBH",buf[20:30])
    return datetime(year,1,1,tzinfo=timezone.utc)+timedelta(days=day-1,hours=hour,minutes=minute,seconds=second,microseconds=fract*100)

def scan_raw_headers():
    size=RAW.stat().st_size
    if size%RECORD_BYTES:raise ValueError("Raw miniSEED length not divisible by record size")
    first=last=previous_end=None
    gap_count=0
    with RAW.open("rb") as f:
        for i in range(size//RECORD_BYTES):
            b=f.read(RECORD_BYTES)
            if b[6:7]!=b"D" or struct.unpack(">H",b[48:50])[0]!=1000 or (b[52],b[53],b[54])!=(11,1,9):
                raise ValueError(f"Unexpected raw miniSEED header at {i}")
            n=struct.unpack(">H",b[30:32])[0]
            if struct.unpack(">hh",b[32:36])!=(50,1):raise ValueError("Unexpected raw sample rate")
            start=record_start(b);end=start+timedelta(seconds=n/50)
            if previous_end and abs((start-previous_end).total_seconds())>.021:gap_count+=1
            first=first or start;last=end;previous_end=end
    return {"bytes":size,"records":size//RECORD_BYTES,"first_utc":first.isoformat(),"last_utc":last.isoformat(),"gap_count":gap_count,
            "encoding":"Steim2; sample amplitudes not decoded in this script"}

def main():
    size=SRC.stat().st_size
    if size%RECORD_BYTES:raise ValueError("miniSEED file not divisible by 512")
    count=size//RECORD_BYTES
    stats=defaultdict(lambda:[0,0.,0.,0.]) # 数量、和、平方和、绝对值最大值
    seconds_stats=defaultdict(lambda:[0,0.,0.]) # 仅限事件时窗
    first=last=None
    gaps=[]
    previous_end=None
    with SRC.open("rb") as f:
        for i in range(count):
            b=f.read(RECORD_BYTES)
            if len(b)!=RECORD_BYTES:raise ValueError(f"Truncated record {i}")
            if b[6:7]!=b"D" or struct.unpack(">H",b[48:50])[0]!=1000:
                raise ValueError(f"Unexpected miniSEED record structure at {i}")
            encoding,byteorder,exponent=b[52],b[53],b[54]
            if (encoding,byteorder,exponent)!=(5,1,9):
                raise ValueError(f"Expected IEEE float64 big-endian 512-byte record, got {(encoding,byteorder,exponent)}")
            n=struct.unpack(">H",b[30:32])[0]
            factor,multiplier=struct.unpack(">hh",b[32:36])
            if (factor,multiplier)!=(50,1):raise ValueError(f"Unexpected sample rate in record {i}")
            data_offset=struct.unpack(">H",b[44:46])[0]
            if data_offset+8*n>RECORD_BYTES:raise ValueError(f"Invalid sample count in record {i}")
            start=record_start(b)
            end=start+timedelta(seconds=n/50)
            if previous_end and abs((start-previous_end).total_seconds())>.021:
                gaps.append({"record":i,"gap_s":round((start-previous_end).total_seconds(),4),"at_utc":start.isoformat()})
            previous_end=end
            first=first or start;last=end
            samples=np.frombuffer(b,dtype=">f8",count=n,offset=data_offset).astype(np.float64)
            if not np.isfinite(samples).all():raise ValueError(f"Non-finite sample in record {i}")
            # 每个样本归入对应UTC分钟，同时保留记录边界的秒数。
            sec=np.arange(n)/50
            base=start.replace(second=0,microsecond=0)
            minutes=np.floor(((start-base).total_seconds()+sec)/60).astype(int)
            for offset in np.unique(minutes):
                s=samples[minutes==offset]
                key=base+timedelta(minutes=int(offset))
                a=stats[key];a[0]+=len(s);a[1]+=float(s.sum());a[2]+=float(np.square(s).sum());a[3]=max(a[3],float(np.max(np.abs(s))))
            if datetime(2026,8,26,2,40,tzinfo=timezone.utc)<=start<datetime(2026,8,26,3,5,tzinfo=timezone.utc):
                base_second=start.replace(microsecond=0)
                second_offsets=np.floor(start.microsecond/1e6+sec).astype(int)
                for offset in np.unique(second_offsets):
                    s=samples[second_offsets==offset]
                    a=seconds_stats[base_second+timedelta(seconds=int(offset))]
                    a[0]+=len(s);a[1]+=float(s.sum());a[2]+=float(np.square(s).sum())
    rows=[]
    for t,(n,total,sq,mx) in sorted(stats.items()):
        mean=total/n
        std=np.sqrt(max(0.,sq/n-mean**2))
        rows.append({"minute_start_utc":t.isoformat(),"minute_start_bjt":t.astimezone(timezone(timedelta(hours=8))).isoformat(),
                     "samples":n,"velocity_mean_source_units":mean,"velocity_std_source_units":float(std),"velocity_max_abs_source_units":mx})
    with (OUT/"KKN速度逐分钟描述.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    second_rows=[]
    for t,(n,total,sq) in sorted(seconds_stats.items()):
        second_rows.append({"second_start_utc":t.isoformat(),
                            "second_start_bjt":t.astimezone(timezone(timedelta(hours=8))).isoformat(),
                            "samples":n,"velocity_std_source_units":float(np.sqrt(max(0.,sq/n-(total/n)**2)))})
    with (OUT/"KKN事件窗逐秒描述.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(second_rows[0]));w.writeheader();w.writerows(second_rows)
    rank=sorted(rows,key=lambda r:r["velocity_std_source_units"],reverse=True)
    event=[r for r in rows if "2026-08-26T09:00"<=r["minute_start_bjt"][:16]<"2026-08-26T13:00"]
    baseline=[r["velocity_std_source_units"] for r in rows if "2026-08-26T10:00"<=r["minute_start_bjt"][:16]<"2026-08-26T10:50"]
    baseline_median=float(np.median(baseline)) if baseline else None
    at_1053=next((r for r in rows if r["minute_start_bjt"].startswith("2026-08-26T10:53")),None)
    sec_baseline=[r["velocity_std_source_units"] for r in second_rows if "2026-08-26T10:40:00"<=r["second_start_bjt"][:19]<"2026-08-26T10:50:00"]
    sec_baseline_median=float(np.median(sec_baseline)) if sec_baseline else None
    first_10x=next((r for r in second_rows if "2026-08-26T10:50:00"<=r["second_start_bjt"][:19]<"2026-08-26T11:00:00" and r["velocity_std_source_units"]>10*sec_baseline_median),None) if sec_baseline_median else None
    report={"file":str(SRC.relative_to(ROOT)),"bytes":size,"records":count,"first_utc":first.isoformat(),"last_utc":last.isoformat(),
            "raw_counts_header_audit":scan_raw_headers(),
            "minute_count":len(rows),"gap_count":len(gaps),"first_gaps":gaps[:10],
            "top_minutes_by_std":rank[:15],"event_window_max_std_minute":max(event,key=lambda r:r["velocity_std_source_units"]) if event else None,
            "baseline_1000_1049_bjt_median_minute_std_source_units":baseline_median,
            "std_ratio_1053_to_baseline":float(at_1053["velocity_std_source_units"]/baseline_median) if at_1053 and baseline_median else None,
            "baseline_1040_1049_bjt_median_second_std_source_units":sec_baseline_median,
            "first_second_after_1050_above_10x_baseline":first_10x,
            "processed_velocity_unit_status":"Not established from the miniSEED file itself; do not interpret numeric amplitudes as m/s.",
            "interpretation":"Screening only. Station is KKN, Kakani, Nepal. Waveform peaks require travel-time, filtering, station quality and independent event timing to attribute to the 2026 collapse."}
    (OUT/"KKN波形覆盖与幅值审计.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("top_minutes_by_std","first_gaps")},ensure_ascii=False,indent=2))

if __name__=="__main__":main()
