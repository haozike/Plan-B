# AI辅助：OpenAI工具，模型版本未获取，2026-10-24。
from pathlib import Path
import json,hashlib,collections
import pandas as pd,numpy as np
from PIL import Image
r=next(Path(__file__).resolve().parents[1].glob('*B初赛'));o=r.parent/'work'/'b_audit';o.mkdir(exist_ok=True)
files=[p for p in r.rglob('*') if p.is_file()]
(o/'inventory.json').write_text(json.dumps([{'path':str(p.relative_to(r)),'bytes':p.stat().st_size} for p in files],ensure_ascii=False,indent=2),encoding='utf-8')
records=[];variables=[]
for p in sorted(r.rglob('*.csv')):
 d=pd.read_csv(p);t=pd.to_datetime(d['Timestamp'],format='mixed',errors='coerce');num=d.drop(columns='Timestamp').apply(pd.to_numeric,errors='coerce');counts={str(v):int(np.isclose(num.to_numpy(),v,equal_nan=False).sum()) for v in [-9999,-9999.9,9999,9999.9]}
 rec=dict(file=p.name,rows=len(d),columns=len(d.columns),start=str(t.min()),end=str(t.max()),invalid_time=int(t.isna().sum()),duplicate_time=int(t.duplicated().sum()),missing_hours=int(len(pd.date_range(t.min(),t.max(),freq='h').difference(pd.DatetimeIndex(t.dropna())))),sentinels=counts,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 if 'Precip(mm)' in d:rec['precip_summary']=d['Precip(mm)'].describe().to_dict()
 records.append(rec)
 for c in num:
  variables.append(dict(file=p.name,column=c,missing=int(num[c].isna().sum()),minimum=float(num[c].min()),maximum=float(num[c].max()),distinct=int(num[c].nunique())))
(o/'time_audit.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
(o/'variables.json').write_text(json.dumps(variables,ensure_ascii=False,indent=2),encoding='utf-8')
print('TIME AUDIT');print(pd.DataFrame(records).drop(columns=['sha256','sentinels','precip_summary'],errors='ignore').to_string(index=False))
print('SENTINELS',[(x['file'],x['sentinels']) for x in records if any(x['sentinels'].values())])
for year in [2005,2025]:
 p=next(r.rglob('*_'+str(year)+'.xlsx'));d=pd.read_excel(p);print('XLSX',p.name,d.shape,d.head(2).to_dict('records'),d.tail(1).to_dict('records'))
for p in files:
 if p.name=='DEM.tif' or p.suffix=='.nc' or ('（6）' in str(p) and p.suffix=='.shp') or '（8）' in str(p):
  print('SPECIAL',p.relative_to(r),p.stat().st_size)
  if p.suffix=='.nc':
   print('NC MAGIC',p.read_bytes()[:8]);
   try:
    from scipy.io import netcdf_file
    with netcdf_file(p,'r',mmap=False) as ds:print('NC',ds.dimensions,{k:(v.shape,v._attributes) for k,v in ds.variables.items()})
   except Exception as e:print('NC ERROR',str(e))
  if p.name=='DEM.tif':
   with Image.open(p) as im:print('DEM',im.size,im.mode,{str(k):str(v)[:1500] for k,v in im.tag_v2.items() if k in [33550,33922,34735,34737,42113]})
(o/'summary.txt').write_text(pd.DataFrame(records).drop(columns=['sha256','sentinels','precip_summary'],errors='ignore').to_string(index=False),encoding='utf-8')
