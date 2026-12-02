from pathlib import Path
import pandas as pd,numpy as np,json
r=next(Path('.').glob('*B初赛'))
for typ in ['MET','RADM','SOIL','FLUX']:
 p=next(r.rglob(typ+'_Gyirong_2026.csv'));d=pd.read_csv(p);print('\n',typ,'columns',len(d.columns));print(d.columns.tolist())
 qc=[c for c in d if c.startswith('QC')];
 for c in qc:
  vals=d[c].value_counts(dropna=False).head(8).to_dict();
  if len(vals)>1 or list(vals)[0]!=0:print('QC',c,vals)
 for c in ['Timestamp','Precip(mm)','Ta_2m(degree C)','RH_2m(%)','VWC_0.1m(m3/m3)','soilT_0.1m(degree C)','Rsd(W/m2)','H(W/m2)','LE(W/m2)']:
  if c in d: print(c,'NA',d[c].isna().sum(),'9999.9',int((d[c]==9999.9).sum()),'unique sample',d[c].dropna().astype(str).unique()[:5])
 if typ=='MET':
  t=pd.to_datetime(d.Timestamp);a=d.loc[t.between('2026-08-20','2026-08-27 12:00'),['Timestamp','Precip(mm)','Ta_2m(degree C)','RH_2m(%)','Pressure(hPa)']].copy();a['Precip(mm)']=pd.to_numeric(a['Precip(mm)'],errors='coerce');print('EVENT PERIOD',a.to_string(index=False))
