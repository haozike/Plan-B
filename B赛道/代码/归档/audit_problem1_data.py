from pathlib import Path
import pandas as pd,numpy as np,json
r=next(Path('.').glob('*B初赛/附件/(1)*')) if False else next(Path('.').glob('*B初赛'))
out=Path('work/b_problem1');out.mkdir(exist_ok=True)
summary=[]
for typ in ['MET','RADM','SOIL','FLUX']:
 for yr in range(2021,2027):
  p=next(r.rglob(f'{typ}_Gyirong_{yr}.csv'));d=pd.read_csv(p,low_memory=False);t=pd.to_datetime(d.Timestamp,format='mixed');valid_hours=int(t.notna().sum())
  sent=0;qc_counts={}
  for c in d:
   if c.startswith('QC'):
    vc=d[c].value_counts(dropna=False);qc_counts[c]={str(k):int(v) for k,v in vc.items()}
   elif c!='Timestamp':
    x=pd.to_numeric(d[c],errors='coerce');sent+=int(np.isclose(x.fillna(-1),9999.9).sum())
  # observation-variable coverage using placeholder and parse failures
  data=d.drop(columns=['Timestamp']+[c for c in d if c.startswith('QC')]);num=data.apply(pd.to_numeric,errors='coerce');missing=int(num.isna().sum().sum());cells=int(num.size)
  item=dict(type=typ,year=yr,rows=len(d),first=str(t.min()),last=str(t.max()),numeric_cells=cells,missing_cells=missing,missing_pct=round(missing/cells*100,2),sentinel_9999_9=sent,quality_code_values={c:list(v.keys()) for c,v in qc_counts.items()})
  summary.append(item)
# event-time snapshot and precipitation validity
p=next(r.rglob('MET_Gyirong_2026.csv'));d=pd.read_csv(p);d['dt']=pd.to_datetime(d.Timestamp,format='mixed');cols=['Precip(mm)','Ta_2m(degree C)','RH_2m(%)','Pressure(hPa)','QC_Ta_2m']
event=d[d.dt.between('2026-08-26 00:00','2026-08-27 09:00')][['dt']+cols].copy();event.to_csv(out/'event_window_met.csv',index=False)
# daily summarized station context; does not imply source-area trigger
for col in ['Precip(mm)','Ta_2m(degree C)','RH_2m(%)','Pressure(hPa)']:
 d[col]=pd.to_numeric(d[col],errors='coerce').mask(lambda x:np.isclose(x,9999.9))
d['day']=d.dt.dt.date
summaryday=d.groupby('day').agg(precip_sum=('Precip(mm)','sum'),precip_valid=('Precip(mm)','count'),temp_mean=('Ta_2m(degree C)','mean'),temp_max=('Ta_2m(degree C)','max'),rh_mean=('RH_2m(%)','mean'),pressure_mean=('Pressure(hPa)','mean')).reset_index();summaryday.to_csv(out/'daily_met_2026.csv',index=False)
(out/'coverage.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
for typ in ['MET','RADM','SOIL','FLUX']:
 print(typ,[(x['year'],x['rows'],x['missing_pct'],x['sentinel_9999_9']) for x in summary if x['type']==typ])
print('EVENT window station precip total before 2026-08-26 10:30:',d.loc[d.dt.between('2026-08-25 10:30','2026-08-26 10:30'),'Precip(mm)'].sum())
print('EVENT hours',event.to_string(index=False))
print('Daily totals 22-27 Aug',summaryday[summaryday.day.astype(str).between('2026-08-22','2026-08-27')].to_string(index=False))
