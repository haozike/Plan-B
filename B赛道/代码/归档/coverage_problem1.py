from pathlib import Path
import pandas as pd,numpy as np,json
r=next(Path('.').glob('*B初赛'));o=Path('work/b_problem1');rows=[]
for typ in ['MET','RADM','SOIL','FLUX']:
 for yr in range(2021,2027):
  p=next(r.rglob(f'{typ}_Gyirong_{yr}.csv'));d=pd.read_csv(p,low_memory=False);vals=[]
  for c in d:
   if c=='Timestamp' or c.startswith('QC'):continue
   x=pd.to_numeric(d[c],errors='coerce'); x=x.mask(np.isclose(x.fillna(-1),9999.9)); qc='QC_'+c.split('(')[0]
   if qc in d:
    # infer accepted values using observed dataset's most common good flag, do not assume semantics beyond this report
    pass
   vals.append(x.notna().mean())
  rows.append({'type':typ,'year':yr,'rows':len(d),'median_valid_cell_fraction':float(np.median(vals)),'min_variable_valid_fraction':float(np.min(vals)),'max_variable_valid_fraction':float(np.max(vals))})
df=pd.DataFrame(rows);df.to_csv(o/'coverage_valid.csv',index=False);print(df.to_string(index=False))
