from pathlib import Path
from collections import Counter
import pandas as pd,numpy as np
r=next(Path('.').glob('*B初赛'))
for kind in ['MET','RADM','SOIL','FLUX']:
 tok=Counter();qc=Counter();sent=Counter();cols=set()
 for p in sorted(r.rglob(kind+'*.csv')):
  d=pd.read_csv(p,dtype=str,keep_default_na=False);cols.update(d.columns)
  for c in d.columns[1:]:
   s=d[c].str.strip();num=pd.to_numeric(s,errors='coerce')
   if c.upper().startswith('QC_'):qc.update(s)
   else:
    tok.update(s[num.isna()]);sent.update(s[num.abs().ge(999)])
 print(kind,'non_numeric',tok.most_common(15),'QC',qc.most_common(15),'large',sent.most_common(8),'columns',len(cols))
