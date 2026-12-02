from pathlib import Path
import struct,json
import pandas as pd,numpy as np
r=next(Path('.').glob('*B初赛'));out=Path('work/b_audit');report=[]
for p in r.rglob('*.dbf'):
 if '（6）' not in str(p) and '（8）' not in str(p):continue
 b=p.read_bytes();n=struct.unpack_from('<I',b,4)[0];hlen,rlen=struct.unpack_from('<HH',b,8);fields=[];pos=32
 enc='utf-8'
 cp=p.with_suffix('.cpg')
 if cp.exists():enc=cp.read_text().strip();enc='utf-8' if enc=='65001' else enc
 if '（6）' in str(p):enc='gb18030'
 while b[pos]!=13:
  f=b[pos:pos+32];fields.append((f[:11].split(b'\0')[0].decode(enc,errors='replace'),chr(f[11]),f[16]));pos+=32
 rows=[]
 for i in range(n):
  raw=b[hlen+i*rlen:hlen+(i+1)*rlen]
  if not raw or raw[0]==42:continue
  pos=1;row={}
  for name,typ,size in fields:row[name]=raw[pos:pos+size].decode(enc,errors='replace').strip();pos+=size
  rows.append(row)
 entry={'path':str(p.relative_to(r)),'records':n,'fields':fields,'sample':rows[:3],'distinct':{f[0]:len(set(x[f[0]] for x in rows)) for f in fields}}
 report.append(entry);print(json.dumps(entry,ensure_ascii=False))
(out/'vector_attributes.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
for prefix in ['MET','SOIL','RADM','FLUX']:
 p=next(r.rglob(prefix+'*2026.csv'));d=pd.read_csv(p);t=pd.to_datetime(d.Timestamp,format='mixed');x=d.drop(columns='Timestamp');x=x.loc[:,~x.columns.str.startswith('QC')].apply(pd.to_numeric,errors='coerce');mask=np.isclose(x,9999.9);x=x.mask(mask);valid=x.notna().any(axis=1)
 print(prefix,'last_any_valid',str(t[valid].max()),'last_row_values',x.iloc[-1].to_dict(),'aug26_10',d[t.eq(pd.Timestamp('2026-08-26 10:00'))].to_dict('records'))

