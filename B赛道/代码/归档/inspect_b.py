from pathlib import Path
import pandas as pd,zipfile,xml.etree.ElementTree as E,importlib.util
r=next(Path('.').glob('*B初赛'))
for prefix in ['MET','RADM','SOIL','FLUX']:
 p=next(r.rglob(prefix+'*2026.csv'));print('\n',p.name);print(p.read_text(encoding='utf-8-sig').splitlines()[:5])
for p in r.rglob('*.docx'):
 with zipfile.ZipFile(p) as z: print('\nDOCX', '\n'.join(E.fromstring(z.read('word/document.xml')).itertext()))
print('\nRASTERS', '\n'.join(str(p.relative_to(r)) for p in r.rglob('*.tif'))[:6500])
print({x:bool(importlib.util.find_spec(x)) for x in ['scipy','tifffile','h5py','shapefile']})
