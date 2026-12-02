from pathlib import Path
from pypdf import PdfReader
import zipfile,xml.etree.ElementTree as E
out=Path('work')
for p in Path('.').rglob('*.pdf'):
 r=PdfReader(p); text='\n'.join(f'\nPAGE {i+1}\n'+(x.extract_text() or '') for i,x in enumerate(r.pages)); (out/(p.stem+'.txt')).write_text(text,encoding='utf-8'); print(p, len(r.pages),len(text))
for p in Path('.').glob('*.docx'):
 with zipfile.ZipFile(p) as z: text='\n'.join(E.fromstring(z.read('word/document.xml')).itertext())
 (out/(p.stem+'.txt')).write_text(text,encoding='utf-8')
