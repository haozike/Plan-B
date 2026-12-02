from pathlib import Path
from zipfile import ZipFile
from copy import deepcopy
from lxml import etree as E
import json

root=Path(__file__).resolve().parents[3]
q=root/'B赛道/研究记录/论文辅助/制作过程'
out=root/'B赛道/论文/B赛道论文底稿.docx'
W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS={'w':W}
with ZipFile(out) as z: parts={n:z.read(n) for n in z.namelist()}
with ZipFile(q/'word_updated_v2.docx') as z: updated={n:z.read(n) for n in z.namelist()}
root=E.fromstring(parts['word/document.xml']); ur=E.fromstring(updated['word/document.xml'])
b=root.find('w:body',NS); ub=ur.find('w:body',NS)
def boundaries(body):
    return [i for i,n in enumerate(body) if n.tag=='{'+W+'}p' and n.find('w:pPr/w:sectPr',NS) is not None]
left,right=boundaries(b); ul,uright=boundaries(ub)
contents=[deepcopy(n) for n in list(ub)[ul+1:uright]]
for n in list(b)[left+1:right]: b.remove(n)
for i,n in enumerate(contents): b.insert(left+1+i,n)

# 目录跳转使用Word生成的内部书签，正文保留本稿段落与格式。
def heading_text(p): return ''.join(p.xpath('.//w:t/text()',namespaces=NS))
src_heads={heading_text(p):p for p in b.findall('w:p',NS) if p.find('w:pPr/w:outlineLvl',NS) is not None and p.find('w:pPr/w:outlineLvl',NS).get('{'+W+'}val')=='0'}
copied=0
for p in ub.findall('w:p',NS):
    key=heading_text(p)
    if key not in src_heads:continue
    for n in p:
        if n.tag in ('{'+W+'}bookmarkStart','{'+W+'}bookmarkEnd'):
            src_heads[key].append(deepcopy(n));copied+=1

styles=E.fromstring(parts['word/styles.xml']); us=E.fromstring(updated['word/styles.xml'])
ids=set(styles.xpath('./w:style/@w:styleId',namespaces=NS))
needed=set(n.get('{'+W+'}val') for c in contents for n in c.xpath('.//w:pStyle|.//w:rStyle',namespaces=NS))
added=[]
while needed-ids:
    for sid in list(needed-ids):
        found=[s for s in us.findall('w:style',NS) if s.get('{'+W+'}styleId')==sid]
        if not found:raise RuntimeError('Missing style '+sid)
        s=deepcopy(found[0]);styles.append(s);ids.add(sid);added.append(sid)
        needed.update(s.xpath('./w:basedOn/@w:val|./w:next/@w:val|./w:link/@w:val',namespaces=NS))
settings=E.fromstring(parts['word/settings.xml'])
up=settings.find('w:updateFields',NS)
if up is not None:up.set('{'+W+'}val','false')
changes={'word/document.xml':root,'word/styles.xml':styles,'word/settings.xml':settings}
with ZipFile(out,'w') as z:
    for name,data in parts.items():z.writestr(name,E.tostring(changes[name],xml_declaration=True,encoding='UTF-8',standalone=True) if name in changes else data)

assert len(root.xpath('//w:sectPr',namespaces=NS))==3
assert '未找到目录项' not in ''.join(root.xpath('//w:t/text()',namespaces=NS))
assert '目录将在Word中更新' not in ''.join(root.xpath('//w:t/text()',namespaces=NS))
assert len(root.xpath('//w:instrText[contains(text(),"TOC")]',namespaces=NS))==1
anchors=root.xpath('//w:hyperlink/@w:anchor',namespaces=NS)
bookmarks=set(root.xpath('//w:bookmarkStart/@w:name',namespaces=NS))
assert set(anchors)<=bookmarks,(set(anchors)-bookmarks)
assert all(x in ids for x in root.xpath('//w:pStyle/@w:val|//w:rStyle/@w:val',namespaces=NS))
print(json.dumps({'toc_anchors':len(anchors),'copied_bookmark_nodes':copied,'added_toc_styles':added,'sections':3},ensure_ascii=False))
