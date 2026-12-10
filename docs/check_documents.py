from pathlib import Path
import json, zipfile, hashlib, re
import pymupdf

R=Path(__file__).resolve().parents[1]
report={'status':'document checks only; scientific benchmark results are not reproduced','checks':{}}
for rel in ['paper/main.pdf','docs/双向流研究重建与发布说明.pdf']:
    p=R/rel
    d=pymupdf.open(p)
    over=[]
    for i,page in enumerate(d):
        for b in page.get_text('blocks'):
            if b[0]<0 or b[2]>page.rect.width+.1 or b[3]>page.rect.height+.1:
                over.append([i+1,list(b[:4])])
    report['checks'][rel]={'pages':len(d),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'all_pages_have_text':all(len(p.get_text())>100 for p in d),'replacement_glyphs':sum(p.get_text().count('\ufffd') for p in d),'page_bounds_overflow':over,'links':sum(len(p.get_links()) for p in d)}
md=json.loads((R/'paper/submission-metadata.json').read_text())
report['checks']['metadata']={'abstract_characters':len(md['abstract']),'ascii_abstract':md['abstract'].isascii(),'author_confirmation_required':md['authors_confirmation_required'],'license_selected':md['license'] is not None,'arxiv_id_assigned':md['arxiv_id'] is not None}
report['checks']['source_images']={n:(R/'paper'/n).exists() for n in re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}',(R/'paper/main.tex').read_text())}
names=['main.tex','architecture.png','multi-space.png','prefix-supervision.png','copy-fusion.png']
with zipfile.ZipFile(R/'paper/arxiv-source-draft.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n in names:z.write(R/'paper'/n,n)
report['checks']['source_bundle']={'files':names,'private_thesis_included':False,'latex_compiler':'Tectonic 0.17.0','remote_arxiv_compile_verified':False,'bibliography':'embedded thebibliography; no external .bib/.bbl dependency'}
(R/'evidence/document-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
