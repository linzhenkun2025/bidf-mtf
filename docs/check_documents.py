from pathlib import Path
import json, zipfile, hashlib, re
import pymupdf

R=Path(__file__).resolve().parents[1]
report={'status':'document checks only; scientific benchmark results are not reproduced','checks':{}}
for rel in ['paper/main.pdf','docs/双向流研究重建与发布说明.pdf','docs/毕业论文原始模型图提取集.pdf']:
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
names=['main.tex']+list(dict.fromkeys(re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}',(R/'paper/main.tex').read_text())))
with zipfile.ZipFile(R/'paper/arxiv-source-draft.zip','w',zipfile.ZIP_DEFLATED) as z:
    for n in names:z.write(R/'paper'/n,n)
report['checks']['source_bundle']={'files':names,'private_thesis_included':False,'latex_compiler':'Tectonic 0.17.0','remote_arxiv_compile_verified':False,'bibliography':'embedded thebibliography; no external .bib/.bbl dependency'}
manifest=json.loads((R/'evidence/thesis-figures.json').read_text())
report['checks']['original_figures']={'count':len(manifest['figures']),'all_native_pixels_preserved':all(pymupdf.Pixmap(R/f['display_image']).width==f['native_width'] and pymupdf.Pixmap(R/f['display_image']).height==f['native_height'] for f in manifest['figures']),'all_display_hashes_match':all(hashlib.sha256((R/f['display_image']).read_bytes()).hexdigest()==f['display_sha256'] for f in manifest['figures']),'source_sha256':manifest['source_sha256']}
for docname in ['paper/main.pdf','docs/双向流研究重建与发布说明.pdf']:
    d=pymupdf.open(R/docname)
    imported=[]
    for i,p in enumerate(d):
        for image in p.get_image_info(hashes=True):
            for f in manifest['figures']:
                orig=pymupdf.Pixmap(R/f['display_image'])
                if image['digest']==orig.digest:
                    imported.append({'original_figure':f['original_figure'],'new_pdf_page':i+1})
    report['checks'][docname]['original_figure_pixel_matches']=imported
    report['checks'][docname]['all_seven_primary_originals_present']=set(f['original_figure'] for f in imported)>={'4-3','4-4','4-5','4-6','4-7','4-8','4-9'}
(R/'evidence/document-validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(report,ensure_ascii=False,indent=2))
