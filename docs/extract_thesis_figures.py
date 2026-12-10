"""Extract thesis figure pixels at their native resolution, preserving soft masks.
Usage: python docs/extract_thesis_figures.py --source /path/to/thesis.pdf
No super-resolution, redraw, or generative editing is used.
"""
from pathlib import Path
import argparse, hashlib, json
import pymupdf
from PIL import Image

R=Path(__file__).resolve().parents[1]
FIGURES=[
 ('3-2',34,22,'Graph2seq 模型示意图',134),
 ('4-3',43,31,'基于细粒度多空间交互的深度自注意力网络MTF结构图',172),
 ('4-4',45,33,'MTF空间集合转换示意图',181),
 ('4-5',49,37,'BiDF-MTF整体结构图',196),
 ('4-6',51,39,'正向学习流（生成）流程图',205),
 ('4-7',54,42,'反向学习流（理解）流程图',217),
 ('4-8',55,43,'反向内容理解示例图',223),
 ('4-9',56,44,'BiDF-MTF推断阶段拷贝机制示意图',229),
]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--source',required=True); args=ap.parse_args()
    source=Path(args.source)
    out=R/'assets'/'thesis'; out.mkdir(exist_ok=True)
    doc=pymupdf.open(source)
    manifest={'revision':'original-figures-v2','source_title':doc.metadata.get('title','').strip(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'source_pdf_pages':len(doc),'method':'Native embedded image extraction; original RGB and soft mask are preserved separately. Display copy composites the original soft mask onto white. No interpolation or generated pixels. Individual figure PDFs use the source image bounding box as a clipping rectangle.','figures':[]}
    atlas=pymupdf.open()
    for no,page_no,printed,title,xref in FIGURES:
        page=doc[page_no-1]
        info=next(i for i in page.get_image_info(xrefs=True) if i['xref']==xref)
        img=doc.extract_image(xref); smask=img.get('smask',0)
        stem=f'fig-{no}'
        raw=out/f'{stem}-embedded.{img["ext"]}'; raw.write_bytes(img['image'])
        native=Image.open(raw).convert('RGB')
        mask_file=None
        if smask:
            mask=doc.extract_image(smask); mask_file=out/f'{stem}-softmask.{mask["ext"]}'; mask_file.write_bytes(mask['image'])
            alpha=Image.open(mask_file).convert('L')
            if alpha.size != native.size:raise ValueError('Soft mask/image dimensions differ')
            white=Image.new('RGB',native.size,'white'); white.paste(native,(0,0),alpha); native=white
        image_path=out/f'{stem}.png'; native.save(image_path,optimize=True)
        bbox=pymupdf.Rect(info['bbox']); one=pymupdf.open(); p=one.new_page(width=bbox.width,height=bbox.height)
        p.show_pdf_page(p.rect,doc,page_no-1,clip=bbox)
        one.save(out/f'{stem}.pdf',garbage=4,deflate=True)
        atlas_page=atlas.new_page(width=595.28,height=841.89)
        heading=f'<h1>原图 {no}｜{title}</h1><p>来源：{manifest["source_title"]}<br/>原PDF第{page_no}页／正文第{printed}页。原始像素：{native.width} × {native.height}。<br/>直接提取嵌入图像并合成原透明度；未重绘、未超分辨率。</p>'
        spare,scale=atlas_page.insert_htmlbox(pymupdf.Rect(40,35,555,154),heading,css='body{font-family:sans-serif;font-size:10pt;color:#21354d}h1{font-size:17pt}')
        if spare<0:raise ValueError('Caption overflow')
        atlas_page.insert_image(pymupdf.Rect(40,165,555,765),filename=str(image_path),keep_proportion=True)
        atlas_page.insert_text((40,805),f'Source SHA-256: {manifest["source_sha256"][:24]}... | Original Fig. {no}',fontsize=8)
        record={'original_figure':no,'title':title,'pdf_page':page_no,'printed_page':printed,'xref':xref,'smask_xref':smask,'native_width':native.width,'native_height':native.height,'source_bbox_points':list(bbox),'original_embedded_file':str(raw.relative_to(R)),'display_image':str(image_path.relative_to(R)),'figure_pdf':f'assets/thesis/{stem}.pdf','display_sha256':hashlib.sha256(image_path.read_bytes()).hexdigest()}
        if mask_file:record['original_softmask_file']=str(mask_file.relative_to(R))
        manifest['figures'].append(record)
        print(no,'PDF',page_no,'printed',printed,'native',native.size,'smask',smask)
    atlas.set_metadata({'title':'BiDF-MTF：毕业论文原始模型图提取集','author':'林镇坤','subject':'Original thesis figures 3-2 and 4-3 through 4-9; source and page locators'})
    atlas.subset_fonts(); atlas.save(R/'docs'/'毕业论文原始模型图提取集.pdf',garbage=4,deflate=True)
    (R/'evidence'/'thesis-figures.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
