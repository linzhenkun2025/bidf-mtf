from pathlib import Path
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'assets'
ASSETS.mkdir(exist_ok=True)

def svg_start(w=1200,h=700):
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}"><defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto"><path d="M0,0 L0,6 L9,3 z" fill="#32465c"/></marker></defs><rect width="100%" height="100%" fill="white"/>'

def box(x,y,w,h,title,lines=(),color='#eaf2fc'):
    s=f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="12" fill="{color}" stroke="#69829e" stroke-width="2"/><text x="{x+w/2}" y="{y+35}" text-anchor="middle" font-family="Arial" font-size="22" font-weight="bold" fill="#152d46">{title}</text>'
    for i,line in enumerate(lines):
        s+=f'<text x="{x+w/2}" y="{y+65+i*25}" text-anchor="middle" font-family="Arial" font-size="18" fill="#32465c">{line}</text>'
    return s

def arrow(x1,y1,x2,y2,label='',ly=None):
    s=f'<path d="M{x1},{y1} L{x2},{y2}" fill="none" stroke="#32465c" stroke-width="3" marker-end="url(#arrow)"/>'
    if label:s+=f'<text x="{(x1+x2)/2}" y="{ly if ly else (y1+y2)/2-10}" text-anchor="middle" font-family="Arial" font-size="17" fill="#32465c">{label}</text>'
    return s

def label(x,y,text,size=18,color='#32465c'):
    return f'<text x="{x}" y="{y}" font-family="Arial" font-size="{size}" fill="{color}">{text}</text>'

def save(name,s):
    svg=s+'</svg>'
    (ASSETS/f'{name}.svg').write_text(svg)
    doc=pymupdf.open(stream=svg.encode(),filetype='svg')
    pdf=pymupdf.open('pdf',doc.convert_to_pdf())
    pdf.save(ASSETS/f'{name}.pdf',garbage=4,deflate=True)
    pdf[0].get_pixmap(matrix=pymupdf.Matrix(1.4,1.4),alpha=False).save(ASSETS/f'{name}.png')

s=svg_start(1200,750)
s+=label(36,44,'BiDF-MTF: forward generation + prefix-conditioned graph understanding',28)
s+=box(35,90,245,115,'Knowledge graph',['entities + relations','optional title'])
s+=box(350,90,310,115,'GraphTransformer',['3-space token attention','static graph memory H'])
s+=box(765,90,380,115,'TextTransformer',['causal self attention','cross attention to H'])
s+=arrow(280,148,350,148)+arrow(660,148,765,148)
s+=box(765,290,380,110,'Generated prefix',['only tokens already emitted','y[1:t]'])
s+=arrow(955,205,955,290,'generate')
s+=box(765,490,380,115,'Shared TextTransformer',['encode observed prefix','bypass graph cross attention'],color='#e7f4ed')
s+=arrow(955,400,955,490)
s+=box(350,490,310,115,'Shared GraphTransformer',['source embeddings + PE','queries / prefix KV: D(t)'],color='#e7f4ed')
s+=arrow(765,548,660,548)
s+=arrow(150,205,360,490,'same X + positions',ly=354)
s+=box(35,480,245,140,'Auxiliary heads',['A: already mentioned','B: will be mentioned','C: next entity'],color='#fff3df')
s+=arrow(350,548,280,548)
s+=label(35,656,'Training: forward-copy NLL + auxiliary BCE. Inference: B mask + C correction adjust copy.',21)
s+=label(35,687,'Original Figs. 4-5 to 4-7 (PDF pp.49/51/54). Shared common layers; depths may differ.',18)
s+=label(35,722,'Reconstruction schematic, not the original. D(t) is not a recurrent update from H or D(t-1).',18)
save('architecture',s)

s=svg_start(1200,620)
s+=label(35,44,'MTF: one token set, three attention spaces',28)
s+=box(35,85,270,160,'Token graph',['entity 1: CRF | Model','entity 2: Event | Detection','title: A | new | method'])
s+=box(400,80,360,110,'Internal space I',['same entity / title tokens'],color='#e7f4ed')
s+=box(400,235,360,110,'Global space E',['all source tokens'],color='#eaf2fc')
s+=box(400,390,360,115,'Graph space G',['one-hop token edges','relation + inverse + self'],color='#fff3df')
s+=arrow(305,155,400,135)+arrow(305,180,400,290)+arrow(305,210,400,448)
s+=box(865,235,290,140,'Fuse',['concat + projection','residual + layer norm','feed-forward'])
s+=arrow(760,135,865,270)+arrow(760,290,865,300)+arrow(760,448,865,342)
s+=label(35,552,'Positions restart within each entity and the title; relation information is used by the graph branch.',20)
s+=label(35,590,'Reconstruction of original Figs. 4-3/4-4. E/G follow thesis equations; Fig.4-4 printed labels swap them.',18)
save('multi-space',s)

s=svg_start(1200,670)
s+=label(35,42,'Auxiliary supervision transcribed from original thesis Fig.4-8 (PDF p.55)',26)
s+=box(35,90,1130,90,'Observed prefix (original example)',['BOS | We present a CRF Model for Event Detection . We evaluate ...'])
s+=label(52,230,'Entity',22)+label(350,230,'A: in prefix',22)+label(605,230,'B: in future',22)+label(865,230,'C: next entity',22)
for i,row in enumerate([('CRF Model','1','1','1'),('Event Detection','1','0','0'),('SemEval 2011 Task 11','0','1','0'),('HMM Models','0','1','0')]):
    y=285+60*i
    for x,t in zip([52,390,645,925],row):s+=label(x,y,t,22)
s+=label(35,580,'Labels assume the original illustrative continuation; B/C are not determined by the prefix alone.',19)
s+=label(35,630,'Transcription, not original artwork. Future reference creates labels only; it never enters the encoder.',19)
save('prefix-supervision',s)

s=svg_start(1200,650)
s+=label(35,44,'Reconstruction copy contract: original Fig.4-9 + explicit numerical safeguards',26)
s+=box(35,100,325,115,'Forward token copy',['a_f = attention(H, decoder)'])
s+=box(435,100,325,115,'Backward next head C',['normalized correction a_b'],color='#e7f4ed')
s+=box(835,100,325,115,'Backward future head B',['keep if p_future &gt;= 0.5'],color='#fff3df')
s+=box(360,305,485,115,'Fuse + mask + renormalize',['q = softmax(a_f + beta * a_b)','a_copy = normalize(q * keep)'])
s+=arrow(195,215,400,305)+arrow(595,215,595,305)+arrow(995,215,805,305)
s+=box(350,485,510,105,'Vocabulary distribution',['scatter_add copy by source token ID','P = p_copy * P_copy + (1-p_copy) * P_vocab'])
s+=arrow(595,420,595,485)
s+=label(35,630,'All-masked fallback: use forward copy. Duplicate source words sum their probability mass.',20)
save('copy-fusion',s)
print('Created four SVG / PDF / PNG diagrams in',ASSETS)
