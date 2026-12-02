"""Render a reproducible VibroTrack A/B review packet from a detector comparison manifest."""
from pathlib import Path
import argparse,csv,hashlib,json,math,re
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
TYPES=('Mixed only','R11 only','Size differs')
PALETTE=('#ff9b43','#56e7ff','#ff6add')
BG='#101820'; TEXT='#c5d3de'
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--manifest',required=True,type=Path);p.add_argument('--frames',required=True,type=Path)
 p.add_argument('--out',required=True,type=Path);p.add_argument('--a',default='A');p.add_argument('--b',default='B')
 p.add_argument('--levels',type=float,nargs=2,default=(128,28224));p.add_argument('--match-px',type=float,default=6)
 p.add_argument('--crop-half',type=float,default=58)
 a=p.parse_args()
 if not (a.levels[0]<a.levels[1] and a.match_px>0 and a.crop_half>0):p.error('invalid limits')
 raw=a.manifest.read_bytes(); source=json.loads(raw)
 if not isinstance(source,list) or not source:p.error('manifest must be a nonempty frame list')
 assert len({x['frame'] for x in source})==len(source),'duplicate frame ID'
 files={}
 for f in a.frames.iterdir():
  if f.suffix.lower() not in {'.tiff','.tif','.png','.jpg','.jpeg'}:continue
  m=re.search(r'(?:^|_)([0-9]+)$',f.stem)
  if m:files.setdefault(int(m.group(1)),[]).append(f)
 prepared=[]; index=[]
 for q in source:
  f=int(q['frame']); assert len(files.get(f,[]))==1,f'frame {f} missing or ambiguous'
  event=q['events']
  rank=[TYPES.index(e['type']) for e in event]
  assert sorted(rank)==rank,f'frame {f}: order A-only, B-only, size differs is required'
  for k,field in enumerate(['mixed_only','r11_only','size_disagree']):
   assert rank.count(k)==q[field],f'frame {f}: count mismatch {field}'
  assert q['mixed']==q['matched']+q['mixed_only'] and q['r11']==q['matched']+q['r11_only'],f
  for i,e in enumerate(event,1):
   assert math.isfinite(e['x']) and math.isfinite(e['y']),e
   if e['r_mixed'] is not None: assert math.isfinite(e['r_mixed']) and e['r_mixed']>0,e
   if e['r_r11'] is not None: assert math.isfinite(e['r_r11']) and e['r_r11']>0 and len(e['r11_xy'])==2,e
   index.append(dict(frame=f,index=i,kind=e['type'],x_px=e['x'],y_px=e['y'],review=''))
  prepared.append((f,files[f][0],q,event))
 def textkind(k):return (a.a+' only',a.b+' only','Size differs')[k]
 def image(path):
  g=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_UNCHANGED)
  if g is None:raise ValueError(f'cannot decode {path.name}')
  if g.ndim==3:g=cv2.cvtColor(g,cv2.COLOR_BGR2GRAY)
  if g.dtype!=np.uint8:
   lo,hi=a.levels;g=np.clip((g.astype(np.float32)-lo)*(255/(hi-lo)),0,255).astype(np.uint8)
  return g
 def background(ax,g):ax.imshow(g,cmap='gray',vmin=12,vmax=220,interpolation='nearest')
 def overview(ax,g,event):
  background(ax,g);ax.set_axis_off()
  for i,e in enumerate(event,1):
   x,y=e['x'],e['y']; c=PALETTE[TYPES.index(e['type'])]
   ax.plot(x,y,'o',mfc='none',mec=c,ms=5,mew=1)
   ax.annotate(str(i),(x,y),xytext=(4,4),textcoords='offset points',color=c,fontsize=8,weight='bold',bbox=dict(facecolor=BG,edgecolor='none',pad=.8))
 def meta(q):return f"{a.a} {q['mixed']}  /  {a.b} {q['r11']}    |    Only {q['mixed_only']} / {q['r11_only']}    |    Size {q['size_disagree']}"
 a.out.mkdir(parents=True,exist_ok=False)
 for start in range(0,len(prepared),10):
  batch=prepared[start:start+10]
  fig,axs=plt.subplots(2,5,figsize=(16,7.2),facecolor=BG);fig.subplots_adjust(left=.026,right=.98,bottom=.09,top=.83,wspace=.13,hspace=.19)
  fig.text(.035,.944,'VibroTrack  /  Single-frame review',color='white',weight='bold',fontsize=25,va='top')
  fig.text(.035,.868,f'{a.a} vs {a.b}   |   Disagreements only   |   {a.match_px:g} px one-to-one matching',color=TEXT,fontsize=12)
  for ax in axs.ravel():ax.set_axis_off()
  for ax,(f,path,q,ev) in zip(axs.ravel(),batch):
   overview(ax,image(path),ev);ax.set_title(f"{f:04}  |  {a.a} {q['mixed']} / {a.b} {q['r11']}\nOnly {q['mixed_only']} / {q['r11_only']}    Size {q['size_disagree']}",loc='left',color='white',fontsize=9)
  fig.legend(handles=[Line2D([0],[0],marker='o',ls='none',color=v,label=textkind(k)) for k,v in enumerate(PALETTE)],loc='lower left',bbox_to_anchor=(.03,.017),frameon=False,labelcolor='white',ncol=3,fontsize=11)
  fig.savefig(a.out/(f'overview_{start//10+1:02}.png'),dpi=140,facecolor=BG);plt.close(fig)
 with PdfPages(a.out/'review.pdf',metadata={'Title':f'VibroTrack review: {a.a} vs {a.b}'}) as pdf:
  pages=[]
  for f,path,q,ev in prepared:
   g=image(path)
   for st in range(0,max(1,len(ev)),9):
    fig=plt.figure(figsize=(11.5,7.3),facecolor=BG)
    gs=fig.add_gridspec(3,6,left=.045,right=.974,bottom=.08,top=.83,wspace=.18,hspace=.35)
    overview(fig.add_subplot(gs[:,:3]),g,ev)
    suffix=f" / {st//9+1} of {(len(ev)+8)//9}" if len(ev)>9 else ''
    fig.text(.045,.948,f'Frame {f:04}{suffix}',color='white',weight='bold',fontsize=25,va='top')
    fig.text(.045,.871,meta(q),color=TEXT,fontsize=12)
    if not ev:fig.text(.56,.48,'No disagreements',color=TEXT,fontsize=15)
    for k,e in enumerate(ev[st:st+9]):
     ax=fig.add_subplot(gs[k//3,3+k%3]);background(ax,g)
     x,y=e['x'],e['y'];s=a.crop_half
     ax.set(xlim=(x-s,x+s),ylim=(y+s,y-s),xticks=[],yticks=[])
     if e['r_mixed'] is not None:ax.add_patch(Circle((x,y),e['r_mixed'],fill=False,ec=PALETTE[0],lw=1.5))
     if e['r_r11'] is not None:ax.add_patch(Circle(e['r11_xy'],e['r_r11'],fill=False,ec=PALETTE[1],ls='--',lw=1.5))
     j=TYPES.index(e['type']);ax.set_title(f'{st+k+1}  {textkind(j)}',loc='left',color=PALETTE[j],fontsize=8,pad=3)
    fig.text(.045,.038,f'Orange solid: {a.a}  |  Cyan dashed: {a.b}  |  Disagreement is not ground truth',color=TEXT,fontsize=10)
    pdf.savefig(fig,dpi=145,facecolor=BG);plt.close(fig)
    pages.append(dict(frame=f,first_index=st+1 if ev else None,last_index=min(st+9,len(ev)) if ev else None))
 with (a.out/'review_labels.csv').open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['frame','index','kind','x_px','y_px','review']);w.writeheader();w.writerows(index)
 (a.out/'review_index.json').write_text(json.dumps(dict(schema='vibrotrack-review/v1',algorithm_A=a.a,algorithm_B=a.b,match_px=a.match_px,levels=a.levels,source_sha256=hashlib.sha256(raw).hexdigest(),pages=pages,labels=index),indent=2),encoding='utf8')
 print(f'{len(prepared)} frames; {len(index)} disagreements; {len(pages)} PDF pages',flush=True)
if __name__=='__main__':main()
