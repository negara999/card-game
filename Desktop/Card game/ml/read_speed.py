import sys, glob, cv2, json
sys.path.insert(0,'ml')
import deckbox2
from ultralytics import YOLO
from collections import Counter
VID=sys.argv[1] if len(sys.argv)>1 else "/Users/negara999/Downloads/2026-11-26 21.35.22.mp4"
MODEL=sys.argv[2] if len(sys.argv)>2 else "/tmp/deck_runs2/d/weights/best.pt"
FPS_DIR=sys.argv[3] if len(sys.argv)>3 else "/tmp/deck10"
FPSEXT=float(sys.argv[4]) if len(sys.argv)>4 else 10.0
cards=json.load(open('/tmp/deckyolo2/cards.json'))
m=YOLO(MODEL)
files=sorted(glob.glob(f'{FPS_DIR}/f*.jpg'))
pres=[]
for i,f in enumerate(files):
    im=cv2.imread(f); b=deckbox2.card_box(im)
    pres.append((i, b, im))
# runs of present
runs=[]; cur=None
for i,b,im in pres:
    if b is None:
        if cur: runs.append(cur); cur=None
        continue
    if cur is None: cur=[i,i,[(i,b)]]
    else: cur[1]=i; cur[2].append((i,b))
if cur: runs.append(cur)
# keep runs >= 0.25s
minlen=int(0.25*FPSEXT)
runs=[r for r in runs if (r[1]-r[0]+1)>=minlen]
print(f'frames={len(files)} dur={len(files)/FPSEXT:.1f}s fps={FPSEXT:.0f} card-appearances={len(runs)}')
lens=[r[1]-r[0]+1 for r in runs]
print(f'avg appearance {sum(lens)/len(lens)/FPSEXT:.2f}s  -> ~{len(runs)/(len(files)/FPSEXT):.2f} cards/sec')
order=[]; details=[]
for (s,e,items) in runs:
    # best frame = largest box
    bi,bb=max(items,key=lambda t: t[1][3]*t[1][4])
    im=pres[bi][2]
    r=m.predict(im,imgsz=640,conf=0.15,verbose=False)[0]
    best=None
    for b in r.boxes:
        cf=float(b.conf)
        if best is None or cf>best[1]: best=(r.names[int(b.cls)],cf)
    if best is None: continue
    name,cf=best
    order.append((name,round(cf,2),bi+1))
    details.append((s,e,name,round(cf,2)))
print('READ ORDER:')
print(' '.join(n for n,_,_ in order))
json.dump(details,open('/tmp/deck_read_details.json','w'))
