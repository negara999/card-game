import sys, glob, cv2, json
sys.path.insert(0,'ml')
import deckbox2
from ultralytics import YOLO
from collections import Counter
from itertools import combinations
FPS_DIR="/tmp/deck10"; FPSEXT=10.0
m=YOLO('/tmp/deck_runs2/d/weights/best.pt')
files=sorted(glob.glob(f'{FPS_DIR}/f*.jpg'))
pres=[]
for i,f in enumerate(files):
    im=cv2.imread(f); pres.append((i, deckbox2.card_box(im)))
runs=[]; cur=None
for i,b in pres:
    if b is None:
        if cur: runs.append(cur); cur=None
        continue
    if cur is None: cur=[i,i]; cur[1]=i
    else: cur[1]=i
if cur: runs.append(cur)
runs=[r for r in runs if r[1]-r[0]+1>=3]
# classify each run by majority over up to 6 frames
order=[]
for s,e in runs:
    idxs=list(range(s,e+1))
    pick=idxs[::max(1,len(idxs)//6)][:6]
    votes=[]
    for i in pick:
        im=cv2.imread(files[i])
        r=m.predict(im,imgsz=640,conf=0.2,verbose=False)[0]
        best=None
        for b in r.boxes:
            cf=float(b.conf)
            if best is None or cf>best[1]: best=(r.names[int(b.cls)],cf)
        if best: votes.append(best[0])
    if not votes: continue
    c=Counter(votes).most_common(1)[0][0]
    if order and order[-1]==c: continue
    order.append(c)
print('RUNS',len(runs),'ORDER',len(order))
print(' '.join(order))
# deal + winner
RANKS='23456789TJQKA'; RV={r:i+2 for i,r in enumerate(RANKS)}
NAMES={0:'High Card',1:'One Pair',2:'Two Pair',3:'Three of a Kind',4:'Straight',5:'Flush',6:'Full House',7:'Four of a Kind',8:'Straight Flush'}
def ev5(cs):
    vs=sorted([RV[c[:-1]] for c in cs],reverse=True); suits=[c[-1] for c in cs]
    cnt=Counter(vs); g=sorted(cnt.items(),key=lambda kv:(-kv[1],-kv[0]))
    flush=len(set(suits))==1; u=sorted(set(vs),reverse=True)
    straight=len(u)==5 and u[0]-u[4]==4; wheel=set(u)=={14,2,3,4,5}
    if (straight or wheel) and flush: return (8,[u[0]] if not wheel else [5])
    if g[0][1]==4: return (7,[g[0][0]])
    if g[0][1]==3 and g[1][1]==2: return (6,[g[0][0],g[1][0]])
    if flush: return (5,vs)
    if straight: return (4,[5] if wheel else [u[0]])
    if g[0][1]==3: return (3,[g[0][0]]+[x[0] for x in g[1:]])
    if g[0][1]==2 and g[1][1]==2: return (2,[g[0][0],g[1][0],g[2][0]])
    if g[0][1]==2: return (1,[g[0][0]]+[x[0] for x in g[1:]])
    return (0,vs)
# remove duplicate cards (same rank+suit) keeping first
seen=set(); deck=[]
for c in order:
    if c in seen: continue
    seen.add(c); deck.append(c)
print('DEDUP',len(deck))
d=deck[:18]
if len(d)<18:
    print('NOT ENOUGH CARDS',len(d)); raise SystemExit
players={f'P{i+1}':[] for i in range(5)}; i=0
for _ in range(2):
    for p in range(5): players[f'P{p+1}'].append(d[i]); i+=1
i+=1; board=[d[i],d[i+1],d[i+2]]; i+=3; i+=1; board.append(d[i]); i+=1; i+=1; board.append(d[i])
print('HANDS:',{p:h for p,h in players.items()})
print('BOARD:',board)
res=[]
for p,h in players.items():
    best=None
    for combo in combinations(h+board,5):
        ev=ev5(combo)
        if best is None or ev>best[0]: best=(ev,combo)
    res.append((p,h,best))
top=max(r[2][0] for r in res)
win=[r[0] for r in res if r[2][0]==top]
for p,h,b in res: print(p,h,'->',NAMES[b[0][0]],b[0][1])
print('WINNER:',win,NAMES[top[0]],top[1])
