"""Read a card-shuffle video with the trained YOLO detector, recover the card
order, deal Texas Hold'em (5 players) and report the winner."""
import sys, os, json, glob, cv2, numpy as np
from collections import Counter, defaultdict
from ultralytics import YOLO

RANKS='23456789TJQKA'
def to_id(cls_name):
    # cls_name like '2D','10S','AH'
    rank=cls_name[:-1]; suit=cls_name[-1]
    return rank+suit

def read_video(path, model, fps=3, conf=0.25):
    cap=cv2.VideoCapture(path)
    if not cap.isOpened(): raise SystemExit('cannot open video')
    src_fps=cap.get(cv2.CAP_PROP_FPS) or 30
    step=max(1,int(round(src_fps/fps)))
    frames=[]; idx=0; samples=[]
    while True:
        ok,fr=cap.read()
        if not ok: break
        if idx % step == 0:
            t=idx/src_fps
            r=model.predict(fr, imgsz=640, conf=conf, verbose=False)[0]
            best=None
            for b in r.boxes:
                cf=float(b.conf)
                if best is None or cf>best[1]:
                    best=(r.names[int(b.cls)], cf, [int(v) for v in b.xyxy[0].tolist()])
            samples.append((t, best))
        idx+=1
    cap.release()
    # collapse into order: group by time windows, take majority confident class
    seq=[]
    for t,det in samples:
        if det is None:
            continue
        name,cf,box=det
        if seq and seq[-1][0]==name and t-seq[-1][2] < 2.5:
            seq[-1]=(name, seq[-1][1]+cf, t)
        else:
            seq.append((name, cf, t))
    order=[]
    for name,score,t in seq:
        # dedupe consecutive
        if not order or order[-1]!=name:
            order.append(name)
    return order, samples

def holdem_winner(order):
    # rank order of value
    def val(c):
        r=c[:-1]; return RANKS.index(r[:1] if r!='10' else '10')+2 if False else None
    deck=[c for c in order]
    needed=18
    if len(deck)<needed:
        return None, deck
    d=deck[:needed]
    players={f'P{i+1}':[] for i in range(5)}
    i=0
    for rnd in range(2):
        for p in range(5):
            players[f'P{p+1}'].append(d[i]); i+=1
    i+=1 # burn
    board=[d[i],d[i+1],d[i+2]]; i+=3
    i+=1; board.append(d[i]); i+=1
    i+=1; board.append(d[i])
    # evaluate
    from itertools import combinations
    order_rank='23456789TJQKA'
    RV={r:i+2 for i,r in enumerate(order_rank)}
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
    NAMES={0:'High Card',1:'One Pair',2:'Two Pair',3:'Three of a Kind',4:'Straight',5:'Flush',6:'Full House',7:'Four of a Kind',8:'Straight Flush'}
    res=[]
    for p,hole in players.items():
        best=None
        for combo in combinations(hole+board,5):
            e=ev5(combo)
            if best is None or e>best[0]: best=(e,combo)
        res.append((p,hole,best))
    top=max(r[2][0] for r in res)
    winners=[r[0] for r in res if r[2][0]==top]
    return res, board, winners, NAMES[top[0]]

if __name__=='__main__':
    model=YOLO(sys.argv[1]); video=sys.argv[2]
    order,samples=read_video(video,model)
    print('READ ORDER:', ' '.join(order))
    out=holdem_winner(order)
    if isinstance(out[0],str): print(out); raise SystemExit
    res,board,winners,handname=out
    print('Board:',board)
    for p,hole,best in res: print(p,hole,'->',handname if False else best[0])
    print('WINNER:',winners,handname)
