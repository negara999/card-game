"""Read a card-shuffle video with the trained YOLO detector, recover the card
order, deal Texas Hold'em (5 players) and report the winner.

    python ml/read_yolo_winner.py models/cards_yolo.onnx VIDEO
    python ml/read_yolo_winner.py --selftest

`MODEL` must be a YOLO detector (`.pt` from ultralytics or the exported
`models/cards_yolo.onnx`).  Note: `ml/_best.pt` is the CardNet *classifier*
checkpoint, not a YOLO model — loading it here fails on purpose.
"""
import sys
from collections import Counter
from itertools import combinations

RV={r:i+2 for i,r in enumerate('23456789TJQKA')}
NAMES={0:'High Card',1:'One Pair',2:'Two Pair',3:'Three of a Kind',4:'Straight',5:'Flush',6:'Full House',7:'Four of a Kind',8:'Straight Flush'}

def norm(cls_name):
    # model says '10S', the evaluator wants 'TS'
    return 'T'+cls_name[-1] if cls_name[:-1]=='10' else cls_name

def read_video(path, model, fps=10, conf=0.25, confirm=2, window=3):
    import cv2
    cap=cv2.VideoCapture(path)
    if not cap.isOpened(): raise SystemExit('cannot open video')
    src_fps=cap.get(cv2.CAP_PROP_FPS) or 30
    step=max(1,int(round(src_fps/fps)))
    idx=0; samples=[]
    while True:
        ok,fr=cap.read()
        if not ok: break
        if idx % step == 0:
            r=model.predict(fr, imgsz=640, conf=conf, verbose=False)[0]
            best=None
            for b in r.boxes:
                cf=float(b.conf)
                if best is None or cf>best[1]: best=(norm(r.names[int(b.cls)]), cf)
            samples.append((idx/src_fps, best))
        idx+=1
    cap.release()
    return confirm_order([s[1][0] if s[1] else None for s in samples], confirm, window), samples

def confirm_order(names, confirm=2, window=3):
    # a card counts once it is the top read in `confirm` of the last `window`
    # samples; each card is listed once (a deck has no repeats)
    order=[]; recent=[]
    for name in names:
        recent=(recent+[name])[-window:]
        if name and name not in order and recent.count(name)>=confirm: order.append(name)
    return order

def ev5(cs):
    vs=sorted([RV[c[:-1]] for c in cs],reverse=True); suits=[c[-1] for c in cs]
    g=sorted(Counter(vs).items(),key=lambda kv:(-kv[1],-kv[0]))
    kick=[x[0] for x in g[1:]]
    flush=len(set(suits))==1; u=sorted(set(vs),reverse=True)
    wheel=set(u)=={14,2,3,4,5}
    straight=wheel or (len(u)==5 and u[0]-u[4]==4)
    high=[5] if wheel else [u[0]]
    if straight and flush: return (8,high)
    if g[0][1]==4: return (7,[g[0][0]]+kick)
    if g[0][1]==3 and g[1][1]==2: return (6,[g[0][0],g[1][0]])
    if flush: return (5,vs)
    if straight: return (4,high)
    if g[0][1]==3: return (3,[g[0][0]]+kick)
    if g[0][1]==2 and g[1][1]==2: return (2,[g[0][0],g[1][0],g[2][0]])
    if g[0][1]==2: return (1,[g[0][0]]+kick)
    return (0,vs)

def holdem_winner(order, nplayers=5):
    """Deal 2 hole cards each, then burn/flop/burn/turn/burn/river.
    Returns None when the read is too short."""
    needed=nplayers*2+8
    if len(order)<needed: return None
    d=order[:needed]
    players={f'P{p+1}':[d[p],d[nplayers+p]] for p in range(nplayers)}
    i=nplayers*2
    board=d[i+1:i+4]+[d[i+5],d[i+7]]
    res=[]
    for p,hole in players.items():
        best=max(ev5(c) for c in combinations(hole+board,5))
        res.append((p,hole,best))
    top=max(r[2] for r in res)
    return res, board, [r[0] for r in res if r[2]==top], NAMES[top[0]]

def selftest():
    assert norm('10S')=='TS' and norm('AH')=='AH'
    assert ev5(['TS','JS','QS','KS','AS'])==(8,[14])
    assert ev5(['AS','2D','3H','4C','5S'])==(4,[5])            # wheel is a straight
    assert ev5(['AS','2S','3S','4S','5S'])==(8,[5])
    assert ev5(['6S','2D','3H','4C','5S'])>ev5(['AS','2D','3H','4C','5S'])
    assert ev5(['9S','9D','9H','9C','AS'])>ev5(['9S','9D','9H','9C','KS'])  # quads kicker
    assert ev5(['9S','9D','9H','KC','KS'])[0]==6 and ev5(['9S','9D','KH','KC','2S'])[0]==2
    assert confirm_order(['AS','AS',None,'KD','AS','KD','KD','2C'])==['AS','KD']  # no repeats, no 1-frame cards
    assert holdem_winner(['AS']*17) is None
    # P1 holds AS+AH, board pairs nothing: P1 wins with a pair of aces
    deck=['AS','2C','3D','4H','5S', 'AH','7D','8S','9C','TD', 'KC', 'KD','QH','6C', 'JC', '2S', 'JD', '3H']
    res,board,winners,name=holdem_winner(deck)
    assert board==['KD','QH','6C','2S','3H'] and winners==['P1'] and name=='One Pair', (board,winners,name)
    print('selftest ok')

def load_detector(model_path):
    """Load a YOLO detector and fail with a useful message for non-YOLO files."""
    from ultralytics import YOLO
    try:
        model = YOLO(model_path)
    except Exception as exc:
        raise SystemExit(
            f"'{model_path}' is not a YOLO model ({exc}).\n"
            "Use models/cards_yolo.onnx (the exported detector) or a YOLO "
            ".pt checkpoint. ml/_best.pt is the CardNet classifier, not a "
            "detector — run ml/read_video.py for that pipeline."
        )
    names = getattr(model, "names", None) or {}
    if len(names) < 50:
        raise SystemExit(
            f"'{model_path}' exposes {len(names)} classes; expected ~50 "
            "playing-card classes. Was this trained/exported with the card names?"
        )
    return model


def main():
    if sys.argv[1:] == ["--selftest"]:
        selftest()
        return
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    model = load_detector(sys.argv[1])
    order, samples = read_video(sys.argv[2], model)
    print(f"READ ORDER ({len(order)} cards from {len(samples)} samples):",
          " ".join(order))
    out = holdem_winner(order)
    if out is None:
        raise SystemExit(f"NOT ENOUGH CARDS: read {len(order)}, need 18")
    res, board, winners, handname = out
    print("Board:", board)
    for p, hole, best in res:
        print(p, hole, "->", NAMES[best[0]], best[1])
    print("WINNER:", winners, handname)


if __name__ == "__main__":
    main()
