import glob, cv2, os, sys, json, random, shutil
import numpy as np
sys.path.insert(0,'ml'); import deckbox
SEG = [(1,3,'2D'),(6,6,'2S'),(7,7,'2S'),(10,10,'2H'),(14,14,'2C'),(15,15,'2C'),(19,19,'2C'),
 (20,20,'3D'),(24,24,'3D'),(25,25,'3H'),(29,29,'3S'),(32,32,'3S'),(33,34,'3S'),(37,38,'3C'),(40,40,'3C'),
 (41,41,'4C'),(46,46,'4H'),(50,50,'4D'),(51,51,'4D'),(53,53,'4S'),(54,54,'5C'),(57,57,'5C'),(58,58,'5S'),
 (62,62,'5D'),(65,66,'5H'),(69,69,'5H'),(70,70,'6D'),(75,75,'6H'),(78,78,'6C'),(82,83,'6C'),(86,86,'6S'),
 (89,89,'6S'),(90,90,'7S'),(93,93,'7S'),(94,95,'7H'),(99,99,'7D'),(100,100,'7D'),(103,103,'8C'),(110,110,'8D'),
 (111,111,'8D'),(114,115,'8S'),(117,117,'8S'),(118,118,'9H'),(122,122,'9D'),(126,126,'9C'),(130,131,'9S'),
 (134,134,'9S'),(135,135,'10S'),(141,141,'10H'),(144,144,'10C'),(145,145,'10C'),(148,148,'10D'),(152,152,'JS'),
 (154,154,'JH'),(155,155,'JD'),(156,156,'JH'),(159,160,'JH'),(165,165,'JH'),(166,166,'JC'),(170,170,'QH'),
 (174,174,'QC'),(178,178,'QD'),(182,182,'QS'),(186,186,'KH'),(190,190,'KS'),(191,191,'KS'),(193,193,'KS'),
 (194,194,'KC'),(198,198,'KD'),(202,202,'AC'),(205,205,'AC'),(206,206,'AS'),(209,210,'AD'),(213,214,'AH')]
def seg_of(f2):
    for a,b,c in SEG:
        if a<=f2<=b: return c
    return None
files=sorted(glob.glob('/tmp/deck2/f*.jpg'))
sprites={}  # card -> list of sprite images (BGR full card)
backgrounds=[]
for i,f in enumerate(files):
    im=cv2.imread(f); b=deckbox.card_box(im)
    lbl=seg_of(i+1)
    if b is None:
        if lbl is None: backgrounds.append(im)  # true gap -> felt
        continue
    if lbl is None: continue
    a,x,y,ww,hh=b
    # include the whole card: expand box a bit
    pad=int(0.06*max(ww,hh)); x0=max(0,x-pad); y0=max(0,y-pad); x1=min(im.shape[1],x+ww+pad); y1=min(im.shape[0],y+hh+pad)
    spr=im[y0:y1,x0:x1].copy()
    if spr.size==0: continue
    sprites.setdefault(lbl,[]).append(spr)
print('sprites cards',len(sprites),'backgrounds',len(backgrounds))
if not backgrounds: backgrounds=[cv2.imread(files[0])]
cards=sorted(sprites.keys(), key=lambda x:(['2','3','4','5','6','7','8','9','10','J','Q','K','A'].index(x[:-1]), 'CDHS'.index(x[-1])))
idx={c:i for i,c in enumerate(cards)}
Y='/tmp/decksynth'
shutil.rmtree(Y,ignore_errors=True)
for d in ['images/train','images/val','labels/train','labels/val']: os.makedirs(f'{Y}/{d}',exist_ok=True)
CW,CH=200,300  # standard card size
def sprite_std(c):
    s=random.choice(sprites[c]); return cv2.resize(s,(CW,CH))
random.seed(0); np.random.seed(0)
N=4000
for k in range(N):
    bg=random.choice(backgrounds).copy()
    H,W=bg.shape[:2]
    bg=cv2.resize(bg,(720,1280)) if (W,H)!=(720,1280) else bg
    H,W=bg.shape[:2]
    n=random.randint(1,5)
    labs=[]
    placed=[]
    for _ in range(n):
        c=random.choice(cards); spr=sprite_std(c)
        ang=random.uniform(-35,35); sc=random.uniform(0.35,0.9)
        w=int(CW*sc); h=int(CH*sc)
        spr2=cv2.resize(spr,(w,h))
        M=cv2.getRotationMatrix2D((w/2,h/2),ang,1.0)
        # bounding size after rotation
        cos=abs(M[0,0]); sin=abs(M[0,1]); nw=int(h*sin+w*cos); nh=int(h*cos+w*sin)
        M[0,2]+=nw/2-w/2; M[1,2]+=nh/2-h/2
        spr3=cv2.warpAffine(spr2,M,(nw,nh),borderValue=(0,0,0))
        # mask from alpha-ish (non-black corners): build mask
        msk=cv2.warpAffine(np.ones((h,w),np.uint8)*255,M,(nw,nh),borderValue=0)
        if nw>=W or nh>=H: continue
        x=random.randint(0,W-nw); y=random.randint(0,H-nh)
        # skip heavy overlap
        if any(not(x+nw<px or x>px+pw or y+nh<py or y>py+ph) for px,py,pw,ph in placed):
            pass
        roi=bg[y:y+nh,x:x+nw]
        roi[msk>0]=spr3[msk>0]
        bg[y:y+nh,x:x+nw]=roi
        # brightness jitter on sprite region
        placed.append((x,y,nw,nh))
        labs.append((idx[c],x,y,nw,nh))
    split='val' if k%10==0 else 'train'
    fn=f'{Y}/images/{split}/{k:05d}.jpg'; cv2.imwrite(fn,bg,[cv2.IMWRITE_JPEG_QUALITY,92])
    with open(f'{Y}/labels/{split}/{k:05d}.txt','w') as fh:
        for ci,x,y,w,h in labs:
            cx=(x+w/2)/W; cy=(y+h/2)/H; bw=w/W; bh=h/H
            fh.write(f'{ci} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')
names='\n'.join(f'  {i}: {c}' for i,c in enumerate(cards))
open(f'{Y}/data.yaml','w').write(f'path: {Y}\ntrain: images/train\nval: images/val\nnames:\n{names}\n')
json.dump(cards,open(f'{Y}/cards.json','w'))
print('generated',N,'train',len(os.listdir(f'{Y}/images/train')),'val',len(os.listdir(f'{Y}/images/val')))
