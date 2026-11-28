import glob, cv2, os, sys, shutil, numpy as np, random
sys.path.insert(0,'ml'); import deckbox2
def bright(im,g=0.38,clahe=True):
    f=im.astype(np.float32)/255.0; b=np.clip(np.power(f,g)*255,0,255).astype(np.uint8)
    if clahe:
        lab=cv2.cvtColor(b,cv2.COLOR_BGR2LAB); l,a,bb=cv2.split(lab)
        l=cv2.createCLAHE(3.0,(8,8)).apply(l); b=cv2.cvtColor(cv2.merge([l,a,bb]),cv2.COLOR_LAB2BGR)
    return b
CLIPS={'cream':'/tmp/deck10/f*.jpg','gold1':'/tmp/v2mp4/f*.jpg','v5':'/tmp/v5f/f*.jpg','v3':'/tmp/v3full/f*.jpg'}
Y='/tmp/allcards'; shutil.rmtree(Y,ignore_errors=True)
for d in ['images/train','images/val','labels/train','labels/val']: os.makedirs(f'{Y}/{d}',exist_ok=True)
random.seed(3); made=0; k=0
for name,pat in CLIPS.items():
    files=sorted(glob.glob(pat))
    step=max(1,len(files)//150)
    for f in files[::step]:
        im=cv2.imread(f); b=deckbox2.card_box(bright(im))
        if b is None: continue
        a,x,y,ww,hh=b; H,W=im.shape[:2]
        split='val' if k%7==0 else 'train'; k+=1
        fn=f'{Y}/images/{split}/{name}_{made:05d}.jpg'; cv2.imwrite(fn,im,[cv2.IMWRITE_JPEG_QUALITY,92])
        cx=(x+ww/2)/W; cy=(y+hh/2)/H; bw=ww/W; bh=hh/H
        open(f'{Y}/labels/{split}/{name}_{made:05d}.txt','w').write(f'0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')
        made+=1
open(f'{Y}/data.yaml','w').write(f"path: {Y}\ntrain: images/train\nval: images/val\nnames:\n  0: card\n")
print('made',made,'train',len(os.listdir(f'{Y}/images/train')),'val',len(os.listdir(f'{Y}/images/val')))
