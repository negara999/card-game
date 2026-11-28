"""Extract labelled index crops from the peel videos using the known card order."""
import os, cv2, numpy as np, json
from PIL import Image, ImageDraw

# video 2 known order (51 cards), peel frames roughly 238..1000
ORDER = ['AS','AH','AC','KH','KC','KS','KD','QD','QC','QS','QH','JD','JC','JS','JH',
         'TD','TC','TS','TH','9S','9C','9H','9D','8D','8S','8C','8H','7D','7C','7S','7H',
         '6D','6C','6S','6H','5D','5C','5S','5H','4D','4C','4S','4H','3D','3C','3S','3H',
         '2D','2C','2S','2H']
CENTER = [243,266,288,300,313,325,337,340,345,352,377,389,407,431,443,
          457,469,481,493,501,509,517,525,527,528,537,553,573,593,595,605,
          621,633,645,651,669,693,711,717,755,763,781,799,815,847,865,899,
          911,925,961,975]
# canonical index crop for video2 full-res frames
X0,Y0,X1,Y1 = 492,312,648,408
SRC='/tmp/v2mp4'
OUT='ml/real'
os.makedirs(OUT,exist_ok=True)

def crop(n, dx=0, dy=0):
    f=f'{SRC}/f{n:04d}.jpg'
    im=cv2.imread(f)
    if im is None: return None
    c=im[Y0+dy:Y1+dy, X0+dx:X1+dx]
    return c if c.size else None

meta=[]; tiles=[]
for lbl,cf in zip(ORDER,CENTER):
    best=None; bestscore=-1
    for dx in (-8,0,8):
        for dy in (-6,0,6):
            for n in range(cf-3,cf+4):
                c=crop(n,dx,dy)
                if c is None: continue
                g=cv2.cvtColor(c,cv2.COLOR_BGR2GRAY)
                # sharpness = variance of laplacian (clear glyph)
                sc=cv2.Laplacian(g,cv2.CV_64F).var()
                if sc>bestscore: bestscore=sc; best=(c,n)
    if best is None: continue
    c,n=best
    rank=lbl[:-1]; suit=lbl[-1]
    fn=f'{OUT}/v2_{n:04d}_{rank}{suit}.png'
    cv2.imwrite(fn,c)
    meta.append({'file':os.path.abspath(fn),'rank':rank,'suit':suit,'frame':n})
    pil=Image.fromarray(cv2.cvtColor(c,cv2.COLOR_BGR2RGB)); pil=pil.resize((110,80))
    d=ImageDraw.Draw(pil); d.rectangle([0,0,40,12],fill=(0,0,0)); d.text((2,1),lbl,fill=(0,255,0)); tiles.append(pil)
json.dump(meta,open(f'{OUT}/meta.json','w'),indent=1)
cols=9; tw,th=110,80; rows=(len(tiles)+cols-1)//cols
s=Image.new('RGB',(cols*tw,rows*th),(0,0,0))
for k,t in enumerate(tiles): s.paste(t,((k%cols)*tw,(k//cols)*th))
s.save('/tmp/real_crops.jpg',quality=92)
print('saved',len(meta),'crops ->', '/tmp/real_crops.jpg', s.size)
