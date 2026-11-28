import cv2, glob, numpy as np
from PIL import Image, ImageDraw
def montage(src, frames, crop, scale, out, g=0.42):
    files=sorted(glob.glob(f'{src}/f*.jpg'))
    x0,y0,x1,y1=crop; tiles=[]
    for n in frames:
        if n>len(files): continue
        im=cv2.imread(files[n-1]).astype(np.float32)/255.0
        im=np.clip(np.power(im,g)*255,0,255).astype(np.uint8)
        c=im[y0:y1,x0:x1]
        c=cv2.resize(c,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC)
        pil=Image.fromarray(cv2.cvtColor(c,cv2.COLOR_BGR2RGB))
        d=ImageDraw.Draw(pil); d.rectangle([0,0,44,13],fill=(0,0,0)); d.text((2,1),str(n),fill=(0,255,0))
        tiles.append(pil)
    if not tiles: print('none'); return
    tw=max(t.width for t in tiles); th=max(t.height for t in tiles); cols=5; rows=(len(tiles)+cols-1)//cols
    s=Image.new('RGB',(cols*tw,rows*th),(0,0,0))
    for k,t in enumerate(tiles): s.paste(t,((k%cols)*tw,(k//cols)*th))
    s.save(out,quality=90); print(out,s.size)
montage('/tmp/v2',[140,160,300,420,700],(350,240,560,420),2.4,'/tmp/reg1.jpg')
montage('/tmp/v5f',[60,120,400,800,1000],(370,10,580,190),2.4,'/tmp/reg5.jpg')
