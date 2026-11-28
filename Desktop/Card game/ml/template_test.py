import os, subprocess, json
import numpy as np, cv2

DUR=119.848; N=52
RANKS=["2","3","4","5","6","7","8","9","10","J","Q","K"]; SM=["H","S","C","D"]; SA=["C","D","H","S"]
order=[(r,s) for r in RANKS for s in SM]+[("A",s) for s in SA]

def gold_bbox(im):
    b,g,r=im[:,:,0].astype(int),im[:,:,1].astype(int),im[:,:,2].astype(int)
    m=((r>150)&(g>135)&(b<160)&((r-b)>22)&((g-b)>8)).astype(np.uint8)
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((25,25),np.uint8))
    n,lab,st,_=cv2.connectedComponentsWithStats(m,8)
    if n<2: return None
    k=1+int(np.argmax(st[1:,4])); x,y,w,h,a=st[k]
    return x,y,w,h

def build_templates(size=40):
    os.makedirs('/tmp/tpl',exist_ok=True)
    tmpls=[]
    for k in range(N):
        t=(k+0.5)*DUR/N; p=f'/tmp/tpl/src_{k:02d}.png'
        if not os.path.exists(p):
            subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-ss',f'{t:.3f}','-i','/Users/negara999/Downloads/full','-frames:v','1','-vf','scale=1280:-2','-y',p],check=True)
        im=cv2.imread(p); bb=gold_bbox(im)
        if not bb: continue
        x,y,w,h=bb; pad=int(0.20*max(w,h)); X0=max(0,x-pad);Y0=max(0,y-pad);X1=min(im.shape[1],x+w+pad);Y1=min(im.shape[0],y+h+pad)
        card=im[Y0:Y1,X0:X1]; H,W=card.shape[:2]
        crop=card[0:int(H*0.55),0:int(W*0.42)]
        g=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY); g=cv2.resize(g,(size,size),interpolation=cv2.INTER_AREA)
        tmpls.append({'k':k,'label':order[k],'img':g})
    return tmpls

def rots(t):
    return [t, cv2.rotate(t,cv2.ROTATE_90_CLOCKWISE), cv2.rotate(t,cv2.ROTATE_180), cv2.rotate(t,cv2.ROTATE_90_COUNTERCLOCKWISE)]

def match_frame(tmpls, frame_gray, scales=(0.6,0.8,1.0,1.3,1.7)):
    best=[]
    for T in tmpls:
        bs=-1; bsc=None
        for r in rots(T['img']):
            for s in scales:
                tt=cv2.resize(r,(max(8,int(40*s)),max(8,int(40*s))),interpolation=cv2.INTER_AREA)
                if tt.shape[0]>=frame_gray.shape[0] or tt.shape[1]>=frame_gray.shape[1]: continue
                res=cv2.matchTemplate(frame_gray,tt,cv2.TM_CCOEFF_NORMED)
                v=float(res.max())
                if v>bs: bs=v
        best.append((bs,T['label'],T['k']))
    best.sort(reverse=True)
    return best

if __name__=='__main__':
    tmpls=build_templates()
    print('templates',len(tmpls))
    # test on a shuffle frame
    for t in [3.0,4.5,5.75,6.5]:
        subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-ss',f'{t}','-i','/Users/negara999/Downloads/2026-11-26 23.43.39.mp4','-frames:v','1','-y','/tmp/tpl/fr.png'],check=True)
        fr=cv2.cvtColor(cv2.imread('/tmp/tpl/fr.png'),cv2.COLOR_BGR2GRAY)
        r=match_frame(tmpls,fr)
        print(f"t={t}:", [(lab, round(sc,3)) for sc,lab,k in r[:6]])
