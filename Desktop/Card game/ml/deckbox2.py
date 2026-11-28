import cv2, numpy as np
def card_box(im):
    h,w=im.shape[:2]
    B,G,R=im[:,:,0].astype(int),im[:,:,1].astype(int),im[:,:,2].astype(int)
    V=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[:,:,2]
    warm=((R-B)>12)&(V>70)          # more permissive
    m=(warm.astype(np.uint8))*255
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((21,21),np.uint8))
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((5,5),np.uint8))
    cs=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    best=None
    for c in cs:
        a=cv2.contourArea(c); x,y,ww,hh=cv2.boundingRect(c)
        if a<5000: continue
        ar=ww/float(hh); af=a/(w*h); fill=a/float(ww*hh+1)
        long=max(ww,hh); short=min(ww,hh)
        if 0.28<short/float(long)<0.95 and 0.02<af<0.72 and short>70 and 100<long<820 and fill>0.5:
            if best is None or a>best[0]: best=(a,x,y,ww,hh)
    return best
