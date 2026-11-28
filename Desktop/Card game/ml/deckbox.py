import cv2, numpy as np
def card_box(im):
    h,w=im.shape[:2]
    B,G,R=im[:,:,0].astype(int),im[:,:,1].astype(int),im[:,:,2].astype(int)
    V=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[:,:,2]
    warm=((R-B)>20)&(V>85)
    m=(warm.astype(np.uint8))*255
    m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((17,17),np.uint8))
    m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((7,7),np.uint8))
    cs=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    best=None
    for c in cs:
        a=cv2.contourArea(c); x,y,ww,hh=cv2.boundingRect(c)
        if a<8000: continue
        ar=ww/float(hh); af=a/(w*h); fill=a/float(ww*hh+1)
        if 0.3<ar<2.2 and 0.025<af<0.65 and ww>80 and hh>110 and fill>0.6:
            if best is None or a>best[0]: best=(a,x,y,ww,hh)
    return best
