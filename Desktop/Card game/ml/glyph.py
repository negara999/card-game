import cv2, numpy as np

def glyph_crop(img, size=64, margin=0.35):
    B,G,R = img[:,:,0].astype(int), img[:,:,1].astype(int), img[:,:,2].astype(int)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    black = gray < 108
    red = (R > G+40) & (R > B+35) & (R > 105)
    ink = ((black | red).astype(np.uint8))*255
    ink = cv2.dilate(ink, np.ones((3,3),np.uint8))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((9,9),np.uint8))
    cs = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    best=None
    for c in cs:
        a=cv2.contourArea(c); x,y,ww,hh=cv2.boundingRect(c)
        if a<150 or ww<10 or hh<14: continue
        if best is None or a>best[0]: best=(a,x,y,ww,hh)
    if best is None:
        return cv2.resize(img,(size,size))
    _,x,y,ww,hh=best
    mx=int(ww*margin); my=int(hh*margin)
    x0=max(0,x-mx); y0=max(0,y-my); x1=min(img.shape[1],x+ww+mx); y1=min(img.shape[0],y+hh+my)
    c=img[y0:y1,x0:x1]
    if c.size==0: c=img
    return cv2.resize(c,(size,size),interpolation=cv2.INTER_AREA)

def glyph_crop2(img, size=64):
    B,G,R = img[:,:,0].astype(int), img[:,:,1].astype(int), img[:,:,2].astype(int)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    black = gray < 108
    red = (R > G+55) & (R > B+50) & (R > 100) & (gray < 175)
    ink = ((black | red).astype(np.uint8))*255
    ink = cv2.dilate(ink, np.ones((3,3),np.uint8))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((7,7),np.uint8))
    cs = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    best=None
    for c in cs:
        a=cv2.contourArea(c); x,y,ww,hh=cv2.boundingRect(c)
        if a<150 or ww<10 or hh<14: continue
        if best is None or a>best[0]: best=(a,x,y,ww,hh)
    if best is None: return cv2.resize(img,(size,size))
    _,x,y,ww,hh=best
    # suit blob; expand up-left to include the rank numeral
    x0=int(x - 1.15*ww); y0=int(y - 1.25*hh)
    x1=int(x + 1.25*ww); y1=int(y + 1.35*hh)
    x0=max(0,x0); y0=max(0,y0); x1=min(img.shape[1],x1); y1=min(img.shape[0],y1)
    c=img[y0:y1,x0:x1]
    if c.size==0: c=img
    return cv2.resize(c,(size,size),interpolation=cv2.INTER_AREA)
