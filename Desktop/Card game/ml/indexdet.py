"""Locate and crop a card's index (rank+suit) corner."""
import cv2, numpy as np

def brighten(im, g=0.42):
    f = im.astype(np.float32) / 255.0
    return np.clip(np.power(f, g) * 255, 0, 255).astype(np.uint8)

def card_mask(bim, h_lo=0.08, h_hi=0.60):
    h, w = bim.shape[:2]
    g = cv2.cvtColor(bim, cv2.COLOR_BGR2GRAY)
    band = np.zeros((h, w), np.uint8); band[int(h*h_lo):int(h*h_hi), :] = 1
    m = ((g > 120) & (band > 0)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((17,17), np.uint8))
    return m

def find_card(bim):
    h, w = bim.shape[:2]
    m = card_mask(bim)
    cs = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    best = None
    for c in cs:
        a = cv2.contourArea(c); x,y,ww,hh = cv2.boundingRect(c)
        if a < 8000: continue
        ar = ww/float(hh)
        if 0.9 < ar < 2.8 and ww > 100 and hh > 60 and hh < 420:
            if best is None or a > best[0]: best = (a,x,y,ww,hh)
    return best

def find_ink(bim):
    """Find strongest compact ink glyph (rank) in the image."""
    h, w = bim.shape[:2]
    B,G,R = bim[:,:,0].astype(int), bim[:,:,1].astype(int), bim[:,:,2].astype(int)
    gray = cv2.cvtColor(bim, cv2.COLOR_BGR2GRAY)
    black = (gray < 105)
    red = (R > G + 45) & (R > B + 40) & (R > 110)
    ink = (black | red).astype(np.uint8)*255
    band = np.zeros((h,w), np.uint8); band[int(h*0.10):int(h*0.62), :] = 1
    ink = (ink & (band*255))
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    cs = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    cands = []
    for c in cs:
        a = cv2.contourArea(c); x,y,ww,hh = cv2.boundingRect(c)
        if a < 250 or a > 9000: continue
        if ww < 14 or hh < 20: continue
        ar = ww/float(hh)
        if 0.25 < ar < 1.6:
            cands.append((a,x,y,ww,hh))
    if not cands: return None
    # rank glyph is the largest compact ink blob
    cands.sort(key=lambda t: -t[0])
    return cands[0]

if __name__ == "__main__":
    import sys, glob
    f = sys.argv[1]
    im = cv2.imread(f); bim = brighten(im)
    print("card", find_card(bim))
    print("ink", find_ink(bim))
