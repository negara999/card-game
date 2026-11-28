"""Template-matching card reader built from real peel crops.

Builds a bank of index templates (from video 2 crops) and, for any frame,
slides them over the frame at several scales to find + identify the card.
"""
import os, json, glob, cv2, numpy as np

class TempReader:
    def __init__(self, meta_path='ml/real/meta.json', bank=None):
        meta = json.load(open(meta_path))
        self.items = []
        for e in meta:
            im = cv2.imread(e['file'])
            if im is None: continue
            g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (72, 44))
            g = (g.astype(np.float32) - g.mean()) / (g.std() + 1e-6)
            self.items.append((e['rank'], e['suit'], g))
        self.scales = [0.6, 0.75, 0.9, 1.05, 1.25, 1.5, 1.8]

    def read(self, frame):
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = cv2.GaussianBlur(g, (3, 3), 0)
        best = (-2, None, None)
        for (r, s, tpl) in self.items:
            for sc in self.scales:
                th, tw = int(44*sc), int(72*sc)
                if th >= g.shape[0] or tw >= g.shape[1] or th < 12: continue
                t = cv2.resize(tpl.astype(np.float32), (tw, th))
                res = cv2.matchTemplate(g.astype(np.float32), t, cv2.TM_CCOEFF_NORMED)
                mn, mx, mnl, mxl = cv2.minMaxLoc(res)
                if mx > best[0]:
                    best = (mx, (r, s), (mxl, sc))
        return best

if __name__ == '__main__':
    import sys
    tr = TempReader()
    frames = [int(x) for x in sys.argv[1].split(',')]
    files = sorted(glob.glob('/tmp/v2mp4/f*.jpg'))
    for n in frames:
        im = cv2.imread(files[n-1])
        sc, card, loc = tr.read(im)
        print(f'f{n}: {card} conf={sc:.3f} at {loc}')
