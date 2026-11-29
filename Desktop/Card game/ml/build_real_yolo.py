"""build_real_yolo.py — build a YOLO dataset from the example deal videos.

The card order in each video is known (read off the frames), so each sampled
frame is labelled with the card that is being dealt.  The index corner (rank +
suit) is located with the same ink-component heuristic used by the reader; a
generous box around the largest glyph is used as the object box.

    python ml/build_real_yolo.py --out /tmp/real_yolo
"""
import os, sys, json, glob, argparse
import cv2, numpy as np

RANKS = ['A','2','3','4','5','6','7','8','9','10','J','Q','K']
SUITS = ['S','H','C','D']
CLASSES = [r+s for r in RANKS for s in SUITS]          # 52, stable order

# (video, [(t0, t1, card), ...]) — windows where that card is the top card.
VIDEOS = [
    (r'F:/vhosts/card-game/video_2026-11-29_11-43-37.mp4', [
        (0.62,0.92,'AS'),(0.98,1.22,'KC'),(1.28,1.52,'10C'),
        (1.58,1.85,'8C'),(1.95,2.20,'7S'),(2.28,2.60,'5C')]),
    (r'F:/vhosts/card-game/video_2026-11-29_11-43-32.mp4', [
        (0.15,0.65,'AS'),(0.85,1.25,'QC'),(1.35,1.75,'JC'),(1.85,2.25,'10D'),
        (2.35,2.75,'10H'),(2.95,3.65,'8D'),(3.85,4.25,'7C'),(4.35,4.75,'7S'),
        (4.85,5.25,'6H'),(5.35,5.75,'5H'),(5.85,6.25,'4D'),(6.35,6.75,'3C'),
        (6.85,7.25,'2C'),(7.35,7.75,'2H')]),
    (r'F:/vhosts/card-game/video_2026-11-29_11-43-20.mp4', [
        (1.70,2.40,'AS'),(3.75,4.05,'10C'),(4.55,4.90,'7D'),(4.95,5.35,'7H'),
        (5.45,5.80,'5D'),(5.85,6.20,'10H'),(6.25,6.65,'4S'),(6.70,7.05,'QD'),
        (7.15,7.60,'QH')]),
]

OUT_W = 960          # save frames at 960x540 to keep the dataset small


def brighten(im, g=0.45):
    f = im.astype(np.float32) / 255.0
    return np.clip(np.power(f, g) * 255, 0, 255).astype(np.uint8)


def ink_mask(bim):
    gray = cv2.cvtColor(bim, cv2.COLOR_BGR2GRAY)
    dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, 51, 12)
    B, G, R = bim[:, :, 0].astype(int), bim[:, :, 1].astype(int), bim[:, :, 2].astype(int)
    red = ((R > G + 35) & (R > B + 30) & (R > 80)).astype(np.uint8) * 255
    return cv2.bitwise_or(dark, red)


def card_like(bim, x, y, w, h):
    """True when a glyph sits on the light card face (not the hand/table)."""
    H, W = bim.shape[:2]
    pad = 0.45
    x0 = max(0, int(x - pad * w)); y0 = max(0, int(y - pad * h))
    x1 = min(W, int(x + w + pad * w)); y1 = min(H, int(y + h + pad * h))
    reg = bim[y0:y1, x0:x1]
    if reg.size == 0:
        return False
    hsv = cv2.cvtColor(reg, cv2.COLOR_BGR2HSV)
    S = hsv[:, :, 1].astype(int); V = hsv[:, :, 2].astype(int)
    return ((V > 120) & (S < 95)).mean() > 0.28


def index_box(bim):
    """Return an xyxy box around the *top* card's index (rank + suit), or None.

    The held card's index is the highest glyph on the card face, so we take the
    card-like component with the smallest y (not simply the largest one, which
    is often the card underneath)."""
    m = ink_mask(bim)
    n, lab, st, cent = cv2.connectedComponentsWithStats(m, 8)
    H, W = bim.shape[:2]
    comps = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a < 600 or a > 20000 or w < 24 or h < 40:
            continue
        if y < 0.06 * H or y > 0.62 * H:        # index lives in the upper card
            continue
        ar = w / float(h)
        if not (0.3 < ar < 3.0):
            continue
        fill = a / float(w * h + 1)
        if fill < 0.12:
            continue
        if not card_like(bim, x, y, w, h):
            continue
        comps.append((y, -a, x, y, w, h))      # highest first, then largest
    if not comps:
        return None
    comps.sort()
    _, _, x, y, w, h = comps[0]
    cx, cy = x + w / 2.0, y + h / 2.0
    # pull in the nearest compact neighbour (the suit) so both are covered
    best = None
    for i in range(1, n):
        xx, yy, ww, hh, aa = st[i]
        if aa < 250 or ww < 10 or hh < 10:
            continue
        if not (0.45 < ww / float(hh) < 1.9):
            continue
        d = ((xx + ww / 2 - cx) ** 2 + (yy + hh / 2 - cy) ** 2) ** 0.5
        if d < 2.2 * max(w, h) and d > 0.25 * max(w, h):
            if best is None or d < best[0]:
                best = (d, xx, yy, ww, hh)
    if best is not None:
        _, xx, yy, ww, hh = best
        ux0 = min(x, xx); uy0 = min(y, yy)
        ux1 = max(x + w, xx + ww); uy1 = max(y + h, yy + hh)
    else:
        ux0, uy0, ux1, uy1 = x, y, x + w, y + h
    pad = 0.28 * max(ux1 - ux0, uy1 - uy0)
    x0 = max(0, ux0 - pad); y0 = max(0, uy0 - pad)
    x1 = min(W, ux1 + pad); y1 = min(H, uy1 + pad)
    return x0, y0, x1, y1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='/tmp/real_yolo')
    ap.add_argument('--fps', type=float, default=12)
    args = ap.parse_args()
    root = args.out
    for d in ('images/train', 'images/val', 'labels/train', 'labels/val'):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    cls_idx = {c: i for i, c in enumerate(CLASSES)}
    made = 0
    for vi, (video, events) in enumerate(VIDEOS):
        cap = cv2.VideoCapture(video)
        if not cap.isOpened():
            print('cannot open', video); continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 60
        step = max(1, int(round(fps / args.fps)))
        frames = {}
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames[i] = fr
            i += 1
        cap.release()
        for ei, (t0, t1, card) in enumerate(events):
            f0, f1 = int(t0 * fps), int(t1 * fps)
            for f in range(f0, f1, step):
                if f not in frames:
                    continue
                fr = frames[f]
                bim = brighten(fr)
                box = index_box(bim)
                if box is None:
                    continue
                H, W = fr.shape[:2]
                sx, sy = OUT_W / W, (OUT_W * H / W) / H
                out = cv2.resize(fr, (OUT_W, int(round(H * OUT_W / W))))
                x0, y0, x1, y1 = box
                cx = (x0 + x1) / 2 / W; cy = (y0 + y1) / 2 / H
                bw = (x1 - x0) / W; bh = (y1 - y0) / H
                split = 'val' if (made % 7 == 0) else 'train'
                name = f'v{vi}_e{ei:02d}_f{f:05d}'
                cv2.imwrite(os.path.join(root, 'images', split, name + '.jpg'), out,
                            [cv2.IMWRITE_JPEG_QUALITY, 88])
                with open(os.path.join(root, 'labels', split, name + '.txt'), 'w') as fh:
                    fh.write(f'{cls_idx[card]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n')
                made += 1
        print(f'video {vi}: done ({made} total)')
    names = '\n'.join(f'  {i}: {c}' for i, c in enumerate(CLASSES))
    with open(os.path.join(root, 'data.yaml'), 'w') as fh:
        fh.write(f'path: {root}\ntrain: images/train\nval: images/val\nnames:\n{names}\n')
    print('dataset:', root, 'images:', made,
          'train:', len(os.listdir(os.path.join(root, 'images/train'))),
          'val:', len(os.listdir(os.path.join(root, 'images/val'))))


if __name__ == '__main__':
    main()
