"""
read_video.py — run the trained rank+suit classifier on a real video and list
the cards it reads, in order.

Instead of finding the whole card (hard on a bright table), it finds compact
ink glyph clusters (the rank + suit at the corner), crops each, and asks the
classifier. Big skin/shadow regions are filtered out by shape/area.

    python3 ml/read_video.py VIDEO.mp4 --fps 15 --debug out/
"""

import os
import glob
import json
import argparse
import subprocess
import tempfile
import numpy as np
import cv2
import onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "cardnet.onnx")
LABELS = os.path.join(ROOT, "models", "labels.json")

SUIT_CHAR = {"S": "\u2660", "H": "\u2665", "C": "\u2663", "D": "\u2666"}


def brighten(bgr, gamma=0.45):
    """Lift underexposed phone video before thresholding (a dark frame has
    almost no pixels above the hard-coded brightness thresholds below)."""
    f = bgr.astype(np.float32) / 255.0
    return np.clip(np.power(f, gamma) * 255, 0, 255).astype(np.uint8)



class Classifier:
    def __init__(self, model_path=MODEL):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(model_path, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        meta = json.load(open(LABELS))
        self.ranks = meta["ranks"]
        self.suits = meta["suits"]

    def classify(self, bgr_crop):
        img = cv2.resize(bgr_crop, (64, 64), interpolation=cv2.INTER_AREA)
        img = img[:, :, ::-1].astype(np.float32) / 255.0   # BGR->RGB
        x = np.ascontiguousarray(img.transpose(2, 0, 1)[None])
        rl, sl = self.sess.run(None, {self.inp: x})
        rp = softmax(rl[0]); sp = softmax(sl[0])
        ri = int(rp.argmax()); si = int(sp.argmax())
        return (self.ranks[ri], self.suits[si], float(rp[ri]), float(sp[si]))


def softmax(x):
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _merge_boxes(comps, gap_frac=0.8):
    merged = True
    while merged:
        merged = False
        for i in range(len(comps)):
            for j in range(i + 1, len(comps)):
                a, b = comps[i], comps[j]
                gap = gap_frac * max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
                if not (a[2] + gap < b[0] or b[2] + gap < a[0] or
                        a[3] + gap < b[1] or b[3] + gap < a[1]):
                    comps[i] = [min(a[0], b[0]), min(a[1], b[1]),
                                max(a[2], b[2]), max(a[3], b[3]), a[4] + b[4]]
                    comps.pop(j)
                    merged = True
                    break
            if merged:
                break
    return comps


def glyph_candidates(bgr, max_candidates=8):
    """Compact dark/red glyph clusters (rank + suit) anywhere in the frame."""
    h, w = bgr.shape[:2]
    W = 400
    H = max(1, int(h * W / w))
    small = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    b, g, r = small[:, :, 0].astype(int), small[:, :, 1].astype(int), small[:, :, 2].astype(int)
    dark = gray < 115
    red = (r > 145) & ((r - g) > 90) & ((r - b) > 80)          # card red, not skin
    ink = (dark | red).astype(np.uint8)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    m = 3
    ink[:m, :] = 0; ink[-m:, :] = 0; ink[:, :m] = 0; ink[:, -m:] = 0

    n, lab, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    total = W * H
    comps = []
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        if area < 0.0002 * total or area > 0.02 * total:
            continue
        if ww < 4 or hh < 4:
            continue
        fill = area / (ww * hh)
        if fill < 0.10:
            continue
        if ww / hh > 6 or hh / ww > 6:
            continue
        comps.append([x, y, x + ww, y + hh, area])
    if not comps:
        return []
    comps = _merge_boxes(comps)
    # group small clusters; map back to original coordinates
    sx, sy = w / W, h / H
    out = []
    for x0, y0, x1, y1, area in comps:
        bw, bh = x1 - x0, y1 - y0
        if bw < 5 or bh < 5:
            continue
        out.append((int(x0 * sx), int(y0 * sy), int(x1 * sx), int(y1 * sy), area))
    return out[:20]


def crop_is_cardlike(crop):
    """A card-corner crop: mostly light card, some ink, little skin."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0].astype(int), hsv[:, :, 1].astype(int), hsv[:, :, 2].astype(int)
    frac_light = ((V > 135) & (S < 85)).mean()
    frac_skin = (((H >= 4) & (H <= 28)) & (S > 55) & (S < 140) & (V > 110)).mean()
    b, g, r = crop[:, :, 0].astype(int), crop[:, :, 1].astype(int), crop[:, :, 2].astype(int)
    ink = ((V < 110) | ((r > 140) & ((r - g) > 85) & ((r - b) > 75)))
    frac_ink = ink.mean()
    return frac_light > 0.45 and frac_skin < 0.18 and 0.015 < frac_ink < 0.45


def classify_frame(clf, bgr):
    bgr = brighten(bgr)
    best = None
    for (x0, y0, x1, y1, _area) in glyph_candidates(bgr):
        cw, ch = x1 - x0, y1 - y0
        s = int(max(cw, ch) * 0.6)
        cx0 = max(0, x0 - s); cy0 = max(0, y0 - s)
        cx1 = min(bgr.shape[1], x1 + s); cy1 = min(bgr.shape[0], y1 + s)
        crop = bgr[cy0:cy1, cx0:cx1]
        if crop.size == 0 or min(crop.shape[:2]) < 10:
            continue
        if not crop_is_cardlike(crop):
            continue
        rank, suit, pr, ps = clf.classify(crop)
        score = pr * ps
        if best is None or score > best[0]:
            best = (score, rank, suit, pr, ps, (cx0, cy0, cx1, cy1), crop.copy())
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--fps", type=float, default=15)
    ap.add_argument("--debug", default=None)
    ap.add_argument("--min-score", type=float, default=0.35)
    args = ap.parse_args()

    clf = Classifier()
    tmp = tempfile.mkdtemp(prefix="readvideo_")
    out = os.path.join(tmp, "f_%05d.png")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", args.video,
                    "-vf", f"fps={args.fps}", out], check=True)
    frames = sorted(glob.glob(os.path.join(tmp, "f_*.png")))
    print("frames:", len(frames))

    per_frame = []
    for i, f in enumerate(frames):
        bgr = cv2.imread(f)
        best = classify_frame(clf, bgr)
        per_frame.append(best)
        if best and best[0] >= args.min_score:
            score, rank, suit, pr, ps, cb, crop = best
            print(f"  f{i:03d} t={i/args.fps:5.2f}s  {rank}{SUIT_CHAR[suit]}  "
                  f"p_rank={pr:.2f} p_suit={ps:.2f}")
        if args.debug:
            os.makedirs(args.debug, exist_ok=True)
            vis = bgr.copy()
            if best:
                x0, y0, x1, y1 = best[5]
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 215, 255), 2)
                cv2.imwrite(os.path.join(args.debug,
                            f"crop{i:03d}_{best[1]}{SUIT_CHAR[best[2]]}_{best[0]:.2f}.png"),
                            cv2.resize(best[6], (128, 128), interpolation=cv2.INTER_NEAREST))
            cv2.imwrite(os.path.join(args.debug, f"f{i:03d}.jpg"), vis)

    seq = []
    seen = set()
    for r in per_frame:
        if not r:
            continue
        score, rank, suit, pr, ps, cb, crop = r
        if score < args.min_score:
            continue
        cid = f"{rank}|{suit}"
        if cid in seen:
            continue
        seen.add(cid)
        seq.append((rank, suit))
    print("\nCards read (order of first appearance):")
    print("  " + " ".join(f"{r}{SUIT_CHAR[s]}" for r, s in seq))


if __name__ == "__main__":
    main()
