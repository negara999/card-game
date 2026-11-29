"""
read_faceon.py — for clear, face-on card videos: detect the card, crop its four
corner indices, classify each, and pick the most confident. Prints the cards in
order of first appearance.

    python3 ml/read_faceon.py VIDEO --fps 2 --debug out/
"""

import os, glob, json, argparse, subprocess, tempfile
import numpy as np, cv2, onnxruntime as ort

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.path.join(ROOT, "models", "cardnet.onnx")
LABELS = os.path.join(ROOT, "models", "labels.json")
SUIT_CHAR = {"S": "\u2660", "H": "\u2665", "C": "\u2663", "D": "\u2666"}


def brighten(bgr, gamma=0.45):
    """Normalise dark phone video before card detection."""
    f = bgr.astype(np.float32) / 255.0
    return np.clip(np.power(f, gamma) * 255, 0, 255).astype(np.uint8)



class Clf:
    def __init__(self):
        so = ort.SessionOptions(); so.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(MODEL, so, providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        m = json.load(open(LABELS)); self.ranks = m["ranks"]; self.suits = m["suits"]

    def go(self, crop):
        img = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
        img = img[:, :, ::-1].astype(np.float32) / 255.0
        x = np.ascontiguousarray(img.transpose(2, 0, 1)[None])
        rl, sl = self.sess.run(None, {self.inp: x})
        rp = softmax(rl[0]); sp = softmax(sl[0])
        ri = int(rp.argmax()); si = int(sp.argmax())
        return self.ranks[ri], self.suits[si], float(rp[ri]), float(sp[si])


def softmax(x):
    x = x - x.max(); e = np.exp(x); return e / e.sum()


def detect_card(im):
    b, g, r = im[:, :, 0].astype(int), im[:, :, 1].astype(int), im[:, :, 2].astype(int)
    m = ((r > 150) & (g > 135) & (b < 160) & ((r - b) > 22) & ((g - b) > 8)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        # fall back to bright/white card on a darker table
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        m = (((hsv[:, :, 2] > 160) & (hsv[:, :, 1] < 70))).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
        if n < 2:
            return None
    k = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h, area = st[k]
    if area < 0.01 * im.shape[0] * im.shape[1]:
        return None
    return x, y, w, h


def classify_frame(clf, im):
    im = brighten(im)
    box = detect_card(im)
    if not box:
        return None
    x, y, w, h = box
    pad = int(0.12 * max(w, h))          # include the white border with the index
    X0 = max(0, x - pad); Y0 = max(0, y - pad)
    X1 = min(im.shape[1], x + w + pad); Y1 = min(im.shape[0], y + h + pad)
    card = im[Y0:Y1, X0:X1]
    w, h = card.shape[1], card.shape[0]
    cw, ch = int(w * 0.20), int(h * 0.26)
    corners = {
        "tl": card[0:ch, 0:cw],
        "tr": card[0:ch, w - cw:w],
        "bl": cv2.rotate(card[h - ch:h, 0:cw], cv2.ROTATE_180),
        "br": cv2.rotate(card[h - ch:h, w - cw:w], cv2.ROTATE_180),
    }
    best = None
    for name, crop in corners.items():
        if crop.size == 0 or min(crop.shape[:2]) < 8:
            continue
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if (g < 110).mean() < 0.008:      # blank corner
            continue
        rank, suit, pr, ps = clf.go(crop)
        score = pr * ps
        if best is None or score > best[0]:
            best = (score, rank, suit, pr, ps, name, crop.copy(), (x, y, w, h))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--fps", type=float, default=2)
    ap.add_argument("--min-score", type=float, default=0.6)
    ap.add_argument("--debug", default=None)
    args = ap.parse_args()

    clf = Clf()
    tmp = tempfile.mkdtemp(prefix="faceon_")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", args.video,
                    "-vf", f"fps={args.fps}", os.path.join(tmp, "f_%05d.png")], check=True)
    frames = sorted(glob.glob(os.path.join(tmp, "f_*.png")))
    print("frames:", len(frames))

    per = []
    for i, f in enumerate(frames):
        im = cv2.imread(f)
        best = classify_frame(clf, im)
        per.append(best)
        if best and best[0] >= args.min_score:
            s, r, su, pr, ps, cn, crop, box = best
            print(f"  f{i:03d} t={i/args.fps:5.2f}s  {r}{SUIT_CHAR[su]}  p={pr:.2f}/{ps:.2f} [{cn}]")
        if args.debug and best:
            os.makedirs(args.debug, exist_ok=True)
            cv2.imwrite(os.path.join(args.debug, f"c{i:03d}_{best[1]}{SUIT_CHAR[best[2]]}_{best[0]:.2f}.png"),
                        cv2.resize(best[6], (128, 128), interpolation=cv2.INTER_NEAREST))

    seq, seen = [], set()
    for b in per:
        if not b or b[0] < args.min_score:
            continue
        cid = f"{b[1]}|{b[2]}"
        if cid in seen:
            continue
        seen.add(cid); seq.append((b[1], b[2]))
    print("\nCards read:", " ".join(f"{r}{SUIT_CHAR[s]}" for r, s in seq))
    print("count:", len(seq))


if __name__ == "__main__":
    main()
