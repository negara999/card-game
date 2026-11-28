#!/usr/bin/env python3
"""
card_reader.py — identify playing cards in a video by their corner symbols.

The cards may be lying face-down; what matters is that the corner index
(the rank glyph + suit symbol, e.g. "2" and a red diamond) is visible.

Two-step workflow
-----------------
1) Learn a deck from a reference video (each card shown once, in order):

       python3 tools/card_reader.py enroll reference.mp4 labels.txt -o deck/

   `labels.txt` is one card per line in the order the cards appear, e.g.
       AS
       2S
       ...
       KD

   The tool samples the video, finds the card corner in each segment, and
   saves a template per card in `deck/` (named by label).

2) Read a game video using those templates:

       python3 tools/card_reader.py read game.mp4 -t deck/ --debug out/

   It prints the cards it recognises, in the order they first appear.

Card labels use rank + suit letter: A 2 3 4 5 6 7 8 9 T J Q K and
S H C D (spade, heart, club, diamond). Example: "TD" = ten of diamonds.

Requirements: ffmpeg on PATH, numpy, Pillow, scipy.
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

FPS = 6                      # frames sampled per second of video
DESC = 48                    # normalised template size (DESC x DESC)
RANK_CHARS = set("A23456789TJQK")
SUIT_CHARS = set("SHCD")


# ─────────────────────────────────────────────────────────────────────────────
# ffmpeg helpers
# ─────────────────────────────────────────────────────────────────────────────
def ffmpeg_bin():
    for cand in (shutil.which("ffmpeg"), "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg"):
        if cand and os.path.exists(cand):
            return cand
    raise SystemExit("ffmpeg not found. Install it (e.g. `brew install ffmpeg`).")


def extract_frames(video, fps=FPS):
    """Return a list of PNG frame paths extracted from the video."""
    tmp = tempfile.mkdtemp(prefix="cardreader_")
    pattern = os.path.join(tmp, "f_%05d.png")
    cmd = [ffmpeg_bin(), "-hide_banner", "-loglevel", "error",
           "-i", video, "-vf", f"fps={fps}", pattern]
    subprocess.run(cmd, check=True)
    frames = sorted(glob.glob(os.path.join(tmp, "f_*.png")))
    if not frames:
        raise SystemExit("No frames could be extracted from the video.")
    return frames, tmp


# ─────────────────────────────────────────────────────────────────────────────
# Image segmentation
# ─────────────────────────────────────────────────────────────────────────────
def _hsv(rgb):
    return np.asarray(Image.fromarray(rgb).convert("HSV")).astype(int)


def white_mask(rgb):
    """Bright, low-saturation pixels — the card / tablecloth highlights."""
    h = _hsv(rgb)
    V, S = h[:, :, 2], h[:, :, 1]
    return (V > 115) & (S < 95)


def ink_mask(rgb):
    """Red or dark ink that sits on (or next to) a white surface.

    Red is matched on hue only near 0/360 so warm skin tones are excluded.
    """
    h = _hsv(rgb)
    H, S, V = h[:, :, 0], h[:, :, 1], h[:, :, 2]
    red = ((H > 235) | (H < 6)) & (S > 150) & (V > 60)
    dark = (V < 95) & (S < 170)
    near_white = ndimage.binary_dilation(white_mask(rgb), iterations=6)
    return (red | dark) & near_white


def card_boxes(rgb, min_frac=0.004, max_boxes=4):
    """Candidate card regions = large white blobs."""
    wm = ndimage.binary_closing(white_mask(rgb), iterations=2)
    lbl, n = ndimage.label(wm)
    H, W = wm.shape
    boxes = []
    for i in range(1, n + 1):
        ys, xs = np.where(lbl == i)
        if len(xs) < min_frac * W * H:
            continue
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        bw, bh = x1 - x0 + 1, y1 - y0 + 1
        if not (0.40 <= bw / bh <= 2.60):
            continue
        boxes.append((len(xs), int(x0), int(y0), int(x1), int(y1)))
    boxes.sort(reverse=True)
    return boxes[:max_boxes]


def _comp_list(mask, min_area=60):
    """Compact connected components. Rejects thin lines, edges and speckle."""
    mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), bool), iterations=1)
    lbl, n = ndimage.label(mask)
    comps = []
    for i in range(1, n + 1):
        ys, xs = np.where(lbl == i)
        a = len(xs)
        if a < min_area:
            continue
        w = int(xs.max() - xs.min() + 1)
        h = int(ys.max() - ys.min() + 1)
        if w < 7 or h < 7:
            continue
        fill = a / (w * h)
        if fill < 0.15 or fill > 0.98:          # sparse speckle / solid block
            continue
        if w / h > 4.0 or h / w > 4.0:          # long thin line
            continue
        comps.append({'area': a, 'id': i,
                      'x0': int(xs.min()), 'x1': int(xs.max()),
                      'y0': int(ys.min()), 'y1': int(ys.max()),
                      'w': w, 'h': h})
    comps.sort(key=lambda c: c['area'], reverse=True)
    return comps, lbl


def corner_candidates(rgb):
    """Find corner-symbol groups (rank + suit) and describe each one.

    Returns a list of dicts: {area, color, mask (bool crop), bbox}.
    Groups are built around the largest compact ink glyph and absorb other
    compact glyphs nearby (the rank and the suit sit next to each other).
    """
    h = _hsv(rgb)
    H, S, V = h[:, :, 0], h[:, :, 1], h[:, :, 2]
    red = ((H > 235) | (H < 6)) & (S > 150) & (V > 60)
    dark = (V < 95) & (S < 175)
    near_white = ndimage.binary_dilation(white_mask(rgb), iterations=6)

    out = []
    for _, x0, y0, x1, y1 in card_boxes(rgb):
        for mask, color in ((red, 'red'), (dark, 'black')):
            m = (mask & near_white)[y0:y1 + 1, x0:x1 + 1]
            comps, lbl = _comp_list(m)
            if not comps:
                continue
            anchor = comps[0]
            acx = (anchor['x0'] + anchor['x1']) / 2
            acy = (anchor['y0'] + anchor['y1']) / 2
            reach = 1.8 * float(np.hypot(anchor['w'], anchor['h']))
            group = [anchor]
            for c in comps[1:]:
                ccx = (c['x0'] + c['x1']) / 2
                ccy = (c['y0'] + c['y1']) / 2
                if np.hypot(ccx - acx, ccy - acy) <= reach:
                    group.append(c)

            gx0 = min(c['x0'] for c in group); gx1 = max(c['x1'] for c in group)
            gy0 = min(c['y0'] for c in group); gy1 = max(c['y1'] for c in group)
            gm = np.zeros(m.shape, bool)
            for c in group:
                gm |= (lbl == c['id'])
            crop = gm[gy0:gy1 + 1, gx0:gx1 + 1]
            ink_area = int(crop.sum())
            if ink_area < 60:
                continue
            out.append({'area': ink_area, 'color': color, 'mask': crop,
                        'bbox': (x0 + gx0, y0 + gy0, x0 + gx1, y0 + gy1)})
    out.sort(key=lambda c: c['area'], reverse=True)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Descriptors / matching
# ─────────────────────────────────────────────────────────────────────────────
def normalise(mask, size=DESC):
    """Crop a binary mask to its ink, pad to a square, resize to size×size."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    m = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = m.shape
    s = max(h, w)
    sq = np.zeros((s, s), bool)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = m
    im = Image.fromarray((sq * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return np.asarray(im) > 100


def iou(a, b):
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def best_match(desc, color, templates, rotations=4):
    """Return (score, label) for the best template match over rotations."""
    best = (0.0, None)
    for tpl in templates:
        if color and tpl['color'] and color != tpl['color']:
            continue
        for r in range(rotations):
            s = iou(np.rot90(desc, r), tpl['mask'])
            if s > best[0]:
                best = (s, tpl['label'])
    return best


# ─────────────────────────────────────────────────────────────────────────────
# Enroll
# ─────────────────────────────────────────────────────────────────────────────
def cmd_enroll(video, labels_path, outdir, fps):
    with open(labels_path) as fh:
        labels = [ln.strip().upper() for ln in fh if ln.strip()]
    if not labels:
        raise SystemExit("labels file is empty")

    os.makedirs(outdir, exist_ok=True)
    frames, tmp = extract_frames(video, fps)
    print(f"extracted {len(frames)} frames from {video}")

    per = max(1, len(frames) // len(labels))
    saved = 0
    for idx, label in enumerate(labels):
        lo = idx * per
        hi = (idx + 1) * per if idx < len(labels) - 1 else len(frames)
        expected = 'red' if label[-1] in 'HD' else 'black'
        best = None  # (area, desc, color)
        for fidx in range(lo, hi):
            rgb = np.asarray(Image.open(frames[fidx]).convert("RGB"))
            cands = corner_candidates(rgb)
            cands = [c for c in cands if c['color'] == expected] or cands
            for cand in cands:
                desc = normalise(cand['mask'])
                if desc is None:
                    continue
                if best is None or cand['area'] > best[0]:
                    best = (cand['area'], desc, cand['color'])
        if best is None:
            print(f"  ! {label}: no corner found")
            continue
        Image.fromarray((best[1] * 255).astype(np.uint8)).save(
            os.path.join(outdir, f"{label}.png"))
        with open(os.path.join(outdir, f"{label}.json"), "w") as fh:
            json.dump({'label': label, 'color': best[2], 'mask': f"{label}.png"}, fh)
        saved += 1
        print(f"  + {label}: corner learned (area {best[0]})")

    print(f"saved {saved}/{len(labels)} templates to {outdir}/")
    shutil.rmtree(tmp, ignore_errors=True)


# ─────────────────────────────────────────────────────────────────────────────
# Read
# ─────────────────────────────────────────────────────────────────────────────
def load_templates(dirpath):
    templates = []
    for jf in sorted(glob.glob(os.path.join(dirpath, "*.json"))):
        meta = json.load(open(jf))
        img = os.path.join(dirpath, meta['mask'])
        if not os.path.exists(img):
            continue
        m = np.asarray(Image.open(img).convert("L")) > 128
        templates.append({'label': meta['label'], 'color': meta.get('color'), 'mask': m})
    if not templates:
        raise SystemExit(f"No templates found in {dirpath}/ (run `enroll` first).")
    return templates


def cmd_read(video, template_dir, fps, threshold, confirm, debug_dir):
    templates = load_templates(template_dir)
    print(f"loaded {len(templates)} templates")

    frames, tmp = extract_frames(video, fps)
    print(f"extracted {len(frames)} frames")

    votes = {}          # label -> number of frames it was matched in
    first = {}          # label -> first frame index confirmed
    order = []
    debug = []
    for fi, frame_path in enumerate(frames):
        rgb = np.asarray(Image.open(frame_path).convert("RGB"))
        for cand in corner_candidates(rgb):
            desc = normalise(cand['mask'])
            if desc is None:
                continue
            score, label = best_match(desc, cand['color'], templates)
            if label is None:
                continue
            debug.append((frame_path, cand['bbox'], label, score))
            if score < threshold:
                continue
            votes[label] = votes.get(label, 0) + 1
            if label not in order and votes[label] >= confirm:
                order.append(label)
                first[label] = fi

    if debug_dir:
        os.makedirs(debug_dir, exist_ok=True)
        for n, (fp, bbox, label, score) in enumerate(debug[:60]):
            im = Image.open(fp).convert("RGB")
            d = ImageDraw.Draw(im)
            d.rectangle(bbox, outline=(255, 215, 0), width=4)
            d.text((bbox[0], max(0, bbox[1] - 14)), f"{label} {score:.2f}", fill=(255, 215, 0))
            im.save(os.path.join(debug_dir, f"hit_{n:03d}.jpg"), quality=85)
        print(f"debug images -> {debug_dir}/")

    shutil.rmtree(tmp, ignore_errors=True)

    print("\nCounts per label:")
    for label in sorted(votes):
        print(f"  {label}: {votes[label]} frame(s)")

    print("\nCards in order of first appearance:")
    print("  " + (" ".join(order) if order else "(none recognised)"))
    return order


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser(description="Identify playing cards by corner symbols.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    en = sub.add_parser("enroll", help="learn a deck from a reference video")
    en.add_argument("video")
    en.add_argument("labels", help="text file, one card per line, in shown order")
    en.add_argument("-o", "--outdir", default="deck_templates")
    en.add_argument("--fps", type=float, default=FPS)

    rd = sub.add_parser("read", help="recognise cards in a game video")
    rd.add_argument("video")
    rd.add_argument("-t", "--templates", default="deck_templates")
    rd.add_argument("--fps", type=float, default=FPS)
    rd.add_argument("--threshold", type=float, default=0.55)
    rd.add_argument("--confirm", type=int, default=2,
                    help="frames a card must match before it counts")
    rd.add_argument("--debug", default=None, help="directory for annotated frames")

    args = ap.parse_args()
    if args.cmd == "enroll":
        cmd_enroll(args.video, args.labels, args.outdir, args.fps)
    else:
        cmd_read(args.video, args.templates, args.fps, args.threshold, args.confirm, args.debug)


if __name__ == "__main__":
    main()
