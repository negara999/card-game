"""Read every frame of a deal video and produce one best photo per card.

The app already samples video densely (localdetect.js eachFrame). This tool does
the same offline, then groups the per-frame reads into card events (decodeRiffle)
and saves the most confident frame for each card, so you can eyeball whether every
card was read.

    python3 ml/cvat/extract_cards.py videos/14.mp4 --out /tmp/cards14
    python3 ml/cvat/extract_cards.py videos/1.mp4 --truth   # compare to truth

Writes to --out:
    cards.json      ordered cards + confidence + frame time + support
    montage.jpg     one best crop per card, labelled
    NN_CARD.jpg     the individual best crops

Prints the order, any card that looks under-supported, and (with --truth) which
cards in ml/riffle/data/video_truth.json were missed.
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "riffle"))

from model_handler import CardDetector, TILE, TARGET   # noqa: E402
from reader import decode                              # noqa: E402

TRUTH = os.path.join(HERE, "..", "riffle", "data", "video_truth.json")


def mosaic_hits(det, bgr, read_width=960):
    """Same two-spot mosaic read as localdetect.js, but also returns the box of
    the best reading for each card (so we can crop it). -> {card: {score, best, points}}"""
    im, z = det._shrink(bgr, read_width)
    cands = sorted(det._raw(im, 0.02), key=lambda d: -d["score"])
    iw = im.shape[1]
    spots = []
    for d in cands:
        x0, y0, x1, y1 = d["points"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if len(spots) < 2 and all(abs(cx - p["x"]) > iw / 24 or abs(cy - p["y"]) > iw / 24
                                  for p in spots):
            spots.append({"x": cx, "y": cy, "size": max(x1 - x0, y1 - y0)})
    if not spots:
        return {}

    mosaic = np.full((2 * TILE, 2 * TILE, 3), 114, np.uint8)
    meta = []
    for k, s in enumerate(spots):
        side = max(8, int(TILE * s["size"] / TARGET))
        pad = cv2.copyMakeBorder(im, side, side, side, side, cv2.BORDER_CONSTANT,
                                 value=(114, 114, 114))
        cx0, cy0 = int(s["x"]) + side // 2, int(s["y"]) + side // 2
        mosaic[:TILE, k * TILE:(k + 1) * TILE] = cv2.resize(
            pad[cy0:cy0 + side, cx0:cx0 + side], (TILE, TILE))
        meta.append({"cx0": cx0, "cy0": cy0, "side": side})

    best = {}
    for d in det._raw(mosaic, 0.02):
        x0, y0, x1, y1 = d["points"]
        tile = 0 if (x0 + x1) / 2 < TILE else 1
        if tile < len(spots) and d["score"] > best.get(tile, {"score": -1})["score"]:
            best[tile] = d

    H, W = bgr.shape[:2]
    hits = {}
    for tile, d in best.items():
        m = meta[tile]
        s = m["side"] / TILE
        x0, y0, x1, y1 = d["points"]
        lx0, lx1 = x0 - tile * TILE, x1 - tile * TILE
        pts = [int(round((m["cx0"] + lx0 * s - m["side"]) / z)),
               int(round((m["cy0"] + y0 * s - m["side"]) / z)),
               int(round((m["cx0"] + lx1 * s - m["side"]) / z)),
               int(round((m["cy0"] + y1 * s - m["side"]) / z))]
        pts[0], pts[1] = max(0, min(pts[0], W)), max(0, min(pts[1], H))
        pts[2], pts[3] = max(0, min(pts[2], W)), max(0, min(pts[3], H))
        if pts[2] <= pts[0] or pts[3] <= pts[1]:
            continue
        e = hits.setdefault(d["label"], {"score": 0.0, "best": 0.0, "points": pts})
        e["score"] += d["score"]                    # a card seen at both spots counts twice
        if d["score"] > e["best"]:
            e["best"], e["points"] = d["score"], pts
    return hits


def crop(frame, pts, pad=0.55):
    x0, y0, x1, y1 = pts
    px, py = int((x1 - x0) * pad), int((y1 - y0) * pad)
    X0, Y0 = max(0, x0 - px), max(0, y0 - py)
    X1, Y1 = min(frame.shape[1], x1 + px), min(frame.shape[0], y1 + py)
    return frame[Y0:Y1, X0:X1].copy()


def montage(cards, crops, path, cell=190, cols=8):
    n = len(cards)
    rows = max(1, math.ceil(n / cols))
    sheet = np.full((rows * cell, cols * cell, 3), 245, np.uint8)
    for i, card in enumerate(cards):
        r, c = divmod(i, cols)
        x, y = c * cell, r * cell
        img = crops.get(card)
        if img is not None and img.size:
            h, w = img.shape[:2]
            k = min((cell - 26) / h, (cell - 8) / w)
            img = cv2.resize(img, (max(1, int(w * k)), max(1, int(h * k))))
            ih, iw = img.shape[:2]
            sheet[y + 22:y + 22 + ih, x + (cell - iw) // 2:x + (cell - iw) // 2 + iw] = img
        cv2.putText(sheet, card, (x + 6, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(path, sheet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default=os.path.join(HERE, "..", "..", "models", "cards_riffle.onnx"))
    ap.add_argument("--stride", type=int, default=1, help="read every Nth frame (default 1)")
    ap.add_argument("--truth", action="store_true", help="compare with video_truth.json")
    ap.add_argument("--candidate", type=float, default=0.12,
                    help="report cards detected below the decode floor as possible misses")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    det = CardDetector(args.model)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit("cannot open " + args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, best = [], {}          # best[card] = {score, points, t, idx, crop}
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % args.stride == 0:
            hits = mosaic_hits(det, frame)
            frames.append({c: h["score"] for c, h in hits.items()})
            for card, h in hits.items():
                if h["best"] > best.get(card, {}).get("score", 0):
                    best[card] = {"score": h["best"], "points": h["points"],
                                  "t": idx / fps, "idx": idx, "crop": crop(frame, h["points"])}
            if idx % 120 == 0 and total:
                print(f"  {idx}/{total} frames ({100 * idx / total:.0f}%)", flush=True)
        idx += 1
    cap.release()

    order = decode(frames)
    print(f"\n{os.path.basename(args.video)}: {idx} frames, {len(order)} cards read")
    print("order:", " ".join(order))

    for i, card in enumerate(order, 1):
        b = best.get(card)
        if b is not None:
            cv2.imwrite(os.path.join(args.out, f"{i:02d}_{card}.jpg"), b["crop"])
    montage(order, {c: best[c]["crop"] for c in best}, os.path.join(args.out, "montage.jpg"))

    result = {
        "video": os.path.abspath(args.video),
        "frames": idx,
        "order": order,
        "cards": [{"card": c, "confidence": round(best[c]["score"], 3),
                   "time": round(best[c]["t"], 3), "frame": best[c]["idx"]}
                  for c in order if c in best],
        "candidates": {c: round(b["score"], 3) for c, b in best.items()
                       if c not in order and b["score"] >= args.candidate},
    }
    if args.truth:
        truth = json.load(open(TRUTH)).get(os.path.basename(args.video))
        if truth:
            result["truth"] = truth
            result["missed"] = [c for c in truth if c not in order]
            result["extra"] = [c for c in order if c not in truth]
    with open(os.path.join(args.out, "cards.json"), "w") as f:
        json.dump(result, f, indent=2)

    if result["candidates"]:
        print("possible weak reads (not counted):",
              ", ".join(f"{c}={s}" for c, s in sorted(result["candidates"].items())))
    if args.truth and "missed" in result:
        print("missed:", result["missed"] or "none", " extra:", result["extra"] or "none")
    print("wrote", os.path.join(args.out, "cards.json"), "and montage.jpg")


if __name__ == "__main__":
    main()