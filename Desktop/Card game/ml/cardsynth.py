"""
cardsynth.py — synthetic card-corner dataset for rank + suit recognition.

The model learns the *standard symbols* (A,2..10,J,Q,K + spades/hearts/clubs/
diamonds), so it works across different card decks. Each training sample is a
64x64 crop of a card corner containing the rank glyph and suit symbol, with
heavy augmentation to mimic real phone video (rotation, motion blur, lighting,
perspective, compression, colour cast, partial occlusion).
"""

import os
import glob
import random
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

RANKS = ["A", "2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K"]
SUITS = ["S", "H", "C", "D"]                 # spade, heart, club, diamond
SUIT_CHARS = {"S": "\u2660", "H": "\u2665", "C": "\u2663", "D": "\u2666"}
RED = {"H", "D"}

# Fonts that render both digits/letters and the four suit glyphs distinctly.
FONT_CANDIDATES = [
    # macOS
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Italic.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/System/Library/Fonts/Supplemental/Courier New Bold.ttf",
    "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
    "/System/Library/Fonts/Supplemental/AppleMyungjo.ttf",
    "/System/Library/Fonts/Apple Symbols.ttf",
    # Windows
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/ariali.ttf",
    "C:/Windows/Fonts/ariblk.ttf",
    "C:/Windows/Fonts/times.ttf",
    "C:/Windows/Fonts/timesbd.ttf",
    "C:/Windows/Fonts/timesi.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "C:/Windows/Fonts/courbd.ttf",
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/georgia.ttf",
    "C:/Windows/Fonts/georgiab.ttf",
    "C:/Windows/Fonts/calibri.ttf",
    "C:/Windows/Fonts/calibrib.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/constan.ttf",
    "C:/Windows/Fonts/constanb.ttf",
    "C:/Windows/Fonts/cambria.ttc",
    "C:/Windows/Fonts/cambriab.ttf",
    "C:/Windows/Fonts/bookos.ttf",
    "C:/Windows/Fonts/bookosb.ttf",
    "C:/Windows/Fonts/pala.ttf",
    "C:/Windows/Fonts/palab.ttf",
    "C:/Windows/Fonts/trebuc.ttf",
    "C:/Windows/Fonts/trebucbd.ttf",
    "C:/Windows/Fonts/DejaVuSans.ttf",
    "C:/Windows/Fonts/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/DejaVuSerif.ttf",
    "C:/Windows/Fonts/DejaVuSerif-Bold.ttf",
    "C:/Windows/Fonts/seguisym.ttf",
    # Linux
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
]


def usable_fonts():
    out = []
    for p in FONT_CANDIDATES:
        if not os.path.exists(p):
            continue
        try:
            f = ImageFont.truetype(p, 60)
            im = Image.new("L", (120, 120), 0)
            ImageDraw.Draw(im).text((10, 5), "\u2660", fill=255, font=f)
            if (np.asarray(im) > 40).sum() > 40:
                out.append(p)
        except Exception:
            pass
    return out


def _render_index(rank, suit, font_path, size=72):
    """Render rank + suit stacked, on a card-white background, tightly framed."""
    try:
        f_rank = ImageFont.truetype(font_path, size)
        f_suit = ImageFont.truetype(font_path, int(size * 0.92))
    except Exception:
        return None

    color = (200, 20, 40) if suit in RED else (20, 20, 20)
    canvas = Image.new("RGB", (260, 300), (250, 250, 245))
    d = ImageDraw.Draw(canvas)

    # rank above the suit, near the top-left of the card corner
    d.text((24, 16), rank if rank != "10" else "10", font=f_rank, fill=color)
    rb = d.textbbox((24, 16), rank, font=f_rank)
    gap = 6
    d.text((26, rb[3] + gap), SUIT_CHARS[suit], font=f_suit, fill=color)

    a = np.asarray(canvas)
    # bounding box of non-background ink
    bg = np.array([250, 250, 245])
    diff = np.abs(a.astype(int) - bg).sum(2) > 30
    ys, xs = np.where(diff)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    pad = int(0.18 * max(x1 - x0, y1 - y0)) + 6
    x0 = max(0, x0 - pad); y0 = max(0, y0 - pad)
    x1 = min(a.shape[1], x1 + pad); y1 = min(a.shape[0], y1 + pad)
    crop = a[y0:y1, x0:x1]
    return crop


def build_bases(fonts=None):
    fonts = fonts or usable_fonts()
    bases = []
    for font in fonts:
        for ri, rank in enumerate(RANKS):
            for si, suit in enumerate(SUITS):
                img = _render_index(rank, suit, font)
                if img is not None:
                    bases.append({"img": img, "rank": ri, "suit": si})
    return bases


def _card_bg(rng):
    base = rng.uniform(232, 255)
    tint = np.array([rng.uniform(-6, 6) for _ in range(3)])
    col = np.clip(np.array([base, base, base]) + tint, 0, 255)
    return col.astype(np.uint8)


def augment(base, rng, out=64):
    img = base["img"]
    h, w = img.shape[:2]

    # put the index on a larger card-coloured canvas so warps never show black
    pad = int(max(h, w) * rng.uniform(0.35, 0.9))
    bg = _card_bg(rng)
    canvas = np.zeros((h + 2 * pad, w + 2 * pad, 3), np.uint8)
    canvas[:] = bg
    ox = pad + rng.randint(-pad // 2, pad // 2)
    oy = pad + rng.randint(-pad // 2, pad // 2)
    ox = max(0, min(canvas.shape[1] - w, ox))
    oy = max(0, min(canvas.shape[0] - h, oy))
    canvas[oy:oy + h, ox:ox + w] = img

    # colour cast (warm/cool lighting)
    cast = np.array([rng.uniform(0.9, 1.1) for _ in range(3)])
    canvas = np.clip(canvas.astype(np.float32) * cast, 0, 255).astype(np.uint8)

    # rotation: often sideways (90/180/270) because cards are flexed
    r = rng.random()
    if r < 0.30:
        angle = rng.choice([90, 180, 270])
    elif r < 0.75:
        angle = rng.uniform(-25, 25)
    else:
        angle = 0.0
    scale = rng.uniform(0.75, 1.35)
    H, W = canvas.shape[:2]
    M = cv2.getRotationMatrix2D((W / 2, H / 2), angle, scale)
    M[0, 2] += rng.uniform(-0.12, 0.12) * W
    M[1, 2] += rng.uniform(-0.12, 0.12) * H
    canvas = cv2.warpAffine(canvas, M, (W, H), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE)

    # mild perspective
    if rng.random() < 0.5:
        d = rng.uniform(0.04, 0.14) * min(H, W)
        src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
        dst = np.float32([
            [rng.uniform(0, d), rng.uniform(0, d)],
            [W - rng.uniform(0, d), rng.uniform(0, d)],
            [W - rng.uniform(0, d), H - rng.uniform(0, d)],
            [rng.uniform(0, d), H - rng.uniform(0, d)],
        ])
        P = cv2.getPerspectiveTransform(src, dst)
        canvas = cv2.warpPerspective(canvas, P, (W, H), borderMode=cv2.BORDER_REPLICATE)

    # partial occlusion (finger / card edge)
    if rng.random() < 0.25:
        ow = rng.randint(W // 6, W // 2)
        oh = rng.randint(H // 6, H // 2)
        ox2 = rng.choice([0, W - ow])
        oy2 = rng.randint(0, H - oh)
        canvas[oy2:oy2 + oh, ox2:ox2 + ow] = _card_bg(rng)

    # brightness / contrast / gamma
    alpha = rng.uniform(0.75, 1.35)
    beta = rng.uniform(-35, 35)
    canvas = np.clip(canvas.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        gamma = rng.uniform(0.7, 1.4)
        lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)]).astype(np.uint8)
        canvas = cv2.LUT(canvas, lut)

    # blur: gaussian or directional motion
    if rng.random() < 0.6:
        if rng.random() < 0.5:
            k = rng.choice([3, 5])
            canvas = cv2.GaussianBlur(canvas, (k, k), 0)
        else:
            k = rng.choice([5, 7, 9])
            kernel = np.zeros((k, k), np.float32)
            kernel[k // 2, :] = 1.0 / k
            ang = rng.uniform(0, 180)
            Mk = cv2.getRotationMatrix2D((k / 2, k / 2), ang, 1)
            kernel = cv2.warpAffine(kernel, Mk, (k, k))
            kernel /= kernel.sum()
            canvas = cv2.filter2D(canvas, -1, kernel)

    # noise
    if rng.random() < 0.5:
        nrng = np.random.default_rng(rng.randrange(1 << 30))
        noise = nrng.normal(0, rng.uniform(3, 14), canvas.shape)
        canvas = np.clip(canvas.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    out_img = cv2.resize(canvas, (out, out), interpolation=cv2.INTER_AREA)

    # JPEG artefacts
    if rng.random() < 0.4:
        q = rng.randint(35, 90)
        ok, enc = cv2.imencode(".jpg", out_img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            out_img = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return out_img


# ── torch Dataset (module-level so DataLoader workers can pickle it) ──────
import torch
from torch.utils.data import Dataset


class CardCornerDataset(Dataset):
    def __init__(self, length, bases, seed=0):
        self.length = length
        self.bases = bases
        self.seed = seed

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        rng = random.Random(self.seed + idx * 1000003)
        base = self.bases[rng.randrange(len(self.bases))]
        img = augment(base, rng)
        img = img.astype(np.float32) / 255.0     # RGB
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return x, base["rank"], base["suit"]


if __name__ == "__main__":
    import sys
    fonts = usable_fonts()
    print("fonts:", len(fonts))
    bases = build_bases(fonts)
    print("bases:", len(bases))
    # preview grid
    from PIL import Image as PImage
    rng = random.Random(1)
    cols, rows = 10, 6
    sheet = np.zeros((rows * 64, cols * 64, 3), np.uint8)
    for i in range(cols * rows):
        b = bases[rng.randrange(len(bases))]
        im = augment(b, rng)
        r, c = divmod(i, cols)
        sheet[r * 64:(r + 1) * 64, c * 64:(c + 1) * 64] = im
    PImage.fromarray(sheet).save("/tmp/cardsynth_preview.png")
    print("wrote /tmp/cardsynth_preview.png")
