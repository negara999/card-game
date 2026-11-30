"""Synthetic riffle frames: real flat cards (data/cards) bent in 3D, partly hidden
by a stack / cloth / thumb, under random light, blur and background.

sample(name) -> (640x640 BGR image, [[class, cx, cy, w, h], ...]) or None."""
import glob
import os
import random
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
NAMES = [r + s for r in 'A 2 3 4 5 6 7 8 9 10 J Q K'.split() for s in 'SHCD']
IDX = {n: i for i, n in enumerate(NAMES)}
S, CW, CH = 640, 200, 300            # output size, card texture size

rnd, nr = random.Random(), np.random.default_rng()
CARDS, FONTS, EMPTY, TOWEL = {}, [], [], []
render_index = None


def U(a, b):
    return rnd.uniform(a, b)


def index_box(card):
    """Box of the top-left rank+suit ink on a flat 400x600 card."""
    r = card[4:215, 4:103].astype(np.float32)
    ink = (r.min(2) < .5 * np.percentile(r.max(2), 70)).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(ink, 8)
    k = [i for i in range(1, n) if st[i, 4] > 250 and st[i, 0] < 60 and st[i, 1] < 160
         and st[i, 2] < 92 and st[i, 3] < 140]
    return (min(st[i, 0] for i in k) + 4, min(st[i, 1] for i in k) + 4,
            max(st[i, 0] + st[i, 2] for i in k) + 4, max(st[i, 1] + st[i, 3] for i in k) + 4)


def init(seed):
    global nr, render_index
    rnd.seed(seed)
    nr = np.random.default_rng(seed)
    sys.path.insert(0, os.path.dirname(HERE))
    import cardsynth
    import matplotlib
    render_index = cardsynth._render_index
    # matplotlib bundles DejaVu, so every OS has at least these two suit-capable fonts
    mpl = os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf')
    FONTS[:] = cardsynth.usable_fonts() + [os.path.join(mpl, f) for f in ('DejaVuSans.ttf', 'DejaVuSans-Bold.ttf')]
    EMPTY[:] = sorted(glob.glob(os.path.join(DATA, 'real', '*_none.jpg')))
    TOWEL[:] = sorted(glob.glob(os.path.join(DATA, 'towel', '*.jpg')))
    for n in NAMES:
        im = cv2.imread(os.path.join(DATA, 'cards', n + '.jpg'))
        CARDS[n] = (cv2.resize(im, (CW, CH), interpolation=cv2.INTER_AREA), [v / 2 for v in index_box(im)])


def background():
    r = rnd.random()
    if r < .2:
        im = cv2.imread(rnd.choice(TOWEL))
        z = rnd.randint(350, 720)
        x, y = rnd.randint(0, im.shape[1] - z), rnd.randint(0, im.shape[0] - z)
        return cv2.resize(im[y:y + z, x:x + z], (S, S)).astype(np.float32)
    if r < .35:                        # smooth wall/table with a horizon
        im = np.zeros((S, S, 3), np.float32)
        h = rnd.randint(100, 500)
        for part in (im[:h], im[h:]):
            part[:] = np.array([U(20, 240)] * 3) + nr.uniform(-25, 25, 3)
        im *= cv2.resize(nr.uniform(.6, 1.1, (3, 3)).astype(np.float32), (S, S))[..., None]
        return np.clip(cv2.GaussianBlur(im, (0, 0), U(1, 6)), 0, 255)
    if r < .84:
        im = cv2.imread(rnd.choice(EMPTY))
        z = rnd.randint(im.shape[0] * 2 // 5, im.shape[0])
        x, y = rnd.randint(0, im.shape[1] - z), rnd.randint(0, im.shape[0] - z)
        return cv2.resize(im[y:y + z, x:x + z], (S, S)).astype(np.float32)
    b = nr.uniform(20, 220, (rnd.randint(2, 9), rnd.randint(2, 9), 3)).astype(np.float32)
    grain = cv2.resize(nr.normal(0, 12, (80, 80, 3)).astype(np.float32), (S, S))
    return np.clip(cv2.resize(b, (S, S), interpolation=cv2.INTER_CUBIC) + grain, 0, 255)


def texture(name):
    im, box = CARDS[name]
    im, q = im.astype(np.float32), rnd.random()
    if q < .3:                         # another deck: white card, font index
        f = render_index(name[:-1], name[-1], rnd.choice(FONTS))[:, :, ::-1].astype(np.float32) / 245
        ys, xs = np.where(f.min(2) < .7)
        f = np.clip(f[ys.min():ys.max() + 1, xs.min():xs.max() + 1], 0, 1)
        h = rnd.randint(55, 95)
        w = min(60, max(8, int(f.shape[1] * h / f.shape[0])))
        f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA)
        out, x, y = np.full_like(im, U(225, 255)), rnd.randint(5, 12), rnd.randint(5, 14)
        out[y:y + h, x:x + w] *= f
        if rnd.random() < .7:
            out[20:280, 66:164] *= np.clip(im[20:280, 52:150] / np.array([150, 215, 228]), 0, 1)
        out[CH - y - h:CH - y, CW - x - w:CW - x] *= f[::-1, ::-1]
        return out, (x, y, x + w, y + h)
    if q < .5:                         # neutral white balance instead of cream
        im = np.clip(im / np.array([.88, .96, 1.]), 0, 255)
    return im, box


def rot(a, axis):
    c, s = np.cos(a), np.sin(a)
    R = np.eye(3)
    j, k = [(1, 2), (0, 2), (0, 1)][axis]
    R[j, j] = R[k, k] = c
    R[j, k], R[k, j] = -s, s
    return R


def bend():
    """Project an 11x15 card grid bent on a cylinder: (2D points, depth, curvature)."""
    gx, gy = np.meshgrid(np.linspace(0, CW, 11), np.linspace(0, CH, 15))
    p = np.stack([gx - CW / 2, gy - CH / 2], -1)
    th = U(-.9, .9) + (0 if rnd.random() < .75 else np.pi / 2)
    ax = np.array([np.cos(th), np.sin(th)])
    t, u = p @ np.array([-ax[1], ax[0]]), p @ ax
    k = (U(0, 1.9) / CH * rnd.choice([1, -1]) if rnd.random() < .8 else 0) or 1e-6
    X = np.stack([u, np.sin(t * k) / k, (1 - np.cos(t * k)) / k], -1)
    roll = U(0, 6.283) if rnd.random() < .35 else U(-.4, 2.0)
    M = rot(roll, 2) @ rot(U(-1.05, 1.05), 0) @ rot(U(-.8, .8), 1)
    base = np.array([[ax[0], -ax[1], 0], [ax[1], ax[0], 0], [0, 0, 1]])
    Y, d = (X @ base.T) @ M.T, U(500, 1600)
    return Y[..., :2] * (d / (d + Y[..., 2:3])), Y[..., 2], k


def project(P, pts):
    fx, fy = (pts[:, 0] / CW * 10).astype(np.float32)[None], (pts[:, 1] / CH * 14).astype(np.float32)[None]
    return np.stack([cv2.remap(P[..., i].astype(np.float32), fx, fy, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)[0] for i in (0, 1)], -1)


def draw(im, Q, depth):
    """Render the textured mesh. Returns (image, coverage, hidden top-half cells)."""
    out, cov, bad = np.zeros((S, S, 3), np.float32), np.zeros((S, S), np.float32), 0
    for j, i in sorted(((j, i) for j in range(14) for i in range(10)), key=lambda c: -depth[c]):
        dst = np.float32([Q[j, i], Q[j, i + 1], Q[j + 1, i + 1], Q[j + 1, i]])
        x0, y0 = np.maximum(np.floor(dst.min(0)).astype(int) - 1, 0)
        x1, y1 = np.minimum(np.ceil(dst.max(0)).astype(int) + 2, S)
        if x1 - x0 < 1 or y1 - y0 < 1 or cv2.contourArea(dst) < .5:
            continue
        e1, e2 = dst[1] - dst[0], dst[3] - dst[0]
        back = e1[0] * e2[1] - e1[1] * e2[0] <= .5
        bad += back and j < 7
        sx, sy = i * CW / 10, j * CH / 14
        ox, oy = max(0, int(sx) - 1), max(0, int(sy) - 1)
        src = np.float32([[sx, sy], [sx + CW / 10, sy], [sx + CW / 10, sy + CH / 14], [sx, sy + CH / 14]])
        size = (int(x1 - x0), int(y1 - y0))
        if back:
            cell = np.full((size[1], size[0], 3), 150, np.float32)
        else:
            H = cv2.getPerspectiveTransform(src - np.float32([ox, oy]), dst - np.float32([x0, y0]))
            pat = im[oy:int(sy + CH / 14) + 2, ox:int(sx + CW / 10) + 2]
            cell = cv2.warpPerspective(pat, H, size, borderMode=cv2.BORDER_REPLICATE)
        m = np.zeros(size[::-1], np.uint8)
        cv2.fillConvexPoly(m, np.int32(np.round(dst - [x0, y0])), 1)
        out[y0:y1, x0:x1][m > 0] = cell[m > 0]
        cov[y0:y1, x0:x1][m > 0] = 1
    return out, cov, bad
