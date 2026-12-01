"""Compose full training images from synth.py and write the YOLO dataset."""
import glob
import os
import shutil
from multiprocessing import Pool

import cv2
import numpy as np

import synth as s
from synth import CH, CW, DATA, IDX, NAMES, S, U, rnd


def occlude(out, ip, tgt, L):
    """Deck edge (and cloth) covering the card just past its index."""
    ang = U(0, 6.283) if rnd.random() < .3 else U(1.0, 2.1)
    n = np.array([np.cos(ang), np.sin(ang)])
    yy, xx = np.mgrid[0:S, 0:S]
    along = (xx - tgt[0]) * -n[1] + (yy - tgt[1]) * n[0]
    d = (xx - tgt[0]) * n[0] + (yy - tgt[1]) * n[1] - (((ip - tgt) @ n).max() + L * U(-.06, .5))
    d = d + np.sin(along / S * U(1, 4) + U(0, 6)) * L * .04
    thick = L * U(.3, 1.5)
    stack = (d > 0) & (d < thick)
    stripes = (np.sin(d * U(.6, 2.5)) * 12 + U(150, 235))[..., None] * np.array([U(.92, 1), U(.95, 1), 1])
    out[stack] = stripes[stack]
    if rnd.random() < .6:
        out[d >= thick] = np.array([U(40, 230)] * 3) + s.nr.uniform(-12, 12, 3)


def thumb(out, tgt, L):
    a, rx, ry = U(0, 6.283), L * U(.35, .75), L * U(.25, .5)
    pos = tgt + np.array([np.cos(a), np.sin(a)]) * (L * .65 + rx * 1.5 * U(.95, 1.2))
    m = np.zeros((S, S), np.float32)
    cv2.ellipse(m, tuple(int(v) for v in pos), (int(rx * 1.5), int(ry)), np.rad2deg(a), 0, 360, 1, -1)
    m = cv2.GaussianBlur(m, (0, 0), 1.2)[..., None]
    skin = np.array([U(70, 140), U(95, 165), U(150, 225)]) * \
        cv2.resize(s.nr.uniform(.6, 1.1, (3, 3)).astype(np.float32), (S, S))[..., None]
    return out * (1 - m) + skin * m


def camera(out, L):
    """Exposure, white balance, blur, resolution loss, noise, JPEG."""
    if rnd.random() < .3:
        out = 255 * np.clip(out / 255, 0, 1) ** U(.5, .9) * U(1, 1.4)
    else:
        out = 255 * np.clip(out / 255, 0, 1) ** U(.9, 2.6) * U(.5, 1.1)
    out = np.clip(out * np.array([U(.85, 1.15), U(.95, 1.05), U(.85, 1.15)]), 0, 255)
    q = rnd.random()
    if q < .35:
        out = cv2.GaussianBlur(out, (0, 0), U(.4, max(.6, L / 45)))
    elif q < .6:
        n = max(3, int(L / U(7, 18)))
        K = np.zeros((n, n), np.float32)
        K[n // 2] = 1
        K = cv2.warpAffine(K, cv2.getRotationMatrix2D((n / 2 - .5, n / 2 - .5), U(0, 180), 1), (n, n))
        out = cv2.filter2D(out, -1, K / max(K.sum(), 1e-3))
    if rnd.random() < .25:
        z = U(.45, .8)
        small = cv2.resize(out.astype(np.float32), None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (S, S))
    out = np.clip(out + s.nr.normal(0, U(0, 7), out.shape), 0, 255).astype(np.uint8)
    return cv2.imdecode(cv2.imencode('.jpg', out, [1, rnd.randint(40, 95)])[1], 1)


def sample(name):
    im, b = s.texture(name)
    im = im * cv2.resize(s.nr.uniform(.72, 1.05, (3, 3)).astype(np.float32), (CW, CH))[..., None]
    two = rnd.random() < .35           # show and label the opposite index too
    if not two:                        # otherwise erase it: never leave an unlabelled index
        x0, y0, x1, y1 = [int(v) for v in (CW - b[2] - 5, CH - b[3] - 5, CW - b[0] + 6, CH - b[1] + 6)]
        im[y0:min(CH, y1), x0:min(CW, x1)] = im[max(0, y0 - 4):max(1, y0 - 1), x0:x1].mean((0, 1))
    P, depth, k = s.bend()
    e = np.linspace(0, 1, 6)
    pts = np.array([[b[0] + (b[2] - b[0]) * i, b[1] + (b[3] - b[1]) * j] for i in e for j in e])
    ip = s.project(P, pts)
    span, c = ip.max(0) - ip.min(0), (ip.max(0) + ip.min(0)) / 2
    L = U(38, 200) if rnd.random() < .85 else U(26, 40)
    z, tgt = L / span.max(), np.array([U(.08, .92) * S, U(.08, .92) * S])
    ip = (ip - c) * z + tgt
    if span.min() * z < 14 or ip.min() < -3 or ip.max() > S + 3:
        return None
    card, cov, bad = s.draw(im, ((P - c) * z + tgt).astype(np.float32), depth)
    if bad > 8:
        return None
    out = s.background()
    if rnd.random() < .6:
        out = out * (1 - .4 * cv2.GaussianBlur(cov, (0, 0), 12)[..., None])
    a = cv2.GaussianBlur(cov, (3, 3), 0)[..., None]
    out = out * (1 - a) + card * a
    boxes = [(*ip.min(0), *ip.max(0))]
    if two:
        q = (s.project(P, np.array([[CW, CH]]) - pts) - c) * z + tgt
        (x0, y0), (x1, y1) = q.min(0), q.max(0)
        if x1 > 0 and y1 > 0 and x0 < S and y0 < S:
            if min(x0, y0) < -3 or max(x1, y1) > S + 3 or min(x1 - x0, y1 - y0) < 12 or abs(k) * CH > .8:
                return None
            boxes.append((x0, y0, x1, y1))
    elif rnd.random() < .75:
        occlude(out, ip, tgt, L)
    if rnd.random() < .45:
        out = thumb(out, tgt, L)
    labels = []
    for box in boxes:
        x0, y0, x1, y1 = np.clip(box, 0, S) / S
        labels.append([IDX[name], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
    return camera(out, L), labels


def worker(args):
    out, w, n = args
    s.init(1000 + w)
    i = 0
    while i < n:
        try:
            q = sample(NAMES[(i + w * 7) % 52])
        except cv2.error:              # degenerate homography: draw again
            continue
        if q is None:
            continue
        cv2.imwrite(f'{out}/images/train/s{w}_{i}.jpg', q[0], [1, 92])
        with open(f'{out}/labels/train/s{w}_{i}.txt', 'w') as fh:
            fh.write('\n'.join(' '.join([str(l[0])] + [f'{v:.6f}' for v in l[1:]]) for l in q[1]))
        i += 1


def build(out, n, workers):
    shutil.rmtree(out, ignore_errors=True)
    for a in ('images', 'labels'):
        for b in ('train', 'val'):
            os.makedirs(f'{out}/{a}/{b}')
    for split, pattern in (('train', 'real/*.jpg'), ('val', 'test/1_*.jpg')):
        for f in glob.glob(os.path.join(DATA, pattern)):
            stem = os.path.splitext(os.path.basename(f))[0]
            shutil.copy(f, f'{out}/images/{split}/{stem}.jpg')
            if os.path.exists(f[:-4] + '.txt'):
                shutil.copy(f[:-4] + '.txt', f'{out}/labels/{split}/{stem}.txt')
    per = [n // workers + (w < n % workers) for w in range(workers)]
    with Pool(workers) as pool:
        pool.map(worker, [(out, w, per[w]) for w in range(workers)])
    with open(f'{out}/data.yaml', 'w') as fh:
        fh.write(f'path: {out}\ntrain: images/train\nval: images/val\nnames:\n')
        fh.writelines(f'  {i}: {x}\n' for i, x in enumerate(NAMES))
