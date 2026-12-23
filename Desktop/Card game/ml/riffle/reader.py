"""Read riffle frames with the trained detector.

    read_scores(model, frame) -> {card: confidence} for one BGR frame
    decode([those, in time order]) -> the cards shown, in order, each at most once

The browser runs the same logic: mosaicRead / decodeRiffle in localdetect.js.
Self-check: python reader.py"""
import itertools

import numpy as np

TARGET = 140   # index size (px, long side) the detector reads best; smaller or larger both hurt
TILE = 320     # each spot is cropped tight to a TILE square: two fit in one 640 model input
SOLID = 3      # a card that tops this many frames is in view, not a blur
SURE = .5      # a frame read at least this confident is never taken for a blur of its neighbours
EVENT_PEAK = .3  # an event read below this in every frame is background (the model's 3S guess), not a card
READ_WIDTH = 960   # frames are read at most this wide, the size the model was trained on


def read_scores(model, im):
    """Find the two likeliest index spots in the full frame, then read both again in one
    pass, each cropped tight and resized so the index is TARGET px."""
    import cv2

    def detect(img):
        b = model.predict(img, conf=.02, imgsz=640, device='cpu', verbose=False)[0].boxes
        return sorted(zip(b.conf.tolist(), [model.names[int(k)] for k in b.cls], b.xywh.tolist()), reverse=True)
    if im.shape[1] > READ_WIDTH:
        im = cv2.resize(im, (READ_WIDTH, round(im.shape[0] * READ_WIDTH / im.shape[1])))
    W, spots = im.shape[1], []
    for _, _, (x, y, w, h) in detect(im):
        if len(spots) < 2 and all(abs(x - p) > W / 24 or abs(y - q) > W / 24 for p, q, _ in spots):
            spots.append((x, y, max(w, h)))
    if not spots:
        return {}
    mosaic = np.full((640, 640, 3), 114, np.uint8)
    for k, (x, y, size) in enumerate(spots):
        side = max(8, int(TILE * size / TARGET))
        pad = cv2.copyMakeBorder(im, side, side, side, side, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        x0, y0 = int(x) + side // 2, int(y) + side // 2
        mosaic[:TILE, k * TILE:(k + 1) * TILE] = cv2.resize(pad[y0:y0 + side, x0:x0 + side], (TILE, TILE))
    best = {}
    for conf, name, (x, _, _, _) in detect(mosaic):
        key = (int(x // TILE), name)
        best[key] = max(best.get(key, 0), conf)
    scores = {}
    for (_, name), conf in best.items():   # a card seen at both spots counts twice
        scores[name] = scores.get(name, 0) + conf
    return scores


def assign(M):
    """One-to-one rows -> columns with the highest total score (Hungarian). Column per row, -1 if none."""
    n, m = M.shape
    if n > m:
        M = np.hstack([M, np.zeros((n, n - m))])
    cost, w, inf = M.max() - M, M.shape[1], float('inf')
    u, v, p, way = [0.] * (n + 1), [0.] * (w + 1), [0] * (w + 1), [0] * (w + 1)
    for i in range(1, n + 1):
        p[0], j0, minv, used = i, 0, [inf] * (w + 1), [False] * (w + 1)
        while True:
            used[j0], i0, delta, j1 = True, p[j0], inf, 0
            for j in range(1, w + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(w + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            p[j0] = p[way[j0]]
            j0 = way[j0]
    col = [-1] * n
    for j in range(1, m + 1):
        if p[j]:
            col[p[j] - 1] = j - 1
    return col


def decode(frames, sim=.3, floor=.25, gap=3):
    """Group frames into card events (consecutive frames whose scores point the same way),
    then give every event a different card: a deck has no repeats, so a misread that
    collides with a surer read elsewhere falls back to its next best guess.
    Last, add cards glimpsed in a single frame (two cards falling together leave only a
    blurred frame) when no event claimed them."""
    # after the riffle's last sure read only fingers and the deck's edge are in view:
    # weak reads there are noise (imp.mp4 added 4S 2C 3S from such frames), so drop them
    sure = [t for t, s in enumerate(frames) if s and max(s.values()) >= SURE]
    if sure:
        frames = [{} if t > sure[-1] + gap else s for t, s in enumerate(frames)]
    # a weak frame (top read under SURE) between two frames that read the same other card
    # is that card blurring mid-fall, not a new card: drop it
    top = [max(s, key=s.get) if s and max(s.values()) >= floor else None for s in frames]
    frames = [{} if top[t] and frames[t][top[t]] < SURE and 0 < t < len(frames) - 1
              and top[t - 1] == top[t + 1] not in (None, top[t]) else s for t, s in enumerate(frames)]
    names = sorted({n for s in frames for n in s})
    events, starts, ends, peaks, cur, quiet = [], [], [], [], None, 0
    for t, s in enumerate(frames):
        if not s or max(s.values()) < floor:
            quiet += 1
            if quiet >= gap:
                cur = None
            continue
        quiet, v = 0, np.array([s.get(n, 0.) for n in names])
        if cur is not None and v @ cur / (np.linalg.norm(v) * np.linalg.norm(cur)) >= sim:
            cur += v
        else:
            cur = v
            events.append(cur)
            starts.append(t)
            ends.append(t)
            peaks.append(0.)
        ends[-1] = t
        peaks[-1] = max(peaks[-1], v.max())
    if not events:
        return []
    M = np.array(events)
    # a fallback card needs real support in its event (>= 20% of the event's best score):
    # otherwise a stray repeat of one card would claim another card on next to no evidence
    kept = [(starts[i], ends[i], names[j]) for i, j in enumerate(assign(M))
            if j >= 0 and 0 < M[i, j] >= .2 * M[i].max() and peaks[i] >= EVENT_PEAK]
    out = [(a, c) for a, _, c in kept]
    taken, glimpse = {c for _, c in out}, {}
    tops = {}                   # frames in which each card is the top read
    for s in frames:
        if s and max(s.values()) >= floor:
            c = max(s, key=s.get)
            tops[c] = tops.get(c, 0) + 1
    for t, s in enumerate(frames):
        if not s:
            continue
        c = max(s, key=s.get)   # only a frame's top read: a runner-up is mostly its shadow (6/9)
        # a weak read of another card inside a card's event is that card's shadow (9H read as
        # 8H for two frames); a real second card held during an event is read at SURE or more
        if s[c] < SURE and any(a <= t <= b and k != c for a, b, k in kept):
            continue
        # a frame that also reads another suit of the same rank is a blur of two
        # same-rank cards passing each other: the rank is sure, the suit is a guess.
        # Not when the card tops several frames: then two cards of that rank are both in view
        # (9H read for 7 frames next to a 4C misread as 9S was dropped by this rule).
        if tops.get(c, 0) < SOLID and any(o != c and o[:-1] == c[:-1] and x >= .1 for o, x in s.items()):
            continue
        if c not in taken and s[c] >= floor and s[c] > glimpse.get(c, (0, 0))[0]:
            glimpse[c] = (s[c], t)
    # the blurred card is the one leaving, so it goes before the card arriving in that frame
    out += [(t - .5, c) for c, (_, t) in glimpse.items()]
    return [c for _, c in sorted(out)]


if __name__ == '__main__':
    rng = np.random.default_rng(0)
    for n, m in ((1, 1), (3, 5), (5, 3), (6, 6)) * 5:
        M = rng.random((n, m))
        got = sum(M[i, j] for i, j in enumerate(assign(M)) if j >= 0)
        k = min(n, m)
        best = max(sum(M[i, j] for i, j in zip(r, c)) for r in itertools.permutations(range(n), k)
                   for c in itertools.combinations(range(m), k))
        assert abs(got - best) < 1e-9, (n, m, got, best)
    a, b = {'4S': .5, 'AS': .4}, {'AS': .9}
    assert decode([b, b, {}, {}, {}, a, {'AS': .6, '4S': .5}]) == ['AS', '4S']   # the second AS falls back to 4S
    assert decode([{}, {'KD': .1}]) == []                                # below the floor: no card
    assert decode([b, b, {'KD': .6, 'AH': .5}, {'AH': .9}, {'AH': .9}]) == ['AS', 'KD', 'AH']   # KD glimpsed once
    assert decode([b, b, {'AD': .6, 'AH': .5}, {'AH': .9}, {'AH': .9}]) == ['AS', 'AH']   # AD/AH blur: suit unsure
    assert decode([b, b, {'AD': .31, '4D': .2}, b, b]) == ['AS']   # weak blip inside AS: AS blurring
    n, h = {'9S': .6}, {'9H': .9, '9S': .6}   # a 9S held in view while a 9H shows for several frames
    assert decode([n] * 5 + [h] * 4 + [{'5D': .9}] * 3) == ['9S', '9H', '5D']
    c = {'AC': .9}
    assert decode([b, b, {'AH': .27, 'AD': .04}, c, c]) == ['AS', 'AH', 'AC']   # weak, between two cards
    shadow = {'8H': .44, '9H': .19}          # 9H blurred for two frames and read as 8H (imp.mp4)
    assert decode([{'9H': .57}, {'8H': .4, '9H': .39}, shadow, shadow]) == ['9H']
    print('ok')
